import glob
import json
import math
import os
import importlib.util
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


class PackageSmokeTests(unittest.TestCase):
    def test_imports(self) -> None:
        import transformer_surgery
        from transformer_surgery import models, ops, ptq, surgery
        from transformer_surgery.internal import util
        from transformer_surgery.internal import reporting
        from transformer_surgery.models import pet
        from transformer_surgery.models.adapters import get_model_adapter

        self.assertTrue(transformer_surgery.__all__)
        self.assertTrue(hasattr(models, "DeiTTinySurgeryModel"))
        self.assertEqual(get_model_adapter("deit_tiny_pet").patient_name, "DeiT-Tiny")
        self.assertEqual(get_model_adapter("mambair_lightsr").patient_name, "MambaIRv2-Light")
        self.assertTrue(hasattr(ops, "AffineContract"))
        self.assertTrue(hasattr(ops, "SurgeryAttention"))
        self.assertFalse(hasattr(ops, "RoutingMax"))
        self.assertEqual(pet.PET_NUM_CLASSES, 37)
        self.assertTrue(hasattr(reporting, "traceable_artifact_path"))
        self.assertTrue(hasattr(surgery, "surgery"))
        self.assertTrue(hasattr(ptq, "run_ptq"))
        self.assertIsNone(importlib.util.find_spec("transformer_surgery.pet"))
        self.assertIsNone(importlib.util.find_spec(".".join(("transformer_surgery", "pipe" + "line"))))

    def test_configs_load(self) -> None:
        from transformer_surgery.cli.gdnsq import GDNSQConfig, MambaIRGDNSQConfig
        from transformer_surgery.cli.pretrain_config import (
            CLI_PRETRAIN_CONFIG_DEFAULT,
            PretrainPetConfig,
        )
        from transformer_surgery.cli.ptq_config import CLI_PTQ_CONFIG_DEFAULT, PTQSurgeryConfig
        from transformer_surgery.cli.surgery_config import (
            CLI_SURGERY_CONFIG_DEFAULT,
            SurgeryConfig,
        )

        defaults = [
            CLI_PRETRAIN_CONFIG_DEFAULT,
            CLI_SURGERY_CONFIG_DEFAULT,
            CLI_PTQ_CONFIG_DEFAULT,
        ]
        for path in defaults:
            self.assertTrue((ROOT / path).is_file(), path)

        for path in glob.glob(str(ROOT / "configs/pretrain/*.json")):
            PretrainPetConfig.load(path)
        for path in glob.glob(str(ROOT / "configs/surgery/*.json")):
            cfg = SurgeryConfig.load(path)
            lim = cfg.gibbs_tail_calibration_batches
            self.assertTrue(lim is None or lim >= 1)
        GDNSQConfig.load(str(ROOT / "configs/gdnsq/deit_pet_w4a4.json"))
        MambaIRGDNSQConfig.load(str(ROOT / "configs/gdnsq/mambair_x2_w4a4.json"))
        for path in glob.glob(str(ROOT / "configs/ptq/*.json")):
            PTQSurgeryConfig.load(path)
        self.assertFalse(SurgeryConfig.load(str(ROOT / CLI_SURGERY_CONFIG_DEFAULT)).disable_calib_gibbs_tail_prob)
        forbidden_metadata_field = "_".join(("meta", "json"))
        for path in glob.glob(str(ROOT / "configs/**/*.json"), recursive=True):
            with open(path, encoding="utf-8") as f:
                self.assertNotIn(forbidden_metadata_field, json.load(f), path)

    def test_gibbs_tail_calibration_helpers(self) -> None:
        import torch

        from transformer_surgery.internal.calibration import sample_topk_scores, topk_tail_mass

        scores = torch.arange(4 * 7, dtype=torch.float32).reshape(4, 7)
        teacher, vals, idx, nk, k_top = sample_topk_scores(scores, top_k=3, max_rows=2)
        self.assertEqual(tuple(teacher.shape), (2, 7))
        self.assertEqual(tuple(vals.shape), (2, 3))
        tail = topk_tail_mass(teacher, idx, nk, k_top)
        expected = 1.0 - torch.softmax(teacher, dim=-1).gather(1, idx).sum(dim=-1)
        self.assertEqual(tuple(tail.shape), (2,))
        self.assertTrue(torch.allclose(tail, expected, atol=1e-6))
        self.assertTrue(torch.equal(topk_tail_mass(teacher, idx, 3, 3), torch.zeros(2)))

    def test_gibbs_topk_stabilizes_from_ordered_topk(self) -> None:
        import torch

        from transformer_surgery.ops import GibbsTopKSoftmax

        scores = torch.tensor([[[[1.0, 5.0, 3.0, -2.0, 4.0]]]])
        gibbs = GibbsTopKSoftmax(seq_len=5, top_k=3, gibbs_tail_prob_eps=0.0, allow_matmul=False)
        probs, idx, q_tail = gibbs(scores)
        raw_vals, expected_idx = torch.topk(scores, k=3, dim=-1, largest=True, sorted=True)
        stable = raw_vals - raw_vals[..., :1]
        expected = torch.exp(stable) / torch.exp(stable).sum(dim=-1, keepdim=True)
        self.assertTrue(torch.equal(idx, expected_idx))
        self.assertTrue(torch.allclose(probs, expected, atol=1e-6))
        self.assertTrue(torch.equal(q_tail, torch.zeros_like(q_tail)))

    def test_routed_support_selection(self) -> None:
        import torch

        from transformer_surgery.internal.routing import kmeans_per_head
        from transformer_surgery.ops import GibbsTopKSoftmax, QueryCentroidRouter

        torch.manual_seed(0)
        q = torch.randn(1, 2, 6, 4)
        k = torch.randn(1, 2, 6, 4)
        scores = q @ k.transpose(-2, -1) / 2.0
        for exact in (False, True):
            gibbs = GibbsTopKSoftmax(seq_len=6, top_k=3, gibbs_tail_prob_eps=0.2, use_exact_tail_mass=exact)
            # Exact scores as selection scores reproduce the default top-k path.
            for a, b in zip(gibbs(scores), gibbs(scores, scores)):
                self.assertTrue(torch.allclose(a, b, atol=1e-6))
            # Centroids equal to the queries route every query to its own exact top-k.
            router = QueryCentroidRouter(q[0])
            for a, b in zip(gibbs(scores), gibbs(scores, router(q, k))):
                self.assertTrue(torch.allclose(a, b, atol=1e-5))
        self.assertEqual(tuple(router(q, k).shape), (1, 2, 6, 6))
        # Sparse scoring on the routed support equals the dense routed path (strict and fast).
        from transformer_surgery.ops import PairwiseDotBySquare

        router = QueryCentroidRouter(torch.randn(2, 3, 4))
        gibbs = GibbsTopKSoftmax(seq_len=6, top_k=3, gibbs_tail_prob_eps=0.2)
        for allow_matmul in (False, True):
            dot = PairwiseDotBySquare(4, allow_matmul=allow_matmul)
            dense = gibbs(dot(q, k), router(q, k))
            support = router.support(q, k, 3)
            sparse = gibbs.forward_selected(dot.selected(q, k, support), support, 6)
            for a, b in zip(dense, sparse):
                self.assertTrue(torch.allclose(a.float(), b.float(), atol=1e-5))
        x = torch.cat((torch.randn(2, 50, 3) * 0.01 + 5.0, torch.randn(2, 50, 3) * 0.01 - 5.0), dim=1)
        km = kmeans_per_head(x, 2, 10, torch.Generator().manual_seed(0))
        self.assertTrue(torch.all(km.relative_inertia < 1e-3))
        self.assertTrue(torch.all(km.empty_clusters == 0))
        identical = torch.ones(2, 12, 3)
        km_identical = kmeans_per_head(identical, 4, 10, torch.Generator().manual_seed(0))
        self.assertTrue(torch.isfinite(km_identical.centroids).all())
        self.assertTrue(torch.equal(km_identical.relative_inertia, torch.zeros(2)))
        with self.assertRaisesRegex(ValueError, "top_k >= 1"):
            GibbsTopKSoftmax(seq_len=6, top_k=0, gibbs_tail_prob_eps=0.0)

    def test_strict_graph_matches_reference(self) -> None:
        import torch

        from transformer_surgery.cli.surgery_config import SurgeryConfig
        from transformer_surgery.internal.util import set_surgery_dtype
        from transformer_surgery.ops import GibbsTopKSoftmax, RewrittenLayerNorm, SigmoidGELU, SurgeryAttention

        set_surgery_dtype(torch.float64)
        try:
            torch.manual_seed(0)
            x = torch.randn(2, 7, 12, dtype=torch.float64) * 3 + 1
            ref = torch.nn.LayerNorm(12, eps=1e-3).double()
            ln = RewrittenLayerNorm(12, eps=1e-3, allow_matmul=False).double()
            self.assertTrue(torch.allclose(ln(x), ref(x), atol=1e-10))
            scores = torch.randn(1, 2, 5, 9, dtype=torch.float64) * 4
            for exact in (False, True):
                kw = dict(seq_len=9, top_k=4, gibbs_tail_prob_eps=0.3, use_exact_tail_mass=exact)
                fast = GibbsTopKSoftmax(allow_matmul=True, **kw).double()
                strict = GibbsTopKSoftmax(allow_matmul=False, **kw).double()
                for a, b in zip(fast(scores), strict(scores)):
                    self.assertTrue(torch.allclose(a.double(), b.double(), atol=1e-10))
            g = SigmoidGELU(allow_matmul=False).double()
            self.assertTrue(torch.allclose(g(x), x * torch.sigmoid(1.702 * x), atol=1e-10))
            for exact in (False, True):
                torch.manual_seed(1)
                kw = dict(top_k=3, gibbs_tail_prob_eps=0.2, use_exact_tail_mass=exact)
                fast = SurgeryAttention(12, 2, 7, SurgeryConfig(allow_matmul=True, **kw)).double()
                strict = SurgeryAttention(12, 2, 7, SurgeryConfig(**kw)).double()
                strict.load_state_dict(fast.state_dict(), strict=False)
                self.assertTrue(torch.allclose(fast(x), strict(x), atol=1e-9))
        finally:
            set_surgery_dtype(torch.bfloat16)

    def test_hadamard_graph_matches_reference_with_two_unary_maps(self) -> None:
        import torch

        from transformer_surgery.cli.surgery_config import SurgeryConfig
        from transformer_surgery.internal.util import set_surgery_dtype
        from transformer_surgery.models.deit_tiny.surgery_model import DeiTTinySurgeryModel
        from transformer_surgery.ops import (
            GibbsTopKSoftmax,
            PairwiseDotBySquare,
            RewrittenLayerNorm,
            SigmoidGELU,
            SurgeryAttention,
        )

        set_surgery_dtype(torch.float64)
        try:
            torch.manual_seed(0)
            x = torch.randn(2, 7, 12, dtype=torch.float64) * 3 + 1
            ref = torch.nn.LayerNorm(12, eps=1e-3).double()
            ln = RewrittenLayerNorm(12, eps=1e-3, hadamard=True).double()
            self.assertTrue(torch.allclose(ln(x), ref(x), atol=1e-10))
            scores = torch.randn(1, 2, 5, 9, dtype=torch.float64) * 4
            for exact in (False, True):
                kw = dict(seq_len=9, top_k=4, gibbs_tail_prob_eps=0.3, use_exact_tail_mass=exact)
                fast = GibbsTopKSoftmax(allow_matmul=True, **kw).double()
                had = GibbsTopKSoftmax(hadamard=True, **kw).double()
                for a, b in zip(fast(scores), had(scores)):
                    self.assertTrue(torch.allclose(a.double(), b.double(), atol=1e-10))
            g = SigmoidGELU(hadamard=True).double()
            self.assertTrue(torch.allclose(g(x), x * torch.sigmoid(1.702 * x), atol=1e-10))
            q, k = torch.randn(2, 2, 5, 6, dtype=torch.float64), torch.randn(2, 2, 7, 6, dtype=torch.float64)
            dot_f, dot_h = PairwiseDotBySquare(6, allow_matmul=True), PairwiseDotBySquare(6, hadamard=True)
            self.assertTrue(torch.allclose(dot_f(q, k), dot_h(q, k), atol=1e-10))
            idx = torch.randint(0, 7, (2, 2, 5, 3))
            self.assertTrue(torch.allclose(dot_f.selected(q, k, idx), dot_h.selected(q, k, idx), atol=1e-10))
            for exact in (False, True):
                for top_k in (3, 7):
                    torch.manual_seed(1)
                    kw = dict(top_k=top_k, gibbs_tail_prob_eps=0.2, use_exact_tail_mass=exact)
                    fast = SurgeryAttention(12, 2, 7, SurgeryConfig(allow_matmul=True, **kw)).double()
                    had = SurgeryAttention(12, 2, 7, SurgeryConfig(hadamard=True, **kw)).double()
                    had.load_state_dict(fast.state_dict(), strict=False)
                    self.assertTrue(torch.allclose(fast(x), had(x), atol=1e-9))
            with self.assertRaises(ValueError):
                RewrittenLayerNorm(8, eps=1e-6, allow_matmul=True, hadamard=True)
            # Unary maps of the whole Hadamard graph: sigmoid and inverse square root, plus GELU unless replaced.
            for gelu, expected in (("exact", {"NLGELU", "NLRsqrtPlusEps", "NLSigmoid"}),
                                   ("tanh", {"NLGELU", "NLRsqrtPlusEps", "NLSigmoid"}),
                                   ("sigmoid", {"NLRsqrtPlusEps", "NLSigmoid"})):
                model = DeiTTinySurgeryModel(
                    SurgeryConfig(top_k=3, hadamard=True, gelu=gelu),
                    num_classes=3, img_size=32, patch_size=16, embed_dim=12, depth=1, num_heads=2, drop_path_rate=0.0,
                ).double().eval()
                seen = set()
                for m in model.modules():
                    if type(m).__name__.startswith("NL"):
                        m.register_forward_hook(lambda mod, _i, _o: seen.add(type(mod).__name__))
                model(torch.randn(2, 3, 32, 32, dtype=torch.float64))
                self.assertEqual(seen, expected)
        finally:
            set_surgery_dtype(torch.bfloat16)

    def test_norm_expansion_strict_products_match_reference(self) -> None:
        import torch

        from transformer_surgery.cli.surgery_config import SurgeryConfig
        from transformer_surgery.internal.util import set_surgery_dtype
        from transformer_surgery.ops import (
            AffineCombine,
            NormExpansionProduct,
            PairwiseDotBySquare,
            RewrittenLayerNorm,
            SparseWeightedSumBySquare,
            SurgeryAttention,
            check_strict_product,
            set_inplace_eval,
        )

        def squares(mod, *args):
            n = [0]
            hs = [m.register_forward_hook(lambda _m, _i, out: n.__setitem__(0, n[0] + out.numel()))
                  for m in mod.modules() if type(m).__name__ == "NLSquare"]
            mod(*args)
            for hk in hs:
                hk.remove()
            return n[0]

        set_surgery_dtype(torch.float64)
        try:
            torch.manual_seed(0)
            b, h, nq, nk, d, kk = 2, 2, 5, 7, 6, 3
            q, k = torch.randn(b, h, nq, d, dtype=torch.float64), torch.randn(b, h, nk, d, dtype=torch.float64)
            idx = torch.randint(0, nk, (b, h, nq, kk))
            probs = torch.rand(b, h, nq, kk, dtype=torch.float64)
            v = torch.randn(b, h, nk, d, dtype=torch.float64)
            x = torch.randn(2, 7, 12, dtype=torch.float64) * 3 + 1
            dot_f, dot_n = PairwiseDotBySquare(d, allow_matmul=True), PairwiseDotBySquare(d)
            mix_f, mix_n = SparseWeightedSumBySquare(allow_matmul=True), SparseWeightedSumBySquare()
            ln_ref, ln_n = torch.nn.LayerNorm(12, eps=1e-3).double(), RewrittenLayerNorm(12, eps=1e-3).double()
            prod = NormExpansionProduct()
            a_, b_ = torch.randn(b, h, 1, d, dtype=torch.float64), torch.rand(b, h, nq, 1, dtype=torch.float64)
            for inplace in (True, False):  # in-place evaluation (default) and the PTQ setting
                set_inplace_eval(inplace)
                for grad in (True, False):
                    with torch.set_grad_enabled(grad):
                        self.assertTrue(torch.allclose(dot_f(q, k), dot_n(q, k), atol=1e-10))
                        self.assertTrue(torch.allclose(dot_f.selected(q, k, idx), dot_n.selected(q, k, idx), atol=1e-10))
                        self.assertTrue(torch.allclose(mix_f(probs, idx, v), mix_n(probs, idx, v), atol=1e-10))
                        self.assertTrue(torch.allclose(ln_ref(x), ln_n(x), atol=1e-10))
                        self.assertTrue(torch.allclose(prod(a_, b_), a_ * b_, atol=1e-10))
            set_inplace_eval(True)
            # Squares of the construction: N_q N_k d + (N_q + N_k) d for the scores, N_q k d + N_q k + N_k d for the
            # mix, 2 n D + n for a LayerNorm of n tokens of width D, and N D + N + D for the broadcast product.
            self.assertEqual(squares(dot_n, q, k) // (b * h), nq * nk * d + (nq + nk) * d)
            self.assertEqual(squares(mix_n, probs, idx, v) // (b * h), nq * kk * d + nq * kk + nk * d)
            self.assertEqual(squares(ln_n, x), 2 * x.numel() + x.numel() // 12)
            self.assertEqual(squares(prod, a_, b_) // (b * h), nq * d + nq + d)
            # PTQ swaps quantized coefficients into ``coeff``; the cached copies must follow.
            comb = AffineCombine([1.0, -1.0])
            y = torch.randn(4, dtype=torch.float64)
            self.assertTrue(torch.allclose(comb(y, y), torch.zeros(4, dtype=torch.float64)))
            comb.coeff = torch.tensor([2.0, -1.0])
            self.assertTrue(torch.allclose(comb(y, y), y))
            for exact in (False, True):
                for top_k in (3, 7):
                    torch.manual_seed(1)
                    kw = dict(top_k=top_k, gibbs_tail_prob_eps=0.2, use_exact_tail_mass=exact)
                    fast = SurgeryAttention(12, 2, 7, SurgeryConfig(allow_matmul=True, **kw)).double()
                    for product in ("norm", "polarization"):
                        strict = SurgeryAttention(12, 2, 7, SurgeryConfig(strict_product=product, **kw)).double()
                        strict.load_state_dict(fast.state_dict(), strict=False)
                        with torch.no_grad():
                            self.assertTrue(torch.allclose(fast(x), strict(x), atol=1e-9))
            self.assertEqual(check_strict_product("norm", allow_matmul=True), "polarization")
            with self.assertRaises(ValueError):
                check_strict_product("norm_term", allow_matmul=False)
        finally:
            set_inplace_eval(True)
            set_surgery_dtype(torch.bfloat16)

    def test_brent_scaling_fold_keeps_the_function(self) -> None:
        # The folded power-of-two lam changes only fixed coefficients: Mix and LayerNorm compute the same values.
        import types

        import torch

        from transformer_surgery.internal.util import set_surgery_dtype
        from transformer_surgery.ops import RewrittenLayerNorm, SparseWeightedSumBySquare
        from transformer_surgery.ptq import apply_brent_scaling

        set_surgery_dtype(torch.float64)
        try:
            torch.manual_seed(0)
            model = torch.nn.ModuleDict({"mix": SparseWeightedSumBySquare(), "ln": RewrittenLayerNorm(12, eps=1e-3)})
            model = model.double()
            probs, idx = torch.rand(2, 2, 5, 3, dtype=torch.float64), torch.randint(0, 7, (2, 2, 5, 3))
            v, x = torch.randn(2, 2, 7, 6, dtype=torch.float64) * 4, torch.randn(2, 7, 12, dtype=torch.float64) * 9
            with torch.no_grad():
                before = (model["mix"](probs, idx, v), model["ln"](x))
            st = lambda *m: types.SimpleNamespace(input_max_abs=[torch.tensor(float(t)) for t in m])
            lams = apply_brent_scaling(model, {"mix.sub_vp": st(9.0, 1.0), "ln.add_u_invstd": st(30.0, 0.3)})
            self.assertEqual(lams, {"mix": 4.0, "ln": 0.125})  # sqrt(9) -> 4, sqrt(0.01) -> 1/8
            with torch.no_grad():
                after = (model["mix"](probs, idx, v), model["ln"](x))
            for a, b in zip(before, after):
                self.assertTrue(torch.allclose(a, b, atol=1e-10))
            ln_coeff = model["ln"].combine_z.coeff.clone()
            self.assertEqual(apply_brent_scaling(model, {"mix.sub_vp": st(9.0, 1.0)}, ("mix",)), {"mix": 4.0})
            self.assertTrue(torch.equal(model["ln"].combine_z.coeff, ln_coeff))  # LayerNorm left as it is
        finally:
            set_surgery_dtype(torch.bfloat16)

    def test_weight_transforms_keep_the_function(self) -> None:
        # Every fold keeps the function (score and logit rows shift by constants, products and Linear outputs stay);
        # the folds read the op contracts only; integer weights sit on the channel grid; gelu="tanh" is the tanh form.
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        from transformer_surgery.cli.ptq_config import PTQSurgeryConfig
        from transformer_surgery.cli.surgery_config import SurgeryConfig
        from transformer_surgery.internal.util import set_surgery_dtype
        from transformer_surgery.internal.weight_transforms import (
            apply_ptq_folds,
            apply_weight_transforms,
        )
        from transformer_surgery.models import DeiTTinySurgeryModel
        from transformer_surgery.ops import qkv_rows

        self.assertEqual(qkv_rows(2, 3, 1, heads_first=False).tolist(), [[6, 7, 8], [9, 10, 11]])
        self.assertEqual(qkv_rows(2, 3, 1, heads_first=True).tolist(), [[3, 4, 5], [12, 13, 14]])
        self.assertEqual(qkv_rows(2, 3, 0, heads_first=True).tolist(), [[0, 1, 2], [9, 10, 11]])
        folds = dict(fold_key_mean=True, fold_output_mean=True, fold_calibration_batches=None)  # surgery
        ptq_folds = PTQSurgeryConfig(fold_qk_balance=True, fold_linear_split_alpha=0.8, fold_calibration_batches=None)
        set_surgery_dtype(torch.float32)
        try:
            torch.manual_seed(0)
            deit = DeiTTinySurgeryModel(SurgeryConfig(allow_matmul=True, gelu="tanh"), num_classes=37, depth=1).eval()
            x = torch.randn(2, 3, 224, 224)
            with torch.no_grad():
                deit.head.bias.add_(3.0)
                before = F.log_softmax(deit(x), -1)
                apply_weight_transforms(deit, [(x, None)], SurgeryConfig(**folds))
                record = apply_ptq_folds(deit, [(x, None)], ptq_folds)
                after = F.log_softmax(deit(x), -1)
            self.assertTrue(torch.allclose(before, after, atol=1e-4))
            self.assertEqual(len(record.linear_split_producer), 5)  # qkv, fc1, proj, fc2, head
            self.assertLess(float(deit.head.bias.detach().mean().abs()), 1e-6)
            with self.assertRaisesRegex(ValueError, "declares no softmax head"):
                apply_weight_transforms(nn.Sequential(nn.Linear(2, 2)), [], SurgeryConfig(fold_output_mean=True))
        finally:
            set_surgery_dtype(torch.bfloat16)

    def test_kmeans_repeats_bitwise_under_one_seed(self) -> None:
        # The centroid update must not use float atomics (CUDA scatter_add_), so a seeded routed run repeats.
        import torch

        from transformer_surgery.internal.routing import kmeans_per_head

        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        x = torch.randn(2, 4096, 16, device=dev)
        cents = []
        for _ in range(2):
            g = torch.Generator(device=dev)
            g.manual_seed(0)
            cents.append(kmeans_per_head(x, 8, 10, g).centroids)
        self.assertTrue(torch.equal(cents[0], cents[1]))

    def test_affine_combine_keeps_dtype_of_first_input(self) -> None:
        # Under autocast a mean or sum is fp32 while its sibling input is bf16; the fused first add must store the
        # result like the in-place sum, in the dtype of x_0, bitwise (strict LayerNorm add_u_invstd, Score sum_qk).
        import torch

        from transformer_surgery.ops import AffineCombine, set_inplace_eval

        u = torch.randn(2, 5, 8).to(torch.bfloat16)
        s = torch.rand(2, 5, 1, dtype=torch.float32) + 0.5
        ref = u * 1.0
        ref.add_(s, alpha=-0.75)
        try:
            for inplace in (True, False):
                set_inplace_eval(inplace)
                with torch.no_grad():
                    y = AffineCombine([1.0, -0.75])(u.clone(), s)
                self.assertEqual(y.dtype, torch.bfloat16)
                self.assertTrue(torch.equal(y, ref))
        finally:
            set_inplace_eval(True)

    def test_gibbs_exact_tail_mass_matches_dense_omitted(self) -> None:
        import torch

        from transformer_surgery.ops import GibbsTopKSoftmax

        scores = torch.tensor([[[[1.0, 5.0, 3.0, -2.0, 4.0], [0.5, -1.0, 2.0, 2.5, 0.0]]]])
        for allow_matmul in (False, True):
            gibbs = GibbsTopKSoftmax(
                seq_len=5, top_k=2, gibbs_tail_prob_eps=0.5, allow_matmul=allow_matmul, use_exact_tail_mass=True
            )
            probs, idx, q_tail = gibbs(scores)
            flat = scores.reshape(-1, 5)
            dense = torch.softmax(flat, dim=-1)
            top_mass = dense.gather(1, idx.reshape(-1, 2)).sum(dim=-1)
            expected_tail = (1.0 - top_mass).reshape_as(q_tail.squeeze(-1))
            self.assertTrue(torch.allclose(q_tail.squeeze(-1), expected_tail, atol=1e-5))
            self.assertTrue(
                torch.allclose(
                    probs.sum(dim=-1) + q_tail.squeeze(-1),
                    torch.ones_like(expected_tail),
                    atol=1e-5,
                )
            )
            kept = dense.gather(1, idx.reshape(-1, 2)).reshape_as(probs)
            self.assertTrue(torch.allclose(probs, kept, atol=1e-5))

    def test_strict_layernorm_products_match_reference(self) -> None:
        # Every strict LayerNorm product rule and the fast graph compute LayerNorm with squares and rsqrt only.
        import torch

        from transformer_surgery.internal.util import set_surgery_dtype
        from transformer_surgery.ops import RewrittenLayerNorm

        set_surgery_dtype(torch.float64)
        try:
            torch.manual_seed(0)
            x = torch.randn(2, 7, 12, dtype=torch.float64) * 3 + 1
            ref = torch.nn.LayerNorm(12, eps=1e-3).double()
            for kw in (dict(strict_product="norm"), dict(strict_product="polarization"), dict(allow_matmul=True)):
                ln = RewrittenLayerNorm(12, eps=1e-3, **kw).double()
                self.assertTrue(torch.allclose(ln(x), ref(x), atol=1e-10), kw)
                unary = {type(m).__name__ for m in ln.modules() if type(m).__name__.startswith("NL")}
                self.assertEqual(unary, {"NLSquare", "NLRsqrtPlusEps"}, kw)
        finally:
            set_surgery_dtype(torch.bfloat16)

    def test_integer_polarization_is_exact_for_int8(self) -> None:
        import torch

        a, b = torch.meshgrid(torch.arange(-128, 128), torch.arange(-128, 128), indexing="ij")
        plus, minus = (a + b) ** 2, (a - b) ** 2
        self.assertTrue(torch.equal((plus - minus) // 4, a * b))
        self.assertLess(int(torch.maximum(plus, minus).max()), 2**17)
        self.assertLess(int((plus - minus).abs().max()), 2**17)
        self.assertEqual(int((a * b).abs().max()), 2**14)
        self.assertLessEqual((2**17 - 1) * 2**14, 2**31 - 1)

    def test_sparse_mix_full_support_matches_gather(self) -> None:
        import torch

        from transformer_surgery.ops import SparseWeightedSumBySquare

        torch.manual_seed(0)
        v = torch.randn(2, 3, 6, 4, dtype=torch.float64)
        probs = torch.softmax(torch.randn(2, 3, 5, 6, dtype=torch.float64), dim=-1)
        idx = torch.argsort(torch.rand(2, 3, 5, 6), dim=-1)
        expected = torch.einsum("bhqk,bhqkd->bhqd", probs, v.unsqueeze(2).expand(-1, -1, 5, -1, -1).gather(
            3, idx.unsqueeze(-1).expand(-1, -1, -1, -1, 4)))
        for allow_matmul in (False, True):
            out = SparseWeightedSumBySquare(allow_matmul=allow_matmul)(probs, idx, v)
            self.assertTrue(torch.allclose(out, expected, atol=1e-10))

    def test_full_support_attention_has_no_tail_terms(self) -> None:
        from transformer_surgery.cli.surgery_config import SurgeryConfig
        from transformer_surgery.ops import SurgeryAttention

        # k < N spreads q_tail over the N - k dropped keys; k >= N drops none, so the tail terms take coefficient 0
        # (a clamped N / 1 = 256 would round the top-key 1 to 0 in a per-tensor int8 contract).
        attn = SurgeryAttention(12, 2, 7, SurgeryConfig(top_k=3))
        self.assertEqual(attn.adj_probs_contract.coeff.tolist(), [1.0, -0.25])
        self.assertEqual(attn.attn_tail_sum.coeff.tolist(), [1.0, 1.75])
        for k in (7, 9):
            attn = SurgeryAttention(12, 2, 7, SurgeryConfig(top_k=k))
            self.assertEqual(attn.adj_probs_contract.coeff.tolist(), [1.0, 0.0])
            self.assertEqual(attn.attn_tail_sum.coeff.tolist(), [1.0, 0.0])

    def test_ptq_per_tensor_weights_keep_per_channel_bias(self) -> None:
        import torch
        import torch.nn as nn

        from transformer_surgery.cli.ptq_config import PTQSurgeryConfig
        from transformer_surgery.internal.calibration import (
            build_ptq_node_setup,
            build_ptq_wrapper,
            gather_ptq_dequant_moments,
            gather_ptq_range_moments,
        )

        cfg = PTQSurgeryConfig(per_output_channel=False)
        torch.manual_seed(0)
        cases = (
            ("conv2d", nn.Conv2d(2, 3, kernel_size=1, bias=True), (4, 2, 5, 5)),
            ("linear", nn.Linear(4, 3, bias=True), (4, 6, 4)),
        )
        for kind, layer, shape in cases:
            with torch.no_grad():
                layer.bias.copy_(torch.tensor([-2.0, 0.5, 3.0]))
            model = nn.Sequential(layer)
            selected = {"0": kind}
            loader = [(torch.randn(*shape), torch.zeros(shape[0], dtype=torch.long)) for _ in range(4)]
            batch_indices = list(range(len(loader)))
            x = loader[0][0]
            with torch.no_grad():
                ref = layer(x)
            stats = gather_ptq_range_moments(model, loader, selected, batch_indices)
            setup = build_ptq_node_setup("0", layer, stats["0"], cfg)
            self.assertEqual(setup.weight_scale.ndim, 0)
            gather_ptq_dequant_moments(model, loader, selected, stats, {"0": setup}, batch_indices)
            built = build_ptq_wrapper(layer, setup, stats["0"], dequant_var_eps=1e-8)
            # Per-tensor weights still keep one output bias per channel.
            self.assertEqual(built.module.out_bias.numel(), 3)
            with torch.no_grad():
                out = built.module(x)
            self.assertLess((out - ref).abs().max().item(), 0.1 * ref.abs().max().item(), msg=kind)

    def test_ptq_calibration_samples_random_batches(self) -> None:
        import torch
        import torch.nn as nn

        from transformer_surgery.cli.ptq_config import PTQSurgeryConfig
        from transformer_surgery.internal.calibration import (
            build_ptq_node_setup,
            build_ptq_wrapper,
            calibration_batch_indices,
            gather_ptq_dequant_moments,
            gather_ptq_range_moments,
            ptq_wrapper_from_reload_config,
        )

        gen = torch.Generator().manual_seed(123)
        expected_gen = torch.Generator().manual_seed(123)
        indices = calibration_batch_indices(10, 4, random=True, generator=gen)
        expected = sorted(torch.randperm(10, generator=expected_gen)[:4].tolist())
        self.assertEqual(indices, expected)
        self.assertEqual(len(set(indices)), 4)
        self.assertEqual(calibration_batch_indices(10, 4), [0, 1, 2, 3])
        self.assertEqual(calibration_batch_indices(10, None), list(range(10)))
        self.assertEqual(calibration_batch_indices(0, None), [])

        model = nn.Sequential(nn.Linear(3, 2, bias=False))
        selected = {"0": "linear"}
        batch_indices = [1, 3]
        loader = [(torch.full((4, 3), float(i)), torch.zeros(4, dtype=torch.long)) for i in range(5)]
        stats = gather_ptq_range_moments(model, loader, selected, batch_indices)
        data = stats["0"]
        self.assertEqual(data.examples_total, 8)
        self.assertGreaterEqual(data.input_max_abs[0].item(), 3.0)

        cfg = PTQSurgeryConfig()
        setup = build_ptq_node_setup("0", model[0], data, cfg)
        gather_ptq_dequant_moments(model, loader, selected, stats, {"0": setup}, batch_indices)
        self.assertGreater(data.bias_fit.count, 0)
        self.assertEqual(setup.activation_bits, 8)
        built = build_ptq_wrapper(model[0], setup, data, dequant_var_eps=cfg.dequant_var_eps)
        self.assertEqual(built.module.quantizer.input_scale.numel(), 1)
        self.assertIsInstance(built.module.accumulator, nn.Linear)
        skeleton = ptq_wrapper_from_reload_config(built.reload_config, nn.Linear(3, 2, bias=False))
        skeleton.load_state_dict(built.module.state_dict(), strict=True)
        self.assertEqual(tuple(skeleton(torch.ones(2, 3)).shape), (2, 2))

        from transformer_surgery.internal.calibration import ptq_activation_bits, ptq_activation_group

        self.assertEqual(ptq_activation_group("linear"), "linear")
        self.assertEqual(ptq_activation_group("conv2d"), "linear")
        self.assertEqual(ptq_activation_group("affine_scale"), "affine")
        self.assertEqual(ptq_activation_group("matmul"), "matmul")
        # Linear/Conv keep activation_bits even when the compiled fixed-affine input width is set.
        widths = PTQSurgeryConfig(activation_bits=8, compiled_affine_input_bits=12, matmul_activation_bits=8)
        for kind, bits in (("linear", 8), ("conv2d", 8), ("affine_scale", 12), ("matmul", 8)):
            self.assertEqual(ptq_activation_bits(kind, widths), bits, kind)
        self.assertEqual(ptq_activation_bits("affine_scale", PTQSurgeryConfig(activation_bits=8)), 8)
        # The model output takes activation_bits, not the fixed-affine width.
        self.assertEqual(ptq_activation_group("output_identity"), "output")
        self.assertEqual(ptq_activation_bits("output_identity", widths), 8)
        self.assertEqual(ptq_activation_bits("output_identity", PTQSurgeryConfig(output_bits=12)), 12)

    def test_ptq_simulation_is_fp32_with_integer_sums(self) -> None:
        import torch
        import torch.nn as nn

        from transformer_surgery.cli.ptq_config import PTQSurgeryConfig
        from transformer_surgery.internal.calibration import (
            build_ptq_node_setup,
            build_ptq_wrapper,
            check_ptq_integer_sums,
            gather_ptq_dequant_moments,
            gather_ptq_range_moments,
        )

        torch.manual_seed(0)
        layer = nn.Linear(16, 4, bias=True)
        model = nn.Sequential(layer)
        loader = [(torch.randn(8, 16), torch.zeros(8, dtype=torch.long)) for _ in range(3)]
        selected, batches = {"0": "linear"}, [0, 1, 2]
        stats = gather_ptq_range_moments(model, loader, selected, batches)
        setup = build_ptq_node_setup("0", layer, stats["0"], PTQSurgeryConfig())
        gather_ptq_dequant_moments(model, loader, selected, stats, {"0": setup}, batches)
        bound = stats["0"].integer_sum_bound
        self.assertGreater(bound, 0.0)
        self.assertLessEqual(bound, 16 * 127 * 127)
        built = build_ptq_wrapper(layer, setup, stats["0"], dequant_var_eps=1e-8)
        wrapper = built.module
        # Integer weight codes in the accumulator, so it sums integers; the output map applies s_in * s_w.
        weight = wrapper.accumulator.weight
        self.assertTrue(torch.equal(weight, weight.round()))
        self.assertFalse(wrapper.skip_out_scale)
        self.assertEqual(built.metadata.integer_sum_bound, bound)
        x = loader[0][0]
        acc = wrapper.accumulator(*wrapper.quantizer(x))
        self.assertTrue(torch.equal(acc, acc.round()))
        # Narrow floats and autocast are rejected.
        with self.assertRaises(RuntimeError):
            wrapper(x.bfloat16())
        with self.assertRaises(RuntimeError), torch.autocast("cpu", dtype=torch.bfloat16):
            wrapper(x)
        stats["0"].integer_sum_bound = float(2**24 + 1)
        with self.assertRaises(RuntimeError):
            check_ptq_integer_sums(stats)

    def test_ptq_output_identity_quantizes_model_output(self) -> None:
        import torch
        import torch.nn as nn

        from transformer_surgery.cli.ptq_config import PTQSurgeryConfig
        from transformer_surgery.internal.calibration import (
            build_ptq_node_setup,
            build_ptq_wrapper,
            gather_ptq_dequant_moments,
            gather_ptq_range_moments,
            ptq_module_kind,
        )
        from transformer_surgery.ptq import _build_node_selection, attach_output_identity

        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 37))
        x = torch.randn(64, 8)
        with torch.no_grad():
            ref = model(x)
        attach_output_identity(model)
        with torch.no_grad():
            self.assertTrue(torch.equal(model(x), ref))  # the identity does not change the float model
        self.assertEqual(ptq_module_kind(model.ptq_output), "output_identity")
        cfg = PTQSurgeryConfig(wrap_linear_conv=False, wrap_affine=False, wrap_matmul=False, quantize_output=True)
        selected = _build_node_selection(model, cfg)
        self.assertEqual(selected, {"ptq_output": "output_identity"})
        loader = [(x, torch.zeros(64, dtype=torch.long))]
        stats = gather_ptq_range_moments(model, loader, selected, [0])
        setup = build_ptq_node_setup("ptq_output", model.ptq_output, stats["ptq_output"], cfg)
        self.assertEqual(setup.activation_bits, 8)
        gather_ptq_dequant_moments(model, loader, selected, stats, {"ptq_output": setup}, [0])
        built = build_ptq_wrapper(model.ptq_output, setup, stats["ptq_output"], dequant_var_eps=1e-8)
        model.set_submodule("ptq_output", built.module)
        self.assertEqual(built.module.out_scale.numel(), 1)  # one scale for the whole output
        with torch.no_grad():
            out = model(x)
        # The output is a fixed affine map of 8-bit codes: at most 256 values, within half a step of the float output.
        self.assertLessEqual(out.unique().numel(), 256)
        step = (built.module.out_scale * 127).item()  # output step per code: the identity's weight code is 127
        self.assertLess((out - ref).abs().max().item(), 0.51 * step + 1e-6)

    def test_ptq_biased_and_clipped_output_codes(self) -> None:
        # Biased codes cover [min, max] with 2^bits levels (code 0 is the value 0); a clip range keeps [max - R, max]
        # of the model output; masks pass through; the wrapper reloads from its saved shapes.
        import torch
        import torch.nn as nn

        from transformer_surgery.cli.ptq_config import PTQSurgeryConfig
        from transformer_surgery.internal.calibration import (
            PTQReloadConfig,
            build_ptq_node_setup,
            build_ptq_wrapper,
            gather_ptq_dequant_moments,
            gather_ptq_range_moments,
            ptq_wrapper_from_reload_config,
        )
        from transformer_surgery.ops import OutputIdentity, PTQInputQuantizer, ptq_biased_code_range
        from transformer_surgery.ptq import _build_node_selection, attach_output_identity

        scale, (cmin, cmax) = ptq_biased_code_range(-1.0, 3.0, 8)
        self.assertAlmostEqual(scale, 4.0 / 255)
        self.assertEqual((cmin, cmax), (-64.0, 191.0))  # 256 levels, zero point 64
        self.assertEqual(ptq_biased_code_range(2.0, 5.0, 8)[1], (0.0, 255.0))  # the range is widened to hold 0
        q = PTQInputQuantizer(8, torch.tensor([scale]), torch.tensor([[cmin, cmax]]))
        x = torch.tensor([-5.0, -1.0, 0.0, 1.234, 3.0, 9.0, -torch.inf])
        codes = q(x)[0]
        self.assertTrue(torch.isneginf(codes[-1]))  # a mask stays a mask
        self.assertEqual(codes[:-1].tolist(), [-64.0, -64.0, 0.0, round(1.234 / scale), 191.0, 191.0])

        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 50))
        x = torch.randn(64, 8)
        with torch.no_grad():
            model[0].bias[:25] -= 40.0  # a far negative tail, as the logits of unlikely tokens
            ref = model(x)
        attach_output_identity(model)
        cfg = PTQSurgeryConfig(wrap_linear_conv=False, wrap_affine=False, wrap_matmul=False, quantize_output=True,
                               output_clip_range=8.0)
        selected = _build_node_selection(model, cfg)
        loader = [(x, torch.zeros(64, dtype=torch.long))]
        stats = gather_ptq_range_moments(model, loader, selected, [0])
        setup = build_ptq_node_setup("ptq_output", model.ptq_output, stats["ptq_output"], cfg)
        hi = float(stats["ptq_output"].input_max[0])
        self.assertAlmostEqual(float(setup.input_scale[0]) * 255, max(hi, 0.0) - min(hi - 8.0, 0.0), places=4)
        gather_ptq_dequant_moments(model, loader, selected, stats, {"ptq_output": setup}, [0])
        built = build_ptq_wrapper(model.ptq_output, setup, stats["ptq_output"], dequant_var_eps=1e-8)
        model.set_submodule("ptq_output", built.module)
        with torch.no_grad():
            out = model(x)
        kept = ref >= hi - 8.0 + 0.5  # inside the band the output is within half a step of the float output
        self.assertLess((out - ref)[kept].abs().max().item(), 0.51 * float(setup.input_scale[0]) + 1e-4)
        self.assertGreater(out[~kept].min().item(), hi - 8.0 - float(setup.input_scale[0]))  # the tail is clipped
        reload = PTQReloadConfig(name="ptq_output", kind="output_identity", activation_bits=8, out_bcast_shape=None,
                                 skip_out_scale=False,
                                 state_shapes={k: list(v.shape) for k, v in built.module.state_dict().items()})
        skeleton = ptq_wrapper_from_reload_config(reload, OutputIdentity())
        skeleton.load_state_dict(built.module.state_dict(), strict=True)
        with torch.no_grad():
            self.assertTrue(torch.equal(skeleton(ref), built.module(ref)))

    def test_traceable_artifact_names(self) -> None:
        from transformer_surgery.internal.reporting import (
            metadata_path_for_checkpoint,
            traceable_artifact_path,
            traceable_log_path,
        )

        for directory, config, tool, stem in (
            ("pretrain", "pet_deit_tiny", "ts-pretrain-pet", "ts_pretrain_pet_deit_tiny"),
            ("surgery", "topk64_fast_fp16", "ts-surgery", "ts_surgery_topk64_fast_fp16"),
            ("ptq", "deit_pet_fp16_w8a8", "ts-ptq", "ts_ptq_deit_pet_fp16_w8a8"),
        ):
            config_path = str(ROOT / "configs" / directory / (config + ".json"))
            checkpoint = traceable_artifact_path("artifacts/checkpoints/anything.pt", config_path, tool)
            self.assertEqual(Path(checkpoint), ROOT / "artifacts" / "checkpoints" / (stem + ".pt"))
            self.assertEqual(Path(metadata_path_for_checkpoint(checkpoint)),
                             ROOT / "artifacts" / "metadata" / (stem + ".json"))
            self.assertEqual(Path(traceable_log_path("artifacts/logs", config_path, tool, "model")),
                             ROOT / "artifacts" / "logs" / (stem + "_model.txt"))

    def test_mambair_selection_center_crop(self) -> None:
        import torch

        from transformer_surgery.models.mambair.loaders import PairedSRDataset

        ds = PairedSRDataset.__new__(PairedSRDataset)
        ds.patch_size_lq, ds.scale = 4, 2
        hr, lr = ds._paired_center_crop(torch.arange(3 * 20 * 20).reshape(3, 20, 20), torch.arange(3 * 10 * 10).reshape(3, 10, 10))
        self.assertEqual(tuple(lr.shape), (3, 4, 4))
        self.assertEqual(tuple(hr.shape), (3, 8, 8))
        self.assertEqual(int(lr[0, 0, 0]), 3 * 10 + 3)  # top-left of the centered 4x4 window in a 10x10 image

    def test_cli_help(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src")
        modules = [
            "transformer_surgery.cli.pretrain_pet",
            "transformer_surgery.cli.surgery",
            "transformer_surgery.cli.gdnsq",
            "transformer_surgery.cli.gdnsq_mambair",
            "transformer_surgery.cli.ptq",
        ]
        for module in modules:
            with self.subTest(module=module):
                proc = subprocess.run(
                    [sys.executable, "-m", module, "--help"],
                    cwd=ROOT,
                    env=env,
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertIn("--config", proc.stdout)

    def test_model_instantiates_on_cpu(self) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        from dataclasses import replace

        from transformer_surgery.cli.surgery_config import SurgeryConfig
        from transformer_surgery.models import DeiTTinySurgeryModel
        from transformer_surgery.internal import calibration as calibration_mod
        from transformer_surgery.models.adapters import get_model_adapter
        from transformer_surgery.ops import SurgeryAttention

        model = DeiTTinySurgeryModel(SurgeryConfig(), num_classes=37).cpu()
        self.assertEqual(model.num_classes, 37)
        self.assertEqual(model.seq_len, 197)
        self.assertIsInstance(model.blocks[0].attn, SurgeryAttention)
        self.assertEqual(sum(p.numel() for p in model.blocks[0].mlp.act.parameters()), 0)
        x = torch.linspace(-3.0, 3.0, 9)
        self.assertTrue(torch.equal(model.blocks[0].mlp.act(x), F.gelu(x, approximate="tanh")))  # default
        tail_prob = model.blocks[0].attn.gibbs.gibbs_tail_prob_eps
        self.assertIsInstance(tail_prob, nn.Parameter)
        self.assertEqual(tuple(tail_prob.shape), ())
        self.assertTrue(hasattr(model.blocks[0].attn.gibbs, "scale_top_probs_by_tail"))

        adapter = get_model_adapter("deit_tiny_pet")
        for helper_name in ("_attention_scores", "_sample_topk_scores", "_topk_tail_mass_stats"):
            self.assertFalse(hasattr(adapter, helper_name), helper_name)
        self.assertTrue(hasattr(calibration_mod, "sample_topk_scores"))
        self.assertTrue(hasattr(calibration_mod, "topk_tail_mass"))
        self.assertTrue(hasattr(calibration_mod, "apply_gibbs_tail_calibration"))
        self.assertTrue(hasattr(calibration_mod, "calibrate_reference"))
        self.assertTrue(hasattr(calibration_mod, "fused_qkv_attention_qk_scores"))

        tail = calibration_mod.TailCalibration(
            calibration_mode="test",
            disable_calib_gibbs_tail_prob=True,
            use_exact_tail_mass=False,
            gibbs_tail_calibration_batches_requested=None,
            gibbs_tail_calibration_batches=1,
            gibbs_tail_prob_eps_configured=0.1,
            gibbs_tail_prob_eps_metric=0.1,
        )
        disabled_calibration = DeiTTinySurgeryModel(SurgeryConfig(gibbs_tail_prob_eps=0.1), num_classes=37, depth=1)
        self.assertIsNone(adapter.apply_calibration(disabled_calibration, tail))
        self.assertAlmostEqual(
            float(disabled_calibration.blocks[0].attn.gibbs.gibbs_tail_prob_eps.detach()), 0.1, places=2
        )

        calibrated = DeiTTinySurgeryModel(SurgeryConfig(gibbs_tail_prob_eps=0.1), num_classes=37, depth=2)
        tail = replace(tail, disable_calib_gibbs_tail_prob=False, gibbs_tail_prob_eps_calibrated_by_block=[0.02, 0.03])
        applied = adapter.apply_calibration(calibrated, tail)
        self.assertEqual(applied.gibbs_tail_prob_eps_applied_by_block, [0.02, 0.03])
        self.assertAlmostEqual(float(calibrated.blocks[0].attn.gibbs.gibbs_tail_prob_eps.detach()), 0.02, places=3)
        self.assertTrue(calibrated.blocks[0].attn.gibbs.gibbs_tail_prob_eps.requires_grad)


if __name__ == "__main__":
    unittest.main()
