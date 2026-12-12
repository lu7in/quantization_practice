"""Fetch the original DIV2K training pairs 0001–0016 and all five Set5 ×2 pairs."""

from __future__ import annotations

import argparse
import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

from PIL import Image

from transformer_surgery.models.mambair.download import DIV2K_BASE, default_sr_paths


SET5_BASE = (
    "https://raw.githubusercontent.com/JingyunLiang/SwinIR/"
    "6545850fbf8df298df73d81f3e8cba638787c8bd/testsets/Set5"
)
TRAIN_IDS = tuple(range(1, 17))
SET5_NAMES = ("baby", "bird", "butterfly", "head", "woman")


class RemoteZip(io.RawIOBase):
    """Read a ZIP central directory and its selected entries by HTTP byte range."""

    def __init__(self, url):
        self.url = url
        self.position = 0
        with self._range("bytes=0-0") as response:
            self.size = int(response.headers["Content-Range"].rsplit("/", 1)[1])

    def _range(self, header):
        response = urlopen(Request(self.url, headers={"Range": header}), timeout=45)
        if response.status != 206:
            response.close()
            raise OSError(f"HTTP byte ranges are unavailable at {self.url}")
        return response

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        self.position = (0, self.position, self.size)[whence] + offset
        return self.position

    def read(self, size=-1):
        available = self.size - self.position
        size = available if size < 0 else min(size, available)
        if size <= 0:
            return b""
        end = self.position + size - 1
        with self._range(f"bytes={self.position}-{end}") as response:
            if response.headers["Content-Range"] != f"bytes {self.position}-{end}/{self.size}":
                raise OSError(f"Unexpected HTTP byte range for {self.url}")
            data = response.read()
        if len(data) != size:
            raise OSError(f"Incomplete response for {self.url}")
        self.position += size
        return data


def _write_image(path, data):
    with Image.open(io.BytesIO(data)) as image:
        image.verify()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(data)
    partial.replace(path)


def _div2k(archive_name, folder, suffix):
    missing = {f"{index:04d}{suffix}.png" for index in TRAIN_IDS if not (folder / f"{index:04d}{suffix}.png").exists()}
    if not missing:
        return
    url = f"{DIV2K_BASE}/{archive_name}"
    with zipfile.ZipFile(RemoteZip(url)) as archive:
        entries = {Path(name).name: name for name in archive.namelist()}

    def fetch(name):
        with zipfile.ZipFile(RemoteZip(url)) as archive:
            _write_image(folder / name, archive.read(entries[name]))
        print(f"{archive_name}: {name}", flush=True)

    with ThreadPoolExecutor(max_workers=8) as workers:
        list(workers.map(fetch, sorted(missing)))


def _set5(folder, subpath, suffix):
    for name in SET5_NAMES:
        destination = folder / f"{name}{suffix}.png"
        if destination.exists():
            continue
        with urlopen(f"{SET5_BASE}/{subpath}/{destination.name}", timeout=45) as response:
            _write_image(destination, response.read())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="data/mambair_x2_pilot")
    parser.add_argument("--set5-only", action="store_true", help="Fetch just the evaluation pairs.")
    args = parser.parse_args()
    paths = {key: Path(path) for key, path in default_sr_paths(args.root, 2).items()}
    _set5(paths["val_hr"], "HR", "")
    _set5(paths["val_lr"], "LR_bicubic/X2", "x2")
    if args.set5_only:
        print(f"Ready: five Set5 ×2 pairs under {args.root}", flush=True)
        return
    _div2k("DIV2K_train_LR_bicubic_X2.zip", paths["train_lr"], "x2")
    _div2k("DIV2K_train_HR.zip", paths["train_hr"], "")
    print(f"Ready: 16 DIV2K training pairs and five Set5 ×2 pairs under {args.root}", flush=True)


if __name__ == "__main__":
    main()
