"""Train GDNSQ for the prepared MambaIRv2-Light super-resolution model."""

from transformer_surgery.cli.common import apply_device_from_config, parse_cli_config
from transformer_surgery.cli.gdnsq import MambaIRGDNSQConfig, run_gdnsq


def main() -> None:
    cfg = parse_cli_config(
        MambaIRGDNSQConfig, description=__doc__, config_default="configs/gdnsq/mambair_x2_w4a4.json"
    )
    apply_device_from_config(cfg)
    run_gdnsq(cfg)


if __name__ == "__main__":
    main()
