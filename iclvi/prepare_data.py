"""Download and unzip the VL-ICL Bench tasks in the config (skips tasks already prepared)."""
import argparse

from iclvi import vlicl
from iclvi.utils import load_config, log


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    cfg = load_config(ap.parse_args().config)
    log(f"VL-ICL tasks: {cfg['tasks']} -> {cfg['data_dir']}")
    vlicl.download(cfg["data_dir"], cfg["tasks"])
    log("data ready")


if __name__ == "__main__":
    main()
