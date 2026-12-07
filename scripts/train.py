"""Train all three reward models and save the artifacts.

    python scripts/train.py            full run (needs a GPU; about 40 minutes on a T4)
    python scripts/train.py --smoke    tiny run on CPU in a few minutes, to check the code
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fedrlhf.config import make_config  # noqa: E402
from fedrlhf.pipeline import Experiment  # noqa: E402
from fedrlhf.utils import device_name  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny run to check the code")
    ap.add_argument("--out", help="output folder (default: artifacts, or artifacts_smoke with --smoke)")
    args = ap.parse_args()
    cfg = make_config(smoke=args.smoke, overrides={"out_dir": args.out} if args.out else None)
    print("device:", device_name())
    print(json.dumps(cfg, indent=1))
    Experiment(cfg).run_all()


if __name__ == "__main__":
    main()
