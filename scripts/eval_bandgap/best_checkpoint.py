"""Find a run's best checkpoint from the ModelCheckpoint state saved in its last.ckpt.

Writes the path to --out (not stdout: imports can print to stdout, which corrupted the
path the eval launcher captured). Exits non-zero, writing nothing, if no checkpoint
callback monitors the metric or the recorded best file is missing.

Usage: python best_checkpoint.py <last.ckpt> --monitor val_matbench/loss --out best.txt
"""

import argparse
import sys
from pathlib import Path

# Unpickling a real checkpoint imports zatom classes; use this repo's zatom, not the older
# copy installed in the container (a script's sys.path starts at its own directory).
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("last")
    ap.add_argument("--monitor", default="val_matbench/loss")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ck = torch.load(args.last, map_location="cpu", weights_only=False, mmap=True)
    for key, state in ck.get("callbacks", {}).items():
        if "ModelCheckpoint" in key and state.get("monitor") == args.monitor:
            path = state.get("best_model_path")
            if path and Path(path).is_file():
                print(f"best {args.monitor}: {path} ({state.get('best_model_score')})", file=sys.stderr)
                Path(args.out).write_text(path + "\n")
                return 0
            print(f"ERROR: recorded best checkpoint {path!r} is missing", file=sys.stderr)
            return 1
    print(f"ERROR: no ModelCheckpoint monitoring {args.monitor} in {args.last}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
