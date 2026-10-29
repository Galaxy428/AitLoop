#!/usr/bin/env python3
import argparse
import json
import os
from pathlib import Path

# Configure this per machine with CODESAGE_MODEL_PATH or --model.
DEFAULT_MODEL = os.environ.get("CODESAGE_MODEL_PATH", "")

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=DEFAULT_MODEL)
    args = p.parse_args()
    if not str(args.model).strip():
        p.error("CodeSage model path is empty; set CODESAGE_MODEL_PATH or pass --model")
    model = Path(args.model).expanduser()
    required = [
        model / "config.json",
        model / "triplet_config.json",
        model / "pytorch_model.bin",
    ]
    result = {"model": str(model.resolve()), "exists": model.is_dir(),
              "required_files": {str(x.name): x.is_file() for x in required}}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["exists"] and all(result["required_files"].values()) else 1

if __name__ == "__main__":
    raise SystemExit(main())
