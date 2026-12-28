#!/usr/bin/env python3
"""
@file verify_binpack.py
@brief Quick CLI sanity checker for .binpack files before launching Colab training.
"""

import argparse
from binpack_dataset import inspect_binpack_file


def main() -> None:
    ap = argparse.ArgumentParser(description="Inspect and validate a .binpack file")
    ap.add_argument("path", type=str, help="Path to .binpack file")
    ap.add_argument("--max-entries", type=int, default=20000, help="Entries to inspect")
    args = ap.parse_args()
    print(inspect_binpack_file(args.path, max_entries=args.max_entries), end="")


if __name__ == "__main__":
    main()
