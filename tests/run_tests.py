#!/usr/bin/env python3
"""Plain-assert test runner (no pytest required; pytest also works).

Usage: python3 tests/run_tests.py
"""
import importlib
import inspect
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MODULES = ["test_data", "test_unet", "test_baseline_metrics"]


def main():
    passed, failed = 0, []
    for name in MODULES:
        module = importlib.import_module(name)
        for fn_name, fn in sorted(inspect.getmembers(module, inspect.isfunction)):
            if not fn_name.startswith("test_"):
                continue
            try:
                fn()
                passed += 1
                print(f"PASS {name}::{fn_name}")
            except Exception:
                failed.append(f"{name}::{fn_name}")
                print(f"FAIL {name}::{fn_name}")
                traceback.print_exc()
    print(f"\n{passed} passed, {len(failed)} failed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
