"""Backward-compatible entry point. Canonical code: src/camouflage_fusion/evaluate.py

Run from repo root: python evaluate.py --out-prefix results/results
"""
import os, runpy, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
if __name__ == "__main__":
    runpy.run_module("camouflage_fusion.evaluate", run_name="__main__")
