"""
ultra_inference.py — Run bundled ULTRA inference on a KG-CORE subgraph.

Stages a KG-CORE inference subgraph (+ target-relation queries) as a ULTRA
dataset, then launches the bundled ULTRA inference (script/run.py) on it.
Everything runs inside the KGFM's own directory:

    KG-CORE/kgfms/ultra/
    ├── kg-datasets/grail/kgcore/raw/{train,test,ent,rels}.txt   # staged
    ├── kg-datasets/grail/kgcore/processed/                      # ULTRA cache
    ├── output/Ultra/kgcore/<timestamp>/log.txt                  # results
    └── ckpts/ultra_4g.pth, script/run.py, ultra/, configs/      # bundled

KG-CORE subgraphs / queries live at the repository root (datasets/), two
levels above this directory.

Examples
--------
    # infer on the subgraph built by run_kgcore.py (default paths):
    python kgfms/ultra/ultra_inference.py          # from the KG-CORE root

    # explicit paths (relative to the KG-CORE root):
    python kgfms/ultra/ultra_inference.py \
        --subgraph datasets/yago3/train_train_graduatedFrom_dir-outgoing_H1_sampling-True_graduatedFrom.txt \
        --test datasets/yago3/test_graduatedFrom.txt

The KG-CORE pipeline (run_kgcore.py) writes the subgraph next to --path_train;
pass that file as --subgraph here.
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent        # .../KG-CORE/kgfms/ultra
REPO_ROOT = PKG_ROOT.parent.parent                # .../KG-CORE

# Keep the repository clean: no __pycache__ next to the bundled sources.
sys.dont_write_bytecode = True

TASK_DATASET = "kgcore"          # dataset slot registered in ultra/datasets.py
DEFAULT_SUBGRAPH = (REPO_ROOT / "datasets" / "yago3" /
                    "train_train_graduatedFrom_dir-outgoing_H1_sampling-True_graduatedFrom.txt")
DEFAULT_TEST = REPO_ROOT / "datasets" / "yago3" / "test_graduatedFrom.txt"


def render_ultra_config(subgraph: Path, test: Path) -> Path:
    """
    Render the bundled ULTRA config (configs/ultra_inference.yaml) with
    absolute paths resolved against this repository, and write it next to the
    staged dataset.  ULTRA chdir()s into its own working directory before
    loading the dataset, so the rendered config must carry absolute paths.
    """
    template = (PKG_ROOT / "configs" / "ultra_inference.yaml").read_text()
    rendered = (
        template
        .replace('{{ dataset }}', TASK_DATASET)
        .replace('{{ version }}', "v1")
        .replace('{{ gpus }}', "null")
        .replace('{{ epochs }}', "0")
        .replace('{{ bpe }}', "null")
        .replace('{{ "ckpts/ultra_4g.pth" }}', str(PKG_ROOT / "ckpts" / "ultra_4g.pth"))
        .replace("root: kg-datasets/", f"root: {PKG_ROOT / 'kg-datasets'}/")
        .replace("output_dir: output", f"output_dir: {PKG_ROOT / 'output'}")
    )
    cfg_path = PKG_ROOT / "kg-datasets" / "grail" / TASK_DATASET / "ultra_config.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(rendered)
    print(f"[stage] ULTRA config → {cfg_path}")
    return cfg_path


def stage_dataset(subgraph: Path, test: Path) -> Path:
    """Copy the KG-CORE subgraph + queries into the ULTRA dataset layout."""
    raw = PKG_ROOT / "kg-datasets" / "grail" / TASK_DATASET / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(subgraph, raw / "train.txt")
    shutil.copyfile(test, raw / "test.txt")
    # the ULTRA dataset cache must be rebuilt for the new support graph
    shutil.rmtree(raw.parent / "processed", ignore_errors=True)

    n_train = sum(1 for _ in open(raw / "train.txt"))
    n_test = sum(1 for _ in open(raw / "test.txt"))
    print(f"[stage] {raw}")
    print(f"[stage] train.txt = {n_train:,} triples (KG-CORE subgraph)")
    print(f"[stage] test.txt  = {n_test:,} target-relation queries")
    return raw


def main():
    parser = argparse.ArgumentParser(
        description="Run the bundled ULTRA KGFM on a KG-CORE inference subgraph.",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument(
        "--subgraph", type=str, default=str(DEFAULT_SUBGRAPH),
        help="Path to the KG-CORE inference subgraph (the file written by run_kgcore.py)."
    )
    parser.add_argument(
        "--test", type=str, default=str(DEFAULT_TEST),
        help="Path to the target-relation test queries (s, r, o triples)."
    )
    parser.add_argument(
        "--dataset", type=str, default=TASK_DATASET,
        help="ULTRA dataset slot name (default: kgcore)."
    )
    args = parser.parse_args()

    subgraph = Path(args.subgraph).resolve()
    test = Path(args.test).resolve()
    if not subgraph.is_file():
        raise SystemExit(f"Subgraph not found: {subgraph} — run run_kgcore.py first.")
    if not test.is_file():
        raise SystemExit(f"Test queries not found: {test}")

    stage_dataset(subgraph, test)
    cfg_path = render_ultra_config(subgraph, test)

    cmd = [
        sys.executable, "script/run.py",
        "-c", str(cfg_path),
        "--dataset", args.dataset,
    ]
    print("[ultra] " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=PKG_ROOT)
    if result.returncode != 0:
        raise SystemExit(f"ULTRA inference failed with exit code {result.returncode}")

    results_root = PKG_ROOT / "output" / "Ultra" / args.dataset
    runs = sorted(results_root.iterdir(), key=lambda p: p.stat().st_mtime)
    latest = runs[-1]
    print(f"\n[ultra] Results:   {latest / 'log.txt'}   (MRR / Hits@10 at the end)")
    if (latest / "predictions.csv").is_file():
        print(f"[ultra] Predictions: {latest / 'predictions.csv'}")


if __name__ == "__main__":
    main()
