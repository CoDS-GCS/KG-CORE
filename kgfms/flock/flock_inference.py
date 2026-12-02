"""
flock_inference.py — Run bundled FLOCK (entity / tail prediction) inference
on a KG-CORE subgraph.

Stages a KG-CORE inference subgraph (+ target-relation queries) as a FLOCK
dataset, then launches the bundled FLOCK inference (src_entity/run.py) on it.
Everything runs inside the KGFM's own directory:

    KG-CORE/kgfms/flock/
    ├── kg-datasets/grail/kgcore/raw/{train,test}.txt   # staged
    ├── kg-datasets/grail/kgcore/processed/             # FLOCK cache
    ├── output/Flock/kgcore/<timestamp>/log.txt         # results
    └── checkpoints/flock_entity.pth, src_entity/, configs/  # bundled

FLOCK's random-walk kernel requires the `graph_walker` package
(see install_walker.sh / how_to_install_graph.txt).

KG-CORE subgraphs / queries live at the repository root (datasets/), two
levels above this directory.

Examples
--------
    # infer on the subgraph built by run_kgcore.py (default paths):
    python kgfms/flock/flock_inference.py          # from the KG-CORE root

    # explicit paths (relative to the KG-CORE root):
    python kgfms/flock/flock_inference.py \
        --subgraph datasets/yago3/train_train_graduatedFrom_dir-outgoing_H1_sampling-True_graduatedFrom.txt \
        --test datasets/yago3/test_graduatedFrom.txt

The KG-CORE pipeline (run_kgcore.py) writes the subgraph next to --path_train;
pass that file as --subgraph here.  Metrics (MRR / Hits@10) are printed at the
end of the run and appended to kgfms/flock/output/jsons/kgcore.json under the
--method key (default: KG-CORE).
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent        # .../KG-CORE/kgfms/flock
REPO_ROOT = PKG_ROOT.parent.parent                # .../KG-CORE

# Keep the repository clean: no __pycache__ next to the bundled sources.
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

TASK_DATASET = "kgcore"          # dataset slot registered in src_entity/flock/datasets.py
DEFAULT_SUBGRAPH = (REPO_ROOT / "datasets" / "yago3" /
                    "train_train_graduatedFrom_dir-outgoing_H1_sampling-True_graduatedFrom.txt")
DEFAULT_TEST = REPO_ROOT / "datasets" / "yago3" / "test_graduatedFrom.txt"


def render_flock_config(subgraph: Path, test: Path) -> Path:
    """
    Render the bundled FLOCK config (configs/flock_inference.yaml) with
    absolute paths resolved against this KGFM directory, and write it next to
    the staged dataset.  FLOCK chdir()s into its own working directory before
    loading the dataset, so the rendered config must carry absolute paths.
    """
    template = (PKG_ROOT / "configs" / "flock_inference.yaml").read_text()
    rendered = (
        template
        .replace('{{ dataset }}', TASK_DATASET)
        .replace('{{ version }}', "v1")
        .replace('{{ gpus }}', "null")
        .replace('{{ epochs }}', "0")
        .replace('{{ bpe }}', "null")
        .replace('{{ "checkpoints/flock_entity.pth" }}',
                 str(PKG_ROOT / "checkpoints" / "flock_entity.pth"))
        .replace("root: kg-datasets/", f"root: {PKG_ROOT / 'kg-datasets'}/")
        .replace("output_dir: output", f"output_dir: {PKG_ROOT / 'output'}")
    )
    cfg_path = PKG_ROOT / "kg-datasets" / "grail" / TASK_DATASET / "flock_config.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(rendered)
    print(f"[stage] FLOCK config → {cfg_path}")
    return cfg_path


def stage_dataset(subgraph: Path, test: Path) -> Path:
    """Copy the KG-CORE subgraph + queries into the FLOCK dataset layout."""
    raw = PKG_ROOT / "kg-datasets" / "grail" / TASK_DATASET / "raw"
    raw.mkdir(parents=True, exist_ok=True)

    shutil.copyfile(subgraph, raw / "train.txt")
    shutil.copyfile(test, raw / "test.txt")
    # the FLOCK dataset cache must be rebuilt for the new support graph
    shutil.rmtree(raw.parent / "processed", ignore_errors=True)

    n_train = sum(1 for _ in open(raw / "train.txt"))
    n_test = sum(1 for _ in open(raw / "test.txt"))
    print(f"[stage] {raw}")
    print(f"[stage] train.txt = {n_train:,} triples (KG-CORE subgraph)")
    print(f"[stage] test.txt  = {n_test:,} target-relation queries")
    return raw


def main():
    parser = argparse.ArgumentParser(
        description="Run the bundled FLOCK KGFM on a KG-CORE inference subgraph.",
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
        help="FLOCK dataset slot name (default: kgcore)."
    )
    parser.add_argument(
        "--method", type=str, default="KG-CORE",
        help="Method label under which results are stored in output/jsons/<dataset>.json."
    )
    args = parser.parse_args()

    subgraph = Path(args.subgraph).resolve()
    test = Path(args.test).resolve()
    if not subgraph.is_file():
        raise SystemExit(f"Subgraph not found: {subgraph} — run run_kgcore.py first.")
    if not test.is_file():
        raise SystemExit(f"Test queries not found: {test}")

    stage_dataset(subgraph, test)
    cfg_path = render_flock_config(subgraph, test)

    cmd = [
        sys.executable, "src_entity/run.py",
        "-c", str(cfg_path),
        "--dataset", args.dataset,
        "--version", "v1",
        "--epochs", "0",
        "--bpe", "null",
        "--gpus", "null",
        "--method", args.method,
    ]
    print("[flock] " + " ".join(cmd))
    result = subprocess.run(cmd, cwd=PKG_ROOT)
    if result.returncode != 0:
        raise SystemExit(f"FLOCK inference failed with exit code {result.returncode}")

    results_root = PKG_ROOT / "output" / "Flock" / args.dataset
    runs = sorted(results_root.iterdir(), key=lambda p: p.stat().st_mtime)
    latest = runs[-1]
    print(f"\n[flock] Results: {latest / 'log.txt'}   (MRR / Hits@10 at the end)")
    print(f"[flock] Metrics JSON: {PKG_ROOT / 'output' / 'jsons' / f'{args.dataset}.json'}")


if __name__ == "__main__":
    main()
