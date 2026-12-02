# KG-CORE
<p align="center">
  <img src="Figures/architecture.png" alt="Figure Description" width="500">
</p>
**Knowledge Graph Context and Representative-Example Subgraph Sampler**
\
Knowledge graph foundation models (KGFMs) eliminate training a new model for every KG and task. A pretrained KGFM answers link prediction queries over an unseen KG, provided to the model as an inference graph. The KGFM reasons over the transferable relational patterns in this graph, known as motifs. The inference graph is the model's only source of the KG structure and semantics, and its quality determines both prediction accuracy and inference cost. Real KGs contain many irrelevant predicates and non-motif structures, which dilute the task-relevant motifs and mislead the KGFM. Standard KGFM inference loads the entire KG into memory, so it fails with out-of-memory errors on large KGs and incurs high latency. Topology-based sampling is semantically blind, so its reduced graphs retain this noise. Sampling methods designed for training approximate gradients provide no representative examples for zero-shot inference. We propose KG-CORE, a modular framework that constructs a compact motif-centric inference subgraph per query. KG-CORE filters non-motif and irrelevant predicates using statistical profiling and LLM-guided selection. It then combines representative in-context examples with bounded multi-hop expansion around the query entities. We evaluate KG-CORE on three real KGs of up to 118M triples, one to two orders of magnitude larger than existing KGFM benchmarks. KG-CORE matches or exceeds full-KG Hits@10 across three state-of-the-art KGFMs: ULTRA, MOTIF, and FLOCK. It reduces memory by up to 97% and inference time by up to 50X. It enables inference where full-KG inference fails. KG-CORE is model-agnostic, uses one fixed configuration across all KGs and tasks, and requires no retraining.
A direction-aware, LLM-guided pipeline for task-specific subgraph extraction, targeting tail prediction (h, r, ?) in Graph Foundation Models (GFMs).

---

## Overview

Rather than feeding a full knowledge graph to a GFM, KG-CORE extracts a compact, semantically focused subgraph that combines:

- **Representative in-context examples**: stratified, degree-aware samples for each inference predicate.
- **Structural neighborhood**: directional multi-hop BFS from query entities.
- **Oracle-guided predicate filtering**: LLM-selected predicates restrict the search space to relations relevant to the inference task.

---

## Repository Structure

```
KG-CORE/
├── run_kgcore.py              # Entry point
├── download_data.py           # Fetch Full-KG evaluation data from Hugging Face
├── configs/
│   └── default.yaml           # Fallback defaults (loaded when flags are absent)
├── requirements.txt           # Dependencies
├── datasets/                  # Per-task data: test queries + LLM-oracle
│   │                          #   predicate files (committed); Full KGs are
│   │                          #   fetched via download_data.py (ignored)
├── kg_core/
│   ├── __init__.py
│   ├── args.py                # CLI flags + output path builder
│   ├── pipeline.py            # Orchestrator (wires filtering–construction)
│   ├── profiling/
│   │   └── profiler.py        #  · KG Profiler
│   ├── filtering/
│   │   ├── motif_denoising.py #  · Non-Motif Filtering + early-exit modes
│   │   └── predicate_oracle.py#  · LLM Predicate Oracle
│   ├── construction/
│   │   ├── sampler.py         #  · Stratified Sampler
│   │   ├── expander.py        #  · Context Expander
│   │   └── assembler.py       #  · Subgraph Assembler
│   └── utils/
│       ├── io.py              # save_triples
│       └── logging.py         # log_performance
└── kgfms/                     # Bundled KGFM inference (one dir per model)
    ├── ultra/                 # ULTRA KGFM — fully self-contained
    │   ├── ultra_inference.py # Run ULTRA on a KG-CORE subgraph
    │   ├── configs/
    │   │   └── ultra_inference.yaml # ULTRA inference config
    │   ├── script/
    │   │   └── run.py         # ULTRA training/inference driver (bundled)
    │   ├── ultra/             # ULTRA model package (bundled, unmodified)
    │   ├── ckpts/
    │   │   └── ultra_4g.pth   # Pretrained ULTRA 4-graph checkpoint
    │   ├── kg-datasets/       # Staged datasets + processed cache (runtime)
    │   └── output/            # ULTRA logs & predictions (runtime)
    ├── motif/                 # MOTIF KGFM — fully self-contained
    │   ├── motif_inference.py # Run MOTIF on a KG-CORE subgraph
    │   ├── configs/
    │   │   └── motif_inference.yaml # MOTIF inference config
    │   ├── script/run.py      # MOTIF driver (bundled)
    │   ├── motif/             # MOTIF model package (bundled, unmodified)
    │   ├── ckpts/
    │   │   └── motif_3g.pth   # Pretrained MOTIF 3-graph checkpoint
    │   ├── kg-datasets/       # (runtime)
    │   └── output/            # (runtime)
    └── flock/                 # FLOCK KGFM (entity / tail prediction)
        ├── flock_inference.py # Run FLOCK on a KG-CORE subgraph
        ├── configs/
        │   └── flock_inference.yaml # FLOCK zero-shot inference config
        ├── src_entity/        # FLOCK entity-prediction code (bundled)
        ├── checkpoints/
        │   └── flock_entity.pth # Pretrained FLOCK entity checkpoint
        ├── install_walker.sh  # graph_walker dependency installer
        ├── kg-datasets/       # (runtime)
        └── output/            # (runtime)
```

---

## Full-KG Evaluation Data (Hugging Face)

The three real KGs used in the paper (YAGO3, BioKG, MAG — up to 118M triples)
are too large for git. The **Full KGs** are therefore hosted, zstd-compressed
and md5-verified, at

**https://huggingface.co/datasets/afandi794/KG-CORE-full-kgs**

The small per-task files **are** in this repository under `datasets/` — the
target-relation test queries (`test*.txt`) and the static LLM-oracle
predicate selections (`llm_preds*.txt`) for all 14 tasks, e.g.
`datasets/yago3/test_graduatedFrom.txt`, `datasets/biokg_GO_BP/llm_preds.txt`.

`download_data.py` fetches the Full KG for a task, verifies its checksum,
and places it next to the committed test/oracle files:

```bash
pip install huggingface_hub        # + the zstd binary (decompression only)
                                   # public repo — no HF login required

python download_data.py --kg yago3 --task graduatedFrom   # one task
python download_data.py --kg biokg                        # all BioKG tasks
python download_data.py --all                             # everything (~30 GB)
python download_data.py --list
```

After downloading, reproduce the paper end-to-end:

```bash
python run_kgcore.py \
    --path_train datasets/yago3/train_FG_graduatedFrom.txt \
    --path_test  datasets/yago3/test_graduatedFrom.txt \
    --path_llm_preds datasets/yago3/llm_preds_graduatedFrom.txt \
    --use_LLM --direction outgoing --hops 1 --kg_name YAGO3

python kgfms/ultra/ultra_inference.py     # and/or motif / flock drivers
```

Target-relation triples are removed from every Full-KG file (no leaked test
triples; the `--seed 42` default of `run_kgcore.py` reproduces the paper's
subgraphs).

---

## Installation

```bash
pip install -r requirements.txt      # pandas, tqdm, PyYAML
# For the live LLM oracle (optional — the default pipeline uses a static
# predicate file and calls no LLM):
pip install openai
```

---

## Usage

```bash
# Full pipeline with LLM oracle (static file)
python run_kgcore.py \
    --path_train /data/train_FG.txt \
    --path_test  /data/test.txt \
    --path_llm_preds /data/llm_preds.txt \
    --use_LLM \
    --direction both \
    --hops 1

# Context-only (no stratified sampling)
python run_kgcore.py \
    --path_train /data/train_FG.txt \
    --path_test  /data/test.txt \
    --no_sampling

# Early-exit diagnostic modes
python run_kgcore.py --path_train /data/train_FG.txt --path_test /data/test.txt \
    --filter_mode literal_only

python run_kgcore.py --path_train /data/train_FG.txt --path_test /data/test.txt \
    --filter_mode llm_only --use_LLM
```

Notes:
- `--train_replace_keyword` (default `FG`) must occur in `--path_train`; it is
  replaced to derive the output filename (e.g. `train_FG.txt` →
  `train_<task>_dir-<D>_H<H>_sampling-<True|False>.txt`).
- If present, `configs/default.yaml` supplies fallback values for flags not
  given on the command line; explicit CLI flags always win.

---

## Key Hyperparameters

| Flag | Default | Description |
|---|---|---|
| `--beta` | 0.5 | Tail-distribution smoothing (0=uniform, 1=proportional) |
| `--degree_alpha` | 0.5 | Inverse-degree weighting for node sampling |
| `--direction` | out | BFS direction: `outgoing` / `incoming` / `both` (`out` matches the tail-prediction orientation) |
| `--hops` | 1 | BFS expansion depth |
| `--min_per_label` | 4 | Minimum examples per tail-entity class |
| `--max_label_ratio` | 128 | Soft upper cap on per-label sample count (paper: γ) |
| `--seed` | 42 | Random seed for the stratified sampler |
| `--literal_threshold` | 0.9 | Uniqueness ratio threshold for literal detection |
| `--numeric_threshold` | 0.9 | Numeric prevalence threshold |

---

## Ablation Conditions

KG-CORE's modular design directly supports the ablation study:

| Ablation | Flag |
|---|---|
| Disable stratified sampling | `--no_sampling` |
| Depth: second / third hop | `--hops 2` / `--hops 3` |
| Traversal: outgoing only | `--direction outgoing` |
| Traversal: incoming only | `--direction incoming` |
| No LLM oracle | omit `--use_LLM` |

---

## LLM Oracle: Live Mode

The pipeline's default oracle is **static**: predicates are loaded from a flat
file (`--path_llm_preds`), and no LLM is called.  The paper's default oracle
(Section 4.3 — adaptive selection over the post-filtering vocabulary, one
cached call per relation) is implemented in
`LLMPredicateOracle.from_llm` and can be enabled by replacing the call in
`pipeline.py`:

```python
# Current (static file)
oracle = LLMPredicateOracle.from_file(path_llm_preds)

# Live mode (requires an API key from .env)
oracle = LLMPredicateOracle.from_llm(
    profile=profile,
    test_predicate=list(inf_predicates)[0],
    kg_name=kg_name,                               # e.g. 'YAGO3'
    non_motif_predicates=non_motif_preds,          # prompt lists R_motif only
    adaptive=True,                                 # paper: adaptive selection
    provider="gemini",                             # or "openai"
    cache_path="oracle_cache/isAffiliatedTo.json", # R4: cached per relation
)
```

### API key via `.env`

Create a `.env` file (copy `.env.example`) next to `run_kgcore.py` — or in the
directory you run from — and add the key for your provider:

```
GEMINI_API_KEY=your-google-ai-studio-key
# OPENAI_API_KEY=your-openai-key      # only for --provider openai
```

`.env` is gitignored.  The key is loaded automatically by the pipeline
(`GEMINI_API_KEY` for `--provider gemini`, which uses Google's
OpenAI-compatible endpoint; `OPENAI_API_KEY` for `--provider openai`).

To inspect the filled prompt template (Supplementary Section A) without
calling any LLM, add `--show_prompt`:

```bash
python run_kgcore.py --path_train /data/train_FG.txt --path_test /data/test.txt \
    --show_prompt
```

The template is filled with the KG name (derived from `--path_train`, or set
`--kg_name` explicitly), the `predicate,#frequency` list of every predicate of
R_motif counted in the Full KG, and the target relation — exactly the three
parameters of the template.  The prompt follows Supplementary Section A
verbatim.

---

## KGFM Inference (fully self-contained, per model)

Each KGFM lives in its own directory under `kgfms/` and bundles everything it
needs — model package, driver, checkpoint, and config — so inference runs
entirely inside that directory. Staged datasets (`kg-datasets/`) and logs
(`output/`) are also written there, keeping the KG-CORE root clean.

All three drivers work the same way: they stage the KG-CORE subgraph (+ the
target-relation queries) into a generic `kgcore` dataset slot, rebuild the
model's dataset cache, render the bundled config with absolute paths, and
launch inference. Metrics (MRR / Hits@10) are printed at the end and appended
to `<kgfm>/output/jsons/kgcore.json` under the `--method` key (default
`KG-CORE`).

```bash
# from the KG-CORE root — infer with any KGFM on the subgraph produced by
# run_kgcore.py (YAGO3/graduatedFrom example):
python kgfms/ultra/ultra_inference.py
python kgfms/motif/motif_inference.py
python kgfms/flock/flock_inference.py

# explicit paths (relative to the KG-CORE root) — same for all drivers:
python kgfms/<kgfm>/<kgfm>_inference.py \
    --subgraph datasets/yago3/train_train_graduatedFrom_dir-outgoing_H1_sampling-True_graduatedFrom.txt \
    --test datasets/yago3/test_graduatedFrom.txt \
    --method KG-CORE
```

Outputs stay inside each KGFM directory:

```
kgfms/<kgfm>/kg-datasets/grail/kgcore/          # staged dataset + processed cache
kgfms/<kgfm>/output/<Model>/kgcore/<timestamp>/ # log.txt, results
kgfms/<kgfm>/output/jsons/kgcore.json           # MRR / Hits@10 (appended per run)
```

### Notes

- Every driver takes the **subgraph** file written by `run_kgcore.py`
  (the `train_<task>_dir-<D>_H<H>_sampling-<True|False>.txt` file), not the
  full-KG input.
- No `__pycache__` is created in the repository (`sys.dont_write_bytecode`
  is set in every driver; the child processes inherit
  `PYTHONDONTWRITEBYTECODE=1`). The `processed/` cache is the only binary
  artifact and is regenerated per run.
- The `kgcore` dataset slot registered in each bundled `datasets.py` makes
  any KG-CORE task work without registering new dataset classes.

### ULTRA

Pretrained ULTRA 4-graph checkpoint (`ckpts/ultra_4g.pth`), `ultra/` model
package, driver `script/run.py`; zero-epoch inference with
`configs/ultra_inference.yaml`.

### MOTIF

Pretrained MOTIF 3-graph checkpoint (`ckpts/motif_3g.pth`), `motif/` model
package, driver `script/run.py`; zero-epoch inference with
`configs/motif_inference.yaml` (HCNet relation model + IndNBFNet entity
model, `use_triton: yes`).

### FLOCK (entity / tail prediction)

Pretrained entity checkpoint (`checkpoints/flock_entity.pth`), `src_entity/`
code, zero-shot inference with `configs/flock_inference.yaml`
(`walk_num: 128`, `walk_len: 128`, 6 refinements — the configuration used for
the KG-CORE evaluation). FLOCK's random-walk kernel requires the
`graph_walker` package: run `kgfms/flock/install_walker.sh` or see
`kgfms/flock/how_to_install_graph.txt` (a pip-installable build is already
present in this environment). FLOCK inference is the slowest of the three
(~1–3 h for 1,000 queries vs. seconds/minutes for ULTRA and MOTIF).

### End-to-end example

```bash
python run_kgcore.py \
    --path_train datasets/yago3/train_FG_graduatedFrom.txt \
    --path_test  datasets/yago3/test_graduatedFrom.txt \
    --path_llm_preds datasets/yago3/llm_preds_graduatedFrom.txt \
    --use_LLM --direction outgoing --hops 1 --kg_name YAGO3

python kgfms/ultra/ultra_inference.py
python kgfms/motif/motif_inference.py
python kgfms/flock/flock_inference.py
```

`datasets/yago3/train_FG_graduatedFrom.txt` is the full-KG input of the
bundled example (~0.9 GB); it is only needed to re-run `run_kgcore.py`, not
for KGFM inference.
