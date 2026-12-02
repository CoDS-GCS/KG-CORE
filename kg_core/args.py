"""
args.py — CLI argument parsing for KG-CORE.

All pipeline hyperparameters and path configurations are defined here.
If present, configs/default.yaml is loaded first and supplies fallback
values for every flag not given on the command line; explicit CLI flags
always take precedence over both the YAML and the built-in defaults.
"""

import argparse
import sys
from pathlib import Path


def _yaml_fallback_defaults() -> dict:
    """
    Load configs/default.yaml (relative to this package) as fallback defaults.

    Returns {} when the file or the 'yaml' package is missing.  Keys that do
    not correspond to a parser destination are ignored, and null values are
    skipped so they fall through to the built-in CLI defaults.
    """
    yaml_path = Path(__file__).resolve().parent.parent / "configs" / "default.yaml"
    if not yaml_path.is_file():
        return {}
    try:
        import yaml
    except ImportError:
        return {}
    try:
        values = yaml.safe_load(yaml_path.read_text()) or {}
    except Exception as exc:
        print(f"[config] Ignoring configs/default.yaml (parse error: {exc})",
              file=sys.stderr)
        return {}
    if not isinstance(values, dict):
        return {}
    return {k: v for k, v in values.items() if v is not None}


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="KG-CORE: Direction-aware, LLM-guided subgraph sampler for GFM tail prediction.",
        formatter_class=argparse.RawTextHelpFormatter,
    )

    # ── Graph traversal ──────────────────────────────────────────────────────
    parser.add_argument("--multi_hop", action="store_true", default=True)
    parser.add_argument("--no_multi_hop", action="store_false", dest="multi_hop")
    parser.add_argument(
        "--hops", type=int, default=1,
        help="BFS expansion depth (ignored when --no_multi_hop is set)."
    )
    parser.add_argument(
        "--direction",
        type=str,
        choices=["both", "incoming", "outgoing"],
        default="out",
        help="Edge traversal direction during context expansion. "
             "'out' matches the tail-prediction orientation (paper default)."
    )

    # ── Reproducibility ──────────────────────────────────────────────────────
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for the stratified sampler."
    )

    # ── Live LLM oracle ──────────────────────────────────────────────────────
    parser.add_argument(
        "--kg_name", type=str, default=None,
        help="Knowledge-graph name used in the oracle prompt (e.g. 'YAGO3'). "
             "Derived from --path_train when omitted."
    )
    parser.add_argument(
        "--provider", type=str, choices=["gemini", "openai"], default="gemini",
        help="Live-oracle LLM provider.  Keys are read from the .env file "
             "(GEMINI_API_KEY for gemini, OPENAI_API_KEY for openai)."
    )
    parser.add_argument(
        "--show_prompt", action="store_true",
        help="Print the filled oracle prompt template (Supplementary Sec. A) "
             "for every target relation and exit — no LLM is called."
    )

    # ── Oracle & sampling toggles ────────────────────────────────────────────
    parser.add_argument(
        "--use_LLM",
        action="store_true",
        help="Restrict context expansion to LLM-selected predicates."
    )
    parser.add_argument(
        "--oracle_cache_dir", type=str, default=None,
        help=(
            "Directory for caching live-oracle output, one JSON file per "
            "target relation (R4: one LLM call per relation, cached). "
            "Only used by the live oracle; no cache is written when unset."
        )
    )
    parser.add_argument(
        "--use_sampling",
        action="store_true",
        default=True,
        help="Enable stratified representative sampling (default: True)."
    )
    parser.add_argument(
        "--no_sampling",
        action="store_false",
        dest="use_sampling",
        help="Disable sampling — produce a context-only subgraph."
    )

    # ── Filter mode (early-exit shortcuts) ───────────────────────────────────
    parser.add_argument(
        "--filter_mode",
        type=str,
        choices=["full", "literal_only", "numeric_only", "literal_and_numeric", "llm_only"],
        default="full",
        help=(
            "Pipeline execution mode:\n"
            "  full                — complete KG-CORE pipeline (default)\n"
            "  literal_only        — output after literal filtering only\n"
            "  numeric_only        — output after numeric filtering only\n"
            "  literal_and_numeric — output after both literal + numeric filtering\n"
            "  llm_only            — keep only LLM-suggested predicates"
        )
    )

    # ── Sampling hyperparameters ─────────────────────────────────────────────
    parser.add_argument(
        "--beta", type=float, default=0.5,
        help="Tail-distribution smoothing exponent (0=uniform, 1=proportional)."
    )
    parser.add_argument(
        "--degree_alpha", type=float, default=0.5,
        help="Inverse-degree weighting strength for subject node sampling."
    )
    parser.add_argument(
        "--min_per_label", type=int, default=4,
        help="Minimum examples sampled per tail-entity class."
    )
    parser.add_argument(
        "--max_label_ratio", type=float, default=128,
        help="Soft upper cap multiplier on per-label sample counts (paper: gamma)."
    )

    # ── Literal detection thresholds ─────────────────────────────────────────
    parser.add_argument(
        "--literal_threshold", type=float, default=0.9,
        help="Uniqueness ratio above which a predicate is deemed literal."
    )
    parser.add_argument(
        "--numeric_threshold", type=float, default=0.9,
        help="Numeric-object prevalence above which a predicate is flagged numeric."
    )

    # ── I/O paths ────────────────────────────────────────────────────────────
    parser.add_argument(
        "--path_train", type=str,
        default="/shared_mnt/ULTRA/grail_s/yago3/versions/train_FG_YAGO3.txt"
    )
    parser.add_argument(
        "--path_test", type=str,
        default="/shared_mnt/ULTRA/grail_s/yago3/versions/test_playsFor.txt"
    )
    parser.add_argument(
        "--path_llm_preds", type=str,
        default="/shared_mnt/ULTRA/grail_s/yago3/versions/llm_preds_playsFor.txt"
    )
    parser.add_argument(
        "--train_replace_keyword", type=str, default="FG",
        help="Keyword in the train path to replace when naming the output file."
    )
    parser.add_argument(
        "--custom_output_postfix", type=str, default=None,
        help="Optional tag appended to the output filename."
    )

    # ── Apply configs/default.yaml as fallback defaults ─────────────────────
    # Only keys matching a parser destination are applied, so stale YAML keys
    # cannot silently introduce new options.  CLI flags (parsed next) always
    # take precedence over these values.
    fallbacks = _yaml_fallback_defaults()
    valid_dests = {a.dest for a in parser._actions}
    parser.set_defaults(**{k: v for k, v in fallbacks.items() if k in valid_dests})

    args = parser.parse_args(argv)

    # ── Validation ───────────────────────────────────────────────────────────
    if args.hops < 1:
        parser.error("--hops must be >= 1 (use --no_multi_hop for a flat graph).")
    if args.train_replace_keyword not in args.path_train:
        parser.error(
            f"--train_replace_keyword '{args.train_replace_keyword}' does not "
            f"occur in --path_train '{args.path_train}'. The keyword is required "
            "to derive the output filename."
        )

    return args


def build_output_path(args: argparse.Namespace) -> str:
    """Construct the output file path from args, mirroring the input train path."""
    postfix  = f"_{args.custom_output_postfix}" if args.custom_output_postfix else ""
    pred_tag = args.path_test.split("/")[-1].split("_")[-1].replace(".txt", "")
    hop_tag  = args.hops if args.multi_hop else 1
    return args.path_train.replace(
        args.train_replace_keyword,
        f"train_{pred_tag}_dir-{args.direction}_H{hop_tag}_sampling-{args.use_sampling}{postfix}",
    )
