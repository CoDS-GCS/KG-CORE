"""
pipeline.py — KG-CORE end-to-end pipeline orchestrator

Wires the six components in sequence:

  C1  profiling/profiler.py            → KGProfile
  C2  filtering/motif_denoising.py     → non_motif_preds  (early exit if filter_mode != 'full')
  C3  filtering/predicate_oracle.py    → LLMPredicateOracle
  C4  construction/sampler.py          → sampled_df, seed_entities
  C5  construction/expander.py         → context_df
  C6  construction/assembler.py        → final subgraph (written to disk)

Each component lives in its own module.  To swap or extend a component,
replace its import and call — the rest of the pipeline is unaffected.
"""

import time
from pathlib import Path

import pandas as pd

from .args import build_output_path
from .profiling.profiler import build_profile
from .filtering.motif_denoising import get_non_motif_predicates, run_filter_mode
from .filtering.predicate_oracle import LLMPredicateOracle, build_oracle_prompt
from .construction.sampler import stratified_sample
from .construction.expander import expand_context
from .construction.assembler import assemble
from .utils.env import load_env
from .utils.logging import log_performance


def run(args) -> None:
    """Execute the full KG-CORE pipeline from parsed *args*."""

    start_time = time.time()

    # .env support: keys (e.g. GEMINI_API_KEY) are loaded once, before any
    # component runs.  Real environment variables always win.
    env_vars = load_env()
    if env_vars:
        print(f"  .env loaded: {', '.join(sorted(env_vars))}")

    path_train      = args.path_train
    path_test       = args.path_test
    path_llm_preds  = args.path_llm_preds
    replace_keyword = args.train_replace_keyword
    use_llm         = args.use_LLM
    filter_mode     = args.filter_mode
    custom_postfix  = f"_{args.custom_output_postfix}" if args.custom_output_postfix else ""

    # KG name used by the oracle prompt template (Supplementary Sec. A).
    # Derived from --path_train when --kg_name is not given: the dataset
    # directory is the grandparent of the train file (…/<KG>/versions/train_FG.txt).
    kg_name = args.kg_name or Path(path_train).parent.parent.name

    # ── Load raw data ─────────────────────────────────────────────────────────
    print(f"\nLoading data for: {path_test}")
    train = pd.read_csv(path_train, header=None, sep="\t", names=["s", "p", "o"], dtype=str)
    test  = pd.read_csv(path_test,  header=None, sep="\t", names=["s", "p", "o"], dtype=str)

    llm_preds_df = None
    if use_llm or filter_mode == "llm_only":
        if not path_llm_preds:
            raise SystemExit(
                "--path_llm_preds is required when --use_LLM or "
                "--filter_mode llm_only is set."
            )
        try:
            llm_preds_df = pd.read_csv(
                path_llm_preds, header=None, sep="\t", names=["p"], dtype=str
            )
        except FileNotFoundError as exc:
            raise SystemExit(
                f"Oracle predicate file not found: {path_llm_preds} "
                f"(--path_llm_preds)"
            ) from exc

    inf_predicates = set(test["p"].unique())
    print(f"  Inference predicates : {inf_predicates}")

    # ── C1  KG Profiler ───────────────────────────────────────────────────────
    profile = build_profile(train, inf_predicates)
    log_performance("C1 · KG Profiler", start_time)

    # ── C2  Non-Motif Filtering ───────────────────────────────────────────────
    literal_preds, numeric_preds = get_non_motif_predicates(
        profile,
        literal_threshold=args.literal_threshold,
        numeric_threshold=args.numeric_threshold,
        inf_predicates=inf_predicates,
    )

    early_exit = run_filter_mode(
        mode=filter_mode,
        train=train,
        literal_preds=literal_preds,
        numeric_preds=numeric_preds,
        inf_predicates=inf_predicates,
        path_train=path_train,
        replace_keyword=replace_keyword,
        custom_postfix=custom_postfix,
        llm_preds=llm_preds_df,
        literal_threshold=args.literal_threshold,
        numeric_threshold=args.numeric_threshold,
    )
    if early_exit:
        log_performance("C2 · Non-Motif Filter (early exit)", start_time)
        return

    non_motif_preds = literal_preds | numeric_preds
    print(f"\n  Total non-motif predicates excluded: {len(non_motif_preds)}")
    log_performance("C2 · Non-Motif Filter", start_time)

    # ── Prompt-template diagnostic (--show_prompt) ────────────────────────────
    # Prints the filled oracle prompt template (Supplementary Sec. A) for
    # every target relation — KG name, R_motif predicate,#frequency list
    # (Full KG counts), and the target relation — without calling any LLM.
    if args.show_prompt:
        r_motif = set(train["p"].unique()) - non_motif_preds
        for inf_predicate in sorted(inf_predicates):
            print(
                f"\n===== LLM Prompt Template "
                f"(YAGO-style task: {inf_predicate}) =====\n"
            )
            print(
                build_oracle_prompt(
                    profile,
                    r_motif=r_motif,
                    test_predicate=inf_predicate,
                    kg_name=kg_name,
                    adaptive=True,
                )
            )
        return

    # ── C3  LLM Predicate Oracle ──────────────────────────────────────────────
    oracle_preds = None
    if use_llm:
        # Static file mode (current default).
        # Swap to LLMPredicateOracle.from_llm(...) for live querying
        # (see README "LLM Oracle: Live Mode"; the key comes from .env).
        oracle = LLMPredicateOracle.from_file(path_llm_preds)
        oracle_preds = oracle.predicates
        log_performance("C3 · LLM Predicate Oracle", start_time)

    # ── C4  Stratified Sampler ────────────────────────────────────────────────
    seed_entities = set(test["s"].unique())  # always seed from query heads

    if args.use_sampling:
        sampled_df, example_seeds = stratified_sample(
            train=train,
            inf_predicates=inf_predicates,
            profile=profile,
            beta=args.beta,
            degree_alpha=args.degree_alpha,
            min_per_label=args.min_per_label,
            max_label_ratio=args.max_label_ratio,
            seed=args.seed,
        )
        seed_entities.update(example_seeds)
    else:
        print("[ C4 · Stratified Sampler ] DISABLED — context-only mode.")
        sampled_df = pd.DataFrame(columns=["s", "p", "o"])

    log_performance("C4 · Stratified Sampler", start_time)

    # ── C5  Context Expander ──────────────────────────────────────────────────
    context_df = expand_context(
        train=train,
        seed_entities=seed_entities,
        non_motif_predicates=non_motif_preds,
        llm_predicates=oracle_preds,
        inf_predicates=inf_predicates,
        num_hops=args.hops if args.multi_hop else 1,
        direction=args.direction,
    )
    log_performance("C5 · Context Expander", start_time)

    # ── C6  Subgraph Assembler ────────────────────────────────────────────────
    output_path = build_output_path(args)
    if path_train == output_path:
        raise RuntimeError(
            "Resolved output path matches the input — would overwrite the source file. "
            "Check --train_replace_keyword."
        )
    # Derive the suffix directly from the test-file tag so the final filename
    # is built exactly once (avoids train_train_train_… duplication when the
    # input filename itself starts with the train_ convention and embeds the
    # relation name).
    pred_tag  = path_test.split("/")[-1].split("_")[-1].replace(".txt", "")
    hop_tag   = args.hops if args.multi_hop else 1
    output_suffix = (
        f"{pred_tag}_dir-{args.direction}_H{hop_tag}"
        f"_sampling-{args.use_sampling}{custom_postfix}"
    )

    assemble(
        sampled_df=sampled_df,
        context_df=context_df,
        test_df=test,
        train_size=len(train),
        path_train=path_train,
        replace_keyword=replace_keyword,
        output_suffix=output_suffix,
        use_llm=use_llm,
    )
    log_performance("C6 · Subgraph Assembler", start_time)
    log_performance("Pipeline complete", start_time)
