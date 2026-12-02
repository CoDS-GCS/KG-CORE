"""
filtering/predicate_oracle.py — C3: LLM Predicate Oracle

Identifies task-relevant predicates for a given inference relation.

Two modes are supported:

  Static (current pipeline default)
  ─────────────────────────────────
  Loads a pre-computed predicate list from a flat file (one predicate per
  line).  Mirrors the original llm_preds.txt design.  No LLM call is made.

  Live (paper default, Section 4.3)
  ─────────────────────────────────
  Prompts an LLM with the R_motif predicate frequency distribution (the
  post-non-motif-filtering vocabulary) and the target inference predicate r,
  returning the predicates judged structurally and semantically relevant.
  Selection is adaptive by default (no fixed k), matching the paper, and the
  output is cached per relation (R4) when a cache directory is supplied.

Usage
-----
  oracle = LLMPredicateOracle.from_file(path_llm_preds)
  # or
  oracle = LLMPredicateOracle.from_llm(
      profile, test_predicate,
      motif_predicates=non_motif_clean_predicates,
      cache_path="oracle_cache/isAffiliatedTo.json",
  )

  filtered_graph = oracle.filter_graph(train, struct_predicates)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Set

import pandas as pd

from ..profiling.profiler import KGProfile

# Default backend named in the paper (Section 6.1: "The default oracle is
# Gemini 3.5 Flash in adaptive mode").  Any OpenAI-compatible endpoint works;
# pass model="gpt-4o" (or another identifier) to override.
DEFAULT_LLM_MODEL = "gemini-3.5-flash"


class LLMPredicateOracle:
    """
    Wraps the set of task-relevant predicates selected by the oracle.

    Attributes
    ----------
    predicates : set[str]
        The predicates deemed relevant for the inference task.
    source : str
        How the predicates were obtained ('file', 'llm', or 'cache').
    """

    def __init__(self, predicates: Set[str], source: str = "unknown") -> None:
        self.predicates = predicates
        self.source = source

    # ── Constructors ──────────────────────────────────────────────────────────

    @classmethod
    def from_file(cls, path: str) -> "LLMPredicateOracle":
        """Load predicates from a pre-computed flat file (tab-separated, column 'p')."""
        df = pd.read_csv(path, header=None, sep="\t", names=["p"], dtype=str)
        predicates = set(df["p"].dropna().str.strip().unique())
        print(
            f"[ C3 · LLM Oracle ] Loaded {len(predicates)} predicates "
            f"from: {Path(path).name}"
        )
        return cls(predicates=predicates, source="file")

    @classmethod
    def from_llm(
        cls,
        profile: KGProfile,
        test_predicate: str,
        kg_name: Optional[str] = None,
        non_motif_predicates: Optional[Set[str]] = None,
        adaptive: bool = True,
        top_k: Optional[int] = None,
        model: str = DEFAULT_LLM_MODEL,
        provider: str = "gemini",
        api_key: Optional[str] = None,
        cache_path: Optional[str] = None,
    ) -> "LLMPredicateOracle":
        """
        Query an LLM at runtime to select task-relevant predicates.

        The prompt follows the template of Supplementary Section A verbatim:
        the predicate frequencies of R_motif in the Full KG, the KG name, and
        the target relation r.  Selection is adaptive by default (the model
        returns every predicate it judges relevant); pass adaptive=False with
        top_k=k for fixed-size selection.  The returned names are intersected
        with R_motif, so R_r is always structural (Eq. 4).

        Parameters
        ----------
        profile : KGProfile
            Output of the KG Profiler — provides predicate_counts (frequencies
            of every predicate in the Full KG).
        test_predicate : str
            The relation r from test queries (h, r, ?).
        kg_name : str, optional
            Name of the knowledge graph used in the prompt (e.g. 'YAGO3').
            Derived from --path_train when omitted.
        non_motif_predicates : set[str], optional
            R_lit from Non-Motif Filtering (C2).  R_motif is the full
            predicate vocabulary minus this set (Eq. 4).
        adaptive : bool
            Adaptive selection (default, per paper).  When False, top_k is
            used.
        top_k : int, optional
            Number of predicates to request in top-k mode.
        model : str
            LLM identifier (default: the paper's 'gemini-3.5-flash').
        provider : str
            'gemini' (Google AI endpoint, key from .env GEMINI_API_KEY) or
            'openai' (OpenAI API, key from .env OPENAI_API_KEY).
        api_key : str, optional
            API key.  Falls back to the provider key loaded from .env.
        cache_path : str, optional
            JSON file used to cache this relation's oracle output (R4).  When
            given and the file exists, the LLM is not called.
        """
        # ── Cache lookup (R4: amortize the LLM cost per relation) ────────────
        if cache_path and Path(cache_path).is_file():
            with open(cache_path) as fh:
                cached = json.load(fh)
            predicates = set(str(p) for p in cached.get("predicates", []))
            r_motif = _r_motif(profile, non_motif_predicates)
            predicates &= r_motif
            print(
                f"[ C3 · LLM Oracle ] Cache hit for '{test_predicate}': "
                f"{len(predicates)} predicates from {cache_path}"
            )
            return cls(predicates=predicates, source="cache")

        prompt = build_oracle_prompt(
            profile,
            r_motif=_r_motif(profile, non_motif_predicates),
            test_predicate=test_predicate,
            kg_name=kg_name or _derive_kg_name(),
            adaptive=adaptive,
            top_k=top_k,
        )
        predicates = _call_llm(prompt, model=model, provider=provider,
                               api_key=api_key)
        r_motif = _r_motif(profile, non_motif_predicates)
        discarded = predicates - r_motif
        predicates &= r_motif
        if discarded:
            print(
                f"[ C3 · LLM Oracle ] Discarded {len(discarded)} "
                f"non-structural predicates: {discarded}"
            )
        print(
            f"[ C3 · LLM Oracle ] Retrieved {len(predicates)} predicates "
            f"from {model} for predicate '{test_predicate}'"
            + (f" (top_k={top_k})" if not adaptive else " (adaptive)")
        )

        # ── Cache store (R4) ──────────────────────────────────────────────────
        if cache_path:
            cache_file = Path(cache_path)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with open(cache_file, "w") as fh:
                json.dump(
                    {"relation": test_predicate, "predicates": sorted(predicates)},
                    fh, indent=2,
                )
            print(f"[ C3 · LLM Oracle ] Cached R_r → {cache_path}")

        return cls(predicates=predicates, source="llm")

    # ── Filtering helper ──────────────────────────────────────────────────────

    def filter_graph(
        self,
        graph: pd.DataFrame,
        struct_predicates: Set[str],
    ) -> pd.DataFrame:
        """
        Return the subgraph restricted to oracle-selected predicates,
        further intersected with the non-motif-filtered predicate set (C2).
        """
        allowed = self.predicates & struct_predicates
        filtered = graph[graph["p"].isin(allowed)]
        print(
            f"[ C3 · LLM Oracle ] Graph filtered: "
            f"{len(filtered):,} / {len(graph):,} triples retained "
            f"({len(allowed)} oracle-allowed predicates)"
        )
        return filtered


# ── Private helpers ───────────────────────────────────────────────────────────

_GEMINI_OPENAI_BASE_URL = (
    "https://generativelanguage.googleapis.com/v1beta/openai/"
)


def _r_motif(profile: KGProfile, non_motif_predicates: Optional[Set[str]]) -> Set[str]:
    """R_motif = the full predicate vocabulary minus the non-motif set (Eq. 4)."""
    r_motif = set(profile.predicate_counts.index)
    if non_motif_predicates:
        r_motif -= non_motif_predicates
    return r_motif


def _derive_kg_name(profile: KGProfile = None) -> str:
    """Best-effort KG name for the prompt when none is supplied."""
    return ""


def build_oracle_prompt(
    profile: KGProfile,
    r_motif: Set[str],
    test_predicate: str,
    kg_name: str,
    adaptive: bool = True,
    top_k: Optional[int] = None,
) -> str:
    """
    Build the LLM oracle prompt using the template of Supplementary
    Material, Section A ("LLM Prompt Template"), verbatim.

    Template parameters filled here:
      * KG name            — e.g. 'YAGO3'  (paper example)
      * predicate,#frequency list — the frequency of every predicate of
        R_motif in the Full KG (from the profile Σ), e.g.
        'http://…/isLocatedIn, 2074695'
      * target relation    — the task / r

    Selection is adaptive (no k) per the paper; pass top_k for fixed-size
    selection.
    """
    counts = profile.predicate_counts[profile.predicate_counts.index.isin(r_motif)]
    freq_lines = "\n".join(f"{p}, {int(c)}" for p, c in counts.items())

    sep_freq = "\u2014\u2014\u2014\u2014\u2014- predicate frequency \u2014\u2014\u2014\u2014\u2014\u2014\u2014"
    sep_close = "\u2014" * 21

    return (
        "You are an expert in machine learning feature selection for Graph "
        "Foundation Models, specifically for Link-prediction (tail prediction) "
        "inference tasks with In-Context Learning.\n"
        f"The following describes the {kg_name} knowledge graph schema, "
        "detailing the relationships between graph entities in a series of "
        "triples, one triple per line.\n"
        'The schema is in the format: "predicate,#frequency\n'
        f"{sep_freq}\n"
        f"{freq_lines}\n"
        f"{sep_close}\n"
        "Given the above predicate count, select the most appropriate features "
        f"for the task {test_predicate.split('/')[-1].split('#')[-1]}. Try to balance between predicates "
        "with semantic relevance and those with higher frequency.\n"
        "Only output full predicates. No explanation"
    )


def _resolve_api_key(provider: str, api_key: Optional[str]) -> str:
    """Resolve the provider API key from the .env file / environment."""
    from ..utils.env import load_env, get_env
    load_env()
    if api_key:
        return api_key
    if provider == "gemini":
        key = get_env("GEMINI_API_KEY") or get_env("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError(
                "Gemini API key not found.  Add it to your .env file "
                "(GEMINI_API_KEY=...) or export GEMINI_API_KEY — "
                "see .env.example."
            )
        return key
    key = get_env("OPENAI_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENAI_API_KEY not found.  Add it to your .env file "
            "(OPENAI_API_KEY=...) or export OPENAI_API_KEY — "
            "see .env.example."
        )
    return key


def _call_llm(
    prompt: str,
    model: str,
    provider: str = "gemini",
    api_key: Optional[str] = None,
) -> Set[str]:
    """Send *prompt* to the specified LLM and parse the returned predicate list."""
    try:
        import openai
    except ImportError as exc:
        raise ImportError(
            "Live LLM oracle requires the 'openai' package: pip install openai"
        ) from exc

    import os
    api_key = _resolve_api_key(provider, api_key)
    if provider == "gemini":
        # Google's OpenAI-compatible endpoint: same client, Gemini models.
        base_url = _GEMINI_OPENAI_BASE_URL
    else:
        base_url = None  # default OpenAI endpoint

    client = openai.OpenAI(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
    )
    raw = response.choices[0].message.content.strip()

    predicates: Set[str] = set()
    # Parse attempt 1: a JSON array of predicates (machine-friendly backends).
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            predicates = set(str(p).strip() for p in parsed)
    except (json.JSONDecodeError, ValueError):
        pass

    # Parse attempt 2 (the template asks for "full predicates", i.e. plain
    # lines): keep every non-empty, non-separator line as a predicate.
    if not predicates:
        for line in raw.splitlines():
            cand = line.strip().strip(",;").strip()
            if not cand or cand.startswith("\u2014") or cand.startswith("#"):
                continue
            cand = cand.lstrip("-\u2014 ").strip()
            if cand and not cand.lower().startswith("predicate"):
                predicates.add(cand)

    if not predicates:
        raise RuntimeError(
            f"LLM oracle returned an unparseable response:\n{raw}"
        )
    return predicates
