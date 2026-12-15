"""Loaders for the figure scripts: read the analysis outputs under results/ for
GRAMMAR_NAME (theme.py), L0 = SVO, xsmall bilingual models with share_singleton_pos=False.

    probing         results/probing/<grammar>/lang_0=svo/pos_probe_results_nofirst.csv
                    (collect_pos_probe_results.py)
    priming         results/priming/<grammar>/pe_per_seed/lang_0=svo/share_singleton_pos=False/
                    xsmall_checkpoint-<step>.csv (priming_effect_per_seed.py)
    fact recall     results/fact_recall/<grammar>/lang_0=svo/fact_recall_results.csv and
                    fact_recall_anchor_query_freq.csv (collect_fact_recall_results.py)
    LM loss         results/language_modeling/<grammar>/packed_eval_losses/lang_0=svo/
                    subset_losses/no_first_no_first_singleton/*.csv (aggregate_losses.py)

If a loader's input hasn't been generated, it prints what is missing and which script
makes it, then exits the figure script without an error (so make_figures.sh moves on).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from theme import GRAMMAR_NAME, PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results"
LANG_0 = "svo"
MODEL_SIZE = "xsmall"
SHARE_SINGLETON_POS = False
LM_TOKEN_FILTER = "no_first_no_first_singleton"


PRODUCERS = {
    "probing": "scripts/evaluate_transfer/probing/collect_pos_probe_results.py",
    "priming": "scripts/evaluate_transfer/priming/priming_effect_per_seed.py",
    "fact_recall": "scripts/evaluate_transfer/fact_recall/collect_fact_recall_results.py",
    "lm_loss": "scripts/evaluate_transfer/language_modeling/aggregate_losses.py",
}


def _skip(missing: str, task: str):
    """Exit the figure script without an error: its input has not been generated."""
    script = Path(sys.argv[0]).name
    print(f"Skipping {script}: {missing} not found (run {PRODUCERS[task]})")
    sys.exit(0)


def _require(path: Path, task: str) -> Path:
    if not path.exists():
        _skip(path.relative_to(PROJECT_ROOT), task)
    return path


def _require_glob(directory: Path, pattern: str, task: str, single: bool = True) -> list[Path]:
    paths = sorted(directory.glob(pattern))
    if not paths:
        _skip((directory / pattern).relative_to(PROJECT_ROOT), task)
    assert not single or len(paths) == 1, f"expected one {directory / pattern}, found {[str(p) for p in paths]}"
    return paths


# ---------------------------------------------------------------------------
# Probing
# ---------------------------------------------------------------------------


def probe_results() -> pd.DataFrame:
    """Per-seed probe results at the final checkpoint (share_singleton_pos=False)."""
    df = pd.read_csv(_require(RESULTS_DIR / "probing" / GRAMMAR_NAME / f"lang_0={LANG_0}" / "pos_probe_results_nofirst.csv", "probing"))
    df = df[(df["share_singleton_pos"] == SHARE_SINGLETON_POS) & (df["model_size"] == MODEL_SIZE)]
    return df[df["checkpoint_step"] == df["checkpoint_step"].max()].copy()


# ---------------------------------------------------------------------------
# Priming
# ---------------------------------------------------------------------------


def priming_per_seed() -> pd.DataFrame:
    """One row per (prime, L1, prop_shared, seed, direction, structure); pe in nats."""
    stats_dir = (RESULTS_DIR / "priming" / GRAMMAR_NAME / "pe_per_seed" / f"lang_0={LANG_0}"
                 / f"share_singleton_pos={SHARE_SINGLETON_POS}")
    (path,) = _require_glob(stats_dir, f"{MODEL_SIZE}_checkpoint-*.csv", "priming")
    return pd.read_csv(path)


def priming_seed_summary(by=(), pool_primes=False) -> pd.DataFrame:
    """Priming effect (bits): mean and +/- 1 SD across the 3 pretraining seeds.

    Within each seed, averages over every factor not in `by` ("direction" and/or
    "structure"; and over prime type if `pool_primes`), then takes mean and SD across
    seeds. The design is balanced, so the seed means equal calculate_priming_effect.py's
    mixed-model estimates (pe_summary).

    Returns one row per (prime unless pooled, lang_1, prop_shared, *by) with columns
    value, sd, sd_lo, sd_hi. direction is "into_L0" / "into_L1"; structure is the raw
    label (active, passive, adj, relclause).
    """
    df = priming_per_seed()
    keys = ([] if pool_primes else ["prime"]) + ["lang_1", "prop_shared"] + list(by)
    per_seed = df.groupby(keys + ["seed"], as_index=False)["pe"].mean()
    out = per_seed.groupby(keys)["pe"].agg(value="mean", sd="std").reset_index()
    out[["value", "sd"]] = out[["value", "sd"]] / np.log(2)  # nats -> bits
    out["sd_lo"] = out["value"] - out["sd"]
    out["sd_hi"] = out["value"] + out["sd"]
    return out


# ---------------------------------------------------------------------------
# Fact recall
# ---------------------------------------------------------------------------


def _fact_recall_dir():
    return RESULTS_DIR / "fact_recall" / GRAMMAR_NAME / f"lang_0={LANG_0}"


def cross_lingual_fact_recall() -> pd.DataFrame:
    """Cross-lingual fact recall with a shared query token: one row per (L1, prop_shared,
    target_shared, seed, swap_fact_splits, split), only the tested language's rows
    (train_0_test_1 evaluated in L1, train_1_test_0 in L0). target_shared is a bool."""
    df = pd.read_csv(_require(_fact_recall_dir() / "fact_recall_results.csv", "fact_recall"),
                     dtype={"query_shared": str, "target_shared": str})
    df = df[(df["share_singleton_pos"] == SHARE_SINGLETON_POS) & (df["model_size"] == MODEL_SIZE)
            & (df["eval_type"] == "cross_lingual") & (df["query_shared"] == "True") & (df["target_shared"] != "all")]
    return df.assign(target_shared=df["target_shared"] == "True")


def fact_anchor_query_freq() -> pd.DataFrame:
    """One row per cross-lingual test prompt (per seed) with its query / anchor / target
    concepts, whether each is shared, and the query / anchor pretraining counts."""
    df = pd.read_csv(_require(_fact_recall_dir() / "fact_recall_anchor_query_freq.csv", "fact_recall"))
    return df[(df["share_singleton_pos"] == SHARE_SINGLETON_POS) & (df["model_size"] == MODEL_SIZE)]


# ---------------------------------------------------------------------------
# Language modeling loss
# ---------------------------------------------------------------------------


def lm_subset_losses() -> pd.DataFrame:
    """Per-seed bilingual vs mono-1 losses over token subsets (no_first_no_first_singleton),
    vocab_status pooled: one row per (lang_1, prop_shared, seed, target, subset) with n,
    bi_nll, mono_nll and delta = mono_nll - bi_nll."""
    subset_dir = (RESULTS_DIR / "language_modeling" / GRAMMAR_NAME / "packed_eval_losses" / f"lang_0={LANG_0}"
                  / "subset_losses" / LM_TOKEN_FILTER)
    paths = _require_glob(subset_dir, "*.csv", "lm_loss", single=False)
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df = df[(df["share_singleton_pos"] == SHARE_SINGLETON_POS) & (df["vocab_status"] == "all")]
    return df.drop(columns="vocab_status")


def lm_loss_summary() -> pd.DataFrame:
    """All eval tokens: mean and SD over seeds of delta, per (lang_1, prop_shared, target)."""
    df = lm_subset_losses()
    df = df[df["subset"] == "all"]
    return (df.groupby(["lang_1", "prop_shared", "target"], as_index=False)
            .agg(n_seeds=("seed", "nunique"), delta=("delta", "mean"), delta_sd=("delta", "std")))


def lm_loss_per_seed_by_sel_class() -> pd.DataFrame:
    """Per-seed n and delta per selectional class (N[+feat], N[-feat], V[-], V[subj],
    V[obj], V[subj+obj]), plus the total over all eval tokens as sel_class "all"."""
    df = lm_subset_losses()
    df = df[(df["subset"] == "all") | df["subset"].str.startswith("sel_class=")]
    df = df.assign(sel_class=df["subset"].str.removeprefix("sel_class="))
    return df[["lang_1", "prop_shared", "seed", "target", "sel_class", "n", "delta"]]
