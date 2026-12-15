"""
Collect fact-recall accuracy at the end of finetuning from finetune.py's
per-prompt generations
    results/fact_recall/eval_logs/<grammar>/<size>/lang_0=<l0>/<run dir>/seed=<seed>/fact_eval_final_generations.jsonl
(and fact_eval_final_generations_swap_fact_splits.jsonl for swapped-split runs)
into a long-format CSV, one per grammar and L0 of the runs, with one row per seed:
    results/fact_recall/<grammar>/lang_0=<l0>/fact_recall_results.csv

Each eval prompt carries one query token (the PROPN or ADJ in the prompt) and asks
for one target token; either can be shared vocab ("?" surface prefix) or exclusive
to its language. Rows are split by
    query_shared, target_shared   True / False, plus "all" (pooled)
and by fact split x eval language, with
    eval_type   in_language (the fact was trained in the eval language) or
                cross_lingual (trained only in the other language: train_0_test_1
                evaluated in L1, train_1_test_0 in L0) or
                untrained (train_<i>_only evaluated in the other language)
Columns: n (eval prompts), n_correct, gen_acc = n_correct / n (greedy next token is
an accepted target).

If the grammar has pretrain_concept_freq.csv (pretrain_concept_freq.py), also writes
    results/fact_recall/<grammar>/lang_0=<l0>/fact_recall_anchor_query_freq.csv
with one row per cross-lingual test prompt (per seed):
    query       the PROPN / ADJ concept in the test prompt
    anchor      the query concept of the `parallel` fact (trained in both languages)
                with the same target as the test fact, in the eval language
    target      the recalled concept
    *_shared    whether that token is shared vocab
    pos_differs whether the fact's target POS differs between L0 and L1
    query_freq, anchor_freq   per-language pretraining count of the concept
    gen_correct
"""
import json
import logging
import pathlib

import fire
import pandas as pd

from finetune import FACT_EVAL_LOGS_DIR, GENERATIONS_FILES
from src.tasks.fact_recall.dataset import ELIGIBLE_SPLITS
from src.utils import PROJECT_ROOT, get_langs_and_prop_shared_from_dirname, get_logger

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)
log = get_logger(__name__)

OUTPUT_DIR = PROJECT_ROOT / "results/fact_recall"
CONCEPT_FREQ_FILE = "pretrain_concept_freq.csv"

RUN_KEYS = ["grammar_name", "lang_0", "lang_1", "prop_shared", "share_singleton_pos", "swap_fact_splits", "model_size"]
CELL_KEYS = ["step", "split", "eval_lang", "eval_type", "query_shared", "target_shared"]
COLUMNS = [*RUN_KEYS, "seed", *CELL_KEYS, "n", "n_correct", "gen_acc"]
SPLIT_ORDER = ["parallel", "train_0_only", "train_1_only", "train_0_test_1", "train_1_test_0"]
QUERY_POS = ("PROPN", "ADJ")


def _is_shared(token: str) -> bool:
    return token.startswith("?")


def _query_token(prompt: str) -> str:
    """The single PROPN / ADJ token of an eval prompt (e.g. "!ADJ962 !COP1 !T1")."""
    tokens = [t for t in prompt.split() if t.lstrip("!?").startswith(QUERY_POS)]
    assert len(tokens) == 1, f"expected one PROPN / ADJ query token in prompt {prompt!r}"
    return tokens[0]


def eval_type(split: str, eval_lang: int) -> str:
    if split in ELIGIBLE_SPLITS[eval_lang]:
        return "in_language"
    return "cross_lingual" if split.endswith(f"_test_{eval_lang}") else "untrained"


def load_generations(gen_path: pathlib.Path) -> pd.DataFrame:
    """One run's generations at its final step."""
    with open(gen_path) as f:
        gens = pd.DataFrame([json.loads(line) for line in f])
    return gens[gens["step"] == gens["step"].max()]


def run_rows(gens: pd.DataFrame) -> pd.DataFrame:
    """One row per (split, eval_lang, query_shared, target_shared) of one run's
    final-step generations, plus rows pooling query_shared and / or target_shared ("all")."""
    df = pd.DataFrame({
        "step": gens["step"],
        "split": gens["split"],
        "eval_lang": gens["lang_id"],
        "query_shared": gens["prompt"].map(lambda p: _is_shared(_query_token(p))),
        "target_shared": gens["target_surface"].str.strip().map(_is_shared),
        "gen_correct": gens["gen_correct"],
    })
    frames = []
    for pool_query in (False, True):
        for pool_target in (False, True):
            sub = df.assign(
                query_shared=df["query_shared"].astype(object) if not pool_query else "all",
                target_shared=df["target_shared"].astype(object) if not pool_target else "all",
            )
            frames.append(sub.groupby(["step", "split", "eval_lang", "query_shared", "target_shared"], as_index=False)
                          .agg(n=("gen_correct", "size"), n_correct=("gen_correct", "sum")))
    out = pd.concat(frames, ignore_index=True)
    out["eval_type"] = [eval_type(s, l) for s, l in zip(out["split"], out["eval_lang"])]
    out["gen_acc"] = out["n_correct"] / out["n"]
    return out


def anchor_query_rows(gens: pd.DataFrame) -> pd.DataFrame:
    """One row per cross-lingual test prompt of one run, with its query, anchor and
    target concepts (prefix-stripped) and whether each is shared."""
    concept = lambda token: token.lstrip("!?")
    gens = gens.assign(query=gens["prompt"].map(_query_token), target=gens["target_surface"].str.strip())
    target_type = gens.pivot(index="fact_idx", columns="lang_id", values="target_type")
    parallel = gens[gens["split"] == "parallel"]
    # eval lang -> target concept -> anchor token (query of the parallel fact with that target)
    anchors = {lang: dict(zip(g["target"].map(concept), g["query"])) for lang, g in parallel.groupby("lang_id")}
    test = gens[[eval_type(s, l) == "cross_lingual" for s, l in zip(gens["split"], gens["lang_id"])]]
    anchor = [anchors[l][concept(t)] for l, t in zip(test["lang_id"], test["target"])]
    return pd.DataFrame({
        "split": test["split"], "eval_lang": test["lang_id"], "target_type": test["target_type"],
        "pos_differs": (target_type.loc[test["fact_idx"], 0] != target_type.loc[test["fact_idx"], 1]).to_numpy(),
        "query": test["query"].map(concept), "anchor": [concept(a) for a in anchor], "target": test["target"].map(concept),
        "query_shared": test["query"].map(_is_shared), "anchor_shared": [_is_shared(a) for a in anchor],
        "target_shared": test["target"].map(_is_shared),
        "gen_correct": test["gen_correct"],
    })


def collect(logs_root: pathlib.Path, grammar_name: str | None = None,
            model_size: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(accuracy rows, per-prompt anchor / query rows) of every run under logs_root."""
    pattern = f"{grammar_name or '*'}/{model_size or '*'}/lang_0=*/*/seed=*"
    paths = [(path, swap) for swap, name in GENERATIONS_FILES.items()
             for path in sorted(logs_root.glob(f"{pattern}/{name}"))]
    if not paths:
        raise FileNotFoundError(f"No {' / '.join(GENERATIONS_FILES.values())} under {logs_root}")
    frames, anchor_frames = [], []
    for path, swap in paths:
        seed_dir, run_dir = path.parent, path.parent.parent
        info = get_langs_and_prop_shared_from_dirname(run_dir.name)
        meta = {
            "grammar_name": run_dir.parents[2].name,
            "lang_0": info["lang_0"], "lang_1": info["lang_1"], "prop_shared": info["prop_shared"],
            "share_singleton_pos": info["share_singleton_pos"], "swap_fact_splits": swap,
            "model_size": run_dir.parents[1].name,
            "seed": int(seed_dir.name.removeprefix("seed=")),
        }
        gens = load_generations(path)
        frames.append(run_rows(gens).assign(**meta))
        anchor_frames.append(anchor_query_rows(gens).assign(**meta))
    df = pd.concat(frames, ignore_index=True)[COLUMNS]
    anchor_df = pd.concat(anchor_frames, ignore_index=True)
    anchor_df = anchor_df[[*RUN_KEYS, "seed", *[c for c in anchor_df.columns if c not in meta]]]
    return _sort(df, [*RUN_KEYS, "seed", *CELL_KEYS]), anchor_df


def _sort(df: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    """Sort by `keys`, splits in SPLIT_ORDER and shared statuses as True, False, all."""
    rank = {"split": {s: i for i, s in enumerate(SPLIT_ORDER)},
            "query_shared": {True: 0, False: 1, "all": 2}, "target_shared": {True: 0, False: 1, "all": 2}}
    return df.sort_values(keys, key=lambda c: c.map(rank[c.name]) if c.name in rank else c,
                          kind="stable").reset_index(drop=True)


def main(
    grammar_name: str = None,
    model_size: str = None,
    logs_root: str = FACT_EVAL_LOGS_DIR,
    output_dir: str = OUTPUT_DIR,
):
    """
    Args:
        grammar_name, model_size: only collect these runs (default: every one under logs_root).
        logs_root: finetune.py's eval log root (default results/fact_recall/eval_logs).
        output_dir: CSVs go to <output_dir>/<grammar>/lang_0=<l0>/ (default results/fact_recall).
    """
    df, anchor_df = collect(pathlib.Path(logs_root), grammar_name, model_size)
    output_dir = pathlib.Path(output_dir)
    for (grammar, l0), sub in df.groupby(["grammar_name", "lang_0"], sort=True):
        out_dir = output_dir / grammar / f"lang_0={l0}"
        out_dir.mkdir(parents=True, exist_ok=True)
        sub.to_csv(out_dir / "fact_recall_results.csv", index=False)
        log.info(f"Saved {len(sub)} rows ({sub.groupby([*RUN_KEYS, 'seed']).ngroups} runs) to {out_dir}")

        freq_path = output_dir / grammar / CONCEPT_FREQ_FILE
        if not freq_path.exists():
            log.info(f"No {freq_path}: skipping fact_recall_anchor_query_freq.csv")
            continue
        freq = pd.read_csv(freq_path).set_index("concept")["count_0"]
        anchor_sub = anchor_df[(anchor_df["grammar_name"] == grammar) & (anchor_df["lang_0"] == l0)].copy()
        anchor_sub["query_freq"] = anchor_sub["query"].map(freq)
        anchor_sub["anchor_freq"] = anchor_sub["anchor"].map(freq)
        assert anchor_sub[["query_freq", "anchor_freq"]].notna().all().all(), f"concepts missing from {freq_path}"
        anchor_sub.to_csv(out_dir / "fact_recall_anchor_query_freq.csv", index=False)
        log.info(f"Saved {len(anchor_sub)} cross-lingual test prompts to {out_dir / 'fact_recall_anchor_query_freq.csv'}")


if __name__ == "__main__":
    fire.Fire(main)
