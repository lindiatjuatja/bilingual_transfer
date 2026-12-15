# Per-model summary of packed eval losses (scripts/evaluate_transfer/language_modeling/packed_eval_losses.py)
# over token subsets: all tokens, each POS, verbs per selectional-restriction class, nouns with / without
# a lexical feature -- each split by shared / unshared vocab, bilingual vs same-seed mono-1.
# One CSV per L0 / L1 / prop_shared combo, one directory per token filter.
import fire
import json
import logging
import numpy as np
import os
import pandas as pd
import pathlib
import re

from tqdm import tqdm

from packed_eval_losses import RESULTS_DIR as PACKED_LOSSES_DIR
from src.utils import DATASET_DIR, GRAMMAR_DIR, PROJECT_ROOT, get_logger
from src.vocabulary import PUNCT, token_pos_category

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)
log = get_logger(__name__)

LM_RESULTS_DIR = PROJECT_ROOT / "results/language_modeling"
MONO_SETTING = "mono-1"
TOKEN_FILTERS = ("all", "no_first_no_first_singleton")
COMBO_KEYS = ["lang_0", "lang_1", "prop_shared", "share_singleton_pos"]
CELL_KEYS = ["seed", "step", "target"]
# vocab token -> (exclusive "!" / shared "?" prefix, POS prefix, 1-based concept index,
# compound-part suffix a/b), e.g. "?Di1a" -> ("?", "Di", "1", "a")
TOKEN_RE = re.compile(r"^([!?]?)([A-Za-z]+)(\d+)([ab]?)$")


def load_lexical_features(grammar_name: str) -> dict[str, set[int]]:
    """0-based concept indices with a lexical feature, from the grammar's trees.jsonl
    header (DATA_DIR/grammars/<grammar>/trees.jsonl): nouns with any noun feature
    ("noun_features") and verbs with a subject / object restriction
    ("verb_subj_feature" / "verb_obj_feature"); empty sets for grammars without them."""
    with open(os.path.join(GRAMMAR_DIR, grammar_name, "trees.jsonl")) as f:
        grammar = json.loads(f.readline())["grammar"]
    return {
        "noun_features": {int(n) for nouns in (grammar.get("noun_features") or {}).values() for n in nouns},
        "verb_subj_feature": {int(v) for v in grammar.get("verb_subj_feature") or {}},
        "verb_obj_feature": {int(v) for v in grammar.get("verb_obj_feature") or {}},
    }


def _parse_run_dir(run_dir: pathlib.Path) -> dict:
    """Parse a `lang_0=..+lang_1=..+prop_shared=..[+share_singleton_pos=True]/seed=..`
    run dir, as written by packed_eval_losses.py, into its fields.
    """
    kv = dict(part.split("=", 1) for part in run_dir.parent.name.split("+"))
    kv["seed"] = run_dir.name.removeprefix("seed=")
    return {
        "l0": kv["lang_0"],
        "l1": kv["lang_1"],
        "prop_shared": float(kv["prop_shared"]),
        "share_singleton_pos": kv.get("share_singleton_pos") == "True",
        "seed": int(kv["seed"]),
    }


def token_categories(vocab: dict[str, int], lexical: dict) -> dict:
    """Per-token-id POS, selectional class, vocab status and singleton-POS flag.
    Singleton POS = POS categories with a single concept (never shared by default;
    scripts/pretrain/build_dataset.py `_build_vocab_mapping`)."""
    n = max(vocab.values()) + 1
    pos = np.full(n, "", dtype=object)
    sel = np.full(n, "-", dtype=object)
    status = np.full(n, "", dtype=object)
    stripped = np.full(n, "", dtype=object)
    concepts: dict[str, set] = {}
    for tok, idx in vocab.items():
        pos[idx] = token_pos_category(tok)
        stripped[idx] = tok.lstrip("!?")
        if tok == PUNCT:
            status[idx] = "punct"
            continue
        status[idx] = "shared" if tok.startswith("?") else "unshared"
        _, _, concept, _ = TOKEN_RE.match(tok).groups()
        concept = int(concept) - 1
        concepts.setdefault(pos[idx], set()).add(concept)
        if pos[idx] == "N":
            sel[idx] = "N[+feat]" if concept in lexical["noun_features"] else "N[-feat]"
        elif pos[idx] == "V":
            roles = [r for r in ("subj", "obj") if concept in lexical[f"verb_{r}_feature"]]
            sel[idx] = f"V[{'+'.join(roles)}]" if roles else "V[-]"
    singleton_pos = {p for p, c in concepts.items() if len(c) == 1}
    return {
        "pos": pos,
        "sel_class": sel,
        "vocab_status": status,
        "singleton": np.isin(pos, list(singleton_pos)),
        "stripped": stripped,
    }


def keep_mask(bi: dict, mono: dict, cats: dict, token_filter: str) -> np.ndarray:
    """Scored positions (both models) kept by `token_filter`:
      all: every scored token (position 0 of each row has no prediction);
      no_first_no_first_singleton: drop the row's first sample (through its <punct>)
        and the row's first singleton-POS token, unless it lies inside the first
        sample (then nothing extra is dropped)."""
    tok = bi["token_ids"]
    keep = (tok >= 0) & np.isfinite(bi["nll"]) & np.isfinite(mono["nll"])
    if token_filter == "all":
        return keep
    pos_in_sample = bi["pos_in_sample"]
    first_sent = (np.cumsum(pos_in_sample == 0, axis=1) - (pos_in_sample[:, :1] == 0)) == 0
    keep &= ~first_sent
    is_singleton = cats["singleton"][np.where(tok >= 0, tok, 0)] & (tok >= 0)
    rows = np.flatnonzero(is_singleton.any(axis=1))
    cols = is_singleton[rows].argmax(axis=1)
    later = ~first_sent[rows, cols]
    keep[rows[later], cols[later]] = False
    return keep


def token_cells(bi: dict, mono: dict, cats: dict, mono_stripped: np.ndarray, token_filter: str) -> pd.DataFrame:
    """Token count and summed bilingual / mono-1 NLL per (pos, sel_class, vocab_status)
    cell, categories from the bilingual model's vocab."""
    for key in ("row", "sample_idx", "pos_in_sample"):
        assert np.array_equal(bi[key], mono[key]), f"bilingual / mono-1 packed rows differ in {key}"
    keep = keep_mask(bi, mono, cats, token_filter)
    tok, mono_tok = bi["token_ids"][keep], mono["token_ids"][keep]
    assert np.array_equal(cats["stripped"][tok], mono_stripped[mono_tok]), "bilingual / mono-1 tokens differ"
    df = pd.DataFrame({
        "pos": cats["pos"][tok],
        "sel_class": cats["sel_class"][tok],
        "vocab_status": cats["vocab_status"][tok],
        "bi_nll_sum": bi["nll"][keep].astype(np.float64),
        "mono_nll_sum": mono["nll"][keep].astype(np.float64),
    })
    cells = df.groupby(["pos", "sel_class", "vocab_status"], as_index=False).agg(
        n=("bi_nll_sum", "size"), bi_nll_sum=("bi_nll_sum", "sum"), mono_nll_sum=("mono_nll_sum", "sum"),
    )
    return cells


def _load_vocab(exp_name: str, grammar_name: str) -> dict[str, int]:
    with open(os.path.join(DATASET_DIR, grammar_name, exp_name, "vocab.json")) as f:
        return json.load(f)["vocab"]


def _checkpoint_dir(run_dir: pathlib.Path, checkpoint: int) -> pathlib.Path | None:
    steps = sorted(int(p.name.split("-")[1]) for p in run_dir.glob("checkpoint-*"))
    if not steps:
        return None
    step = steps[-1] if checkpoint == -1 else checkpoint
    return run_dir / f"checkpoint-{step}" if step in steps else None


def _as_list(x) -> list | None:
    if x is None:
        return None
    if isinstance(x, str):
        return [s for s in x.split(",") if s]
    return list(x) if isinstance(x, (list, tuple)) else [x]


def collect_cells(
    grammar_name: str,
    model_size: str,
    lang_0: str,
    checkpoint: int,
    token_filter: str,
    share_singleton_pos: bool,
    lang_1: list | None = None,
    prop_shared: list | None = None,
) -> pd.DataFrame:
    """Token cells for every bilingual run under results/language_modeling/packed_eval_losses, each
    target (L0 = eval_0, L1 = eval_1) paired with the same-seed mono-1 run trained on
    that language (mono-1 runs are prop_shared=0.0)."""
    base = PACKED_LOSSES_DIR / grammar_name
    bi_root = base / "bilingual" / model_size / f"lang_0={lang_0}"
    mono_root = base / MONO_SETTING / model_size / f"lang_0={lang_0}"
    lexical = load_lexical_features(grammar_name)

    runs = []
    for run_dir in sorted(bi_root.glob("*/seed=*")):
        if not run_dir.is_dir():
            continue
        run = _parse_run_dir(run_dir)
        if run["share_singleton_pos"] != share_singleton_pos:
            continue
        if lang_1 is not None and run["l1"] not in lang_1:
            continue
        if prop_shared is not None and run["prop_shared"] not in prop_shared:
            continue
        runs.append((run_dir, run))

    vocab_cache, frames = {}, []
    for run_dir, run in tqdm(runs, desc="bilingual runs"):
        ckpt_dir = _checkpoint_dir(run_dir, checkpoint)
        if ckpt_dir is None:
            log.warning(f"Skipping {run_dir}: checkpoint {checkpoint} not found")
            continue
        exp_name = run_dir.parent.name
        if exp_name not in vocab_cache:
            vocab_cache[exp_name] = token_categories(_load_vocab(exp_name, grammar_name), lexical)
        cats = vocab_cache[exp_name]
        for lang_idx, target, mono_lang in ((0, "L0", run["l0"]), (1, "L1", run["l1"])):
            mono_exp = f"lang_0={run['l0']}+lang_1={mono_lang}+prop_shared=0.0"
            mono_path = mono_root / mono_exp / f"seed={run['seed']}" / ckpt_dir.name / "eval_1_token_nll.npz"
            bi_path = ckpt_dir / f"eval_{lang_idx}_token_nll.npz"
            if not (bi_path.exists() and mono_path.exists()):
                log.warning(f"Skipping {target} of {run_dir.parent.name}/{run_dir.name}/{ckpt_dir.name}: missing {bi_path if not bi_path.exists() else mono_path}")
                continue
            if mono_exp not in vocab_cache:
                vocab_cache[mono_exp] = token_categories(_load_vocab(mono_exp, grammar_name), lexical)
            cells = token_cells(
                dict(np.load(bi_path)), dict(np.load(mono_path)), cats, vocab_cache[mono_exp]["stripped"], token_filter,
            )
            meta = {
                "lang_0": run["l0"], "lang_1": run["l1"], "prop_shared": run["prop_shared"],
                "share_singleton_pos": run["share_singleton_pos"], "seed": run["seed"],
                "step": int(ckpt_dir.name.split("-")[1]), "target": target,
            }
            frames.append(cells.assign(**meta)[list(meta) + list(cells.columns)])
    if not frames:
        raise FileNotFoundError(f"No bilingual / mono-1 packed eval losses paired under {base}")
    return pd.concat(frames, ignore_index=True)


def subset_rows(cells: pd.DataFrame) -> pd.DataFrame:
    """cells (per seed / target x pos x sel_class x vocab_status, from collect_cells) ->
    one row per seed / target x subset x vocab_status (shared / unshared / punct, plus all)."""
    subsets = [("all", cells)]
    subsets += [(f"pos={p}", g) for p, g in cells.groupby("pos")]
    subsets += [(f"sel_class={s}", g) for s, g in cells[cells["sel_class"] != "-"].groupby("sel_class")]
    frames = []
    for name, sub in subsets:
        for status_df in (sub, sub.assign(vocab_status="all")):
            agg = status_df.groupby(COMBO_KEYS + CELL_KEYS + ["vocab_status"], as_index=False)[
                ["n", "bi_nll_sum", "mono_nll_sum"]].sum()
            frames.append(agg.assign(subset=name))
    df = pd.concat(frames, ignore_index=True)
    df["bi_nll"] = df["bi_nll_sum"] / df["n"]
    df["mono_nll"] = df["mono_nll_sum"] / df["n"]
    df["delta"] = df["mono_nll"] - df["bi_nll"]
    order = {s: i for i, s in enumerate(["all", "shared", "unshared", "punct"])}
    df = df.sort_values(CELL_KEYS + ["subset", "vocab_status"], key=lambda c: c.map(order) if c.name == "vocab_status" else c)
    return df[COMBO_KEYS + CELL_KEYS + ["subset", "vocab_status", "n", "bi_nll", "mono_nll", "delta"]]


def main(
    grammar_name: str = "base",
    model_size: str = "xsmall",
    lang_0: str = "svo",
    token_filters: str | list = TOKEN_FILTERS,
    checkpoint: int = -1,
    lang_1: str | list = None,
    prop_shared: float | list = None,
    share_singleton_pos: bool = False,
    output_dir: str = None,
):
    """
    For every bilingual run under results/language_modeling/packed_eval_losses/<grammar>/ (paired as in
    as above: eval_0 vs mono-1 trained on L0, eval_1 vs mono-1 on L1,
    same seed + checkpoint), token count and mean per-token NLL of the bilingual and mono-1
    models over each subset:
      all; pos=<POS> (N, V, ADJ, ..., punct); sel_class=V[subj+obj] / V[subj] / V[obj] / V[-]
      (verbs by restricted role) and N[+feat] / N[-feat] (nouns with / without lexical feature);
    split by vocab_status = shared / unshared / punct, plus all (= pooled).
    Columns: lang_0, lang_1, prop_shared, share_singleton_pos, seed, step, target (L0 = eval_0,
    L1 = eval_1), subset, vocab_status, n, bi_nll, mono_nll, delta (= mono_nll - bi_nll).

    token_filters: comma-separated subset of TOKEN_FILTERS (default both; see
    `keep_mask`). Writes
    results/language_modeling/<grammar>/packed_eval_losses/lang_0=<l0>/subset_losses/<filter>/
        lang_0=<l0>+lang_1=<l1>+prop_shared=<ps>[+share_singleton_pos=True]_checkpoint-<step>.csv
    """
    token_filters = _as_list(token_filters)
    assert set(token_filters) <= set(TOKEN_FILTERS), f"token_filters must be a subset of {TOKEN_FILTERS}"
    prop_shared = [float(p) for p in _as_list(prop_shared)] if prop_shared is not None else None
    out_root = pathlib.Path(output_dir) if output_dir else LM_RESULTS_DIR / grammar_name / "packed_eval_losses" / f"lang_0={lang_0}" / "subset_losses"

    for token_filter in token_filters:
        log.info(f"token_filter={token_filter}")
        cells = collect_cells(grammar_name, model_size, lang_0, checkpoint, token_filter, share_singleton_pos,
                              _as_list(lang_1), prop_shared)
        df = subset_rows(cells)
        out_dir = out_root / token_filter
        out_dir.mkdir(parents=True, exist_ok=True)
        for (l0, l1, ps, ssp), combo in df.groupby(COMBO_KEYS):
            steps = sorted(combo["step"].unique())
            step_tag = f"checkpoint-{steps[0]}" if len(steps) == 1 else "checkpoint-latest"
            name = f"lang_0={l0}+lang_1={l1}+prop_shared={ps}" + ("+share_singleton_pos=True" if ssp else "")
            combo.to_csv(out_dir / f"{name}_{step_tag}.csv", index=False)
        log.info(f"Saved {df.groupby(COMBO_KEYS).ngroups} CSVs to {out_dir}")


if __name__ == "__main__":
    fire.Fire(main)
