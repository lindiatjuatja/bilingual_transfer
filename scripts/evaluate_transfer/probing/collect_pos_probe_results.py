"""
Collect per-run probe results written by `scripts/evaluate_transfer/probing/probe.py probe` into
long-format CSVs, one per grammar and L0 of the probed runs (default
`results/probing/<grammar>/lang_0=<l0>/pos_probe_results.csv`), the input to
`visualization_code/plot_pos_probe.py`.

Output: one row per (grammar, lang pair, prop_shared, share_singleton_pos,
pretraining seed, setting, model_size, checkpoint, layer, num_train_samples,
probe_train_lang, test_lang, control_type, input_type) with:
    probe_acc       aggregate accuracy
    chance_acc      majority-class accuracy of the test set
    macro_f1        macro F1 over the classes present in the test set's gold labels
    acc_<class>     per-class accuracy (= recall: fraction of that class's test
                    tokens predicted correctly)
    f1_<class>      per-class F1
Classes that are interchangeable in the grammar are merged before scoring
(MERGED_CLASSES: PROPN + PRON -> PROPN_PRON, DET_def + DET_indef -> DET)

For grammars with lexical subclasses (noun features, verb selectional restrictions
or verb transitivity in their trees.jsonl header), a second CSV
(`pos_probe_subclass_results.csv`) splits the gold N and V test tokens of the
non-control probes by those subclasses:
    sel_class          nouns N[+feat] / N[-feat] (has a lexical feature or not);
                       verbs V[subj+obj] / V[subj] / V[obj] / V[-] (selectional
                       restriction(s) on subject / object); only for grammars with
                       noun features / verb restrictions
    valency            verbs: intransitive / transitive / optional (optionally transitive)
    valency+sel_class  verbs: both, e.g. "transitive|V[obj]"
"""

import functools
import json
import os
import pathlib
import re

import fire
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from src.tasks.probing.dataset import get_probe_sequences, load_lang_map, load_split_meta
from src.tasks.probing.labels import POS_CATEGORIES
from src.utils import PROJECT_ROOT, GRAMMAR_DIR, PROBING_DIR, get_logger
from src.vocabulary import token_pos_category

log = get_logger(__name__)


OUTPUT_DIR = PROJECT_ROOT / "results/probing"

RESULTS_RE = re.compile(
    r"^pos_n=(?P<n>[^_]+)(?:_control=(?P<control>.+?))?"
    r"_input=(?P<input>[a-z_]+?)(?P<nofirst>_nofirst)?_probe_results\.json$"
)
LANG_DIR_RE = re.compile(
    r"^lang_0=(?P<lang_0>[^+]+)\+lang_1=(?P<lang_1>[^+]+)\+prop_shared=(?P<prop_shared>[^+]+)"
    r"(?:\+share_singleton_pos=(?P<ssp>True|False))?$"
)

# classes that function identically in the grammar, scored as one class
MERGED_CLASSES = {
    "PROPN": "PROPN_PRON", "PRON": "PROPN_PRON",
    "DET_def": "DET", "DET_indef": "DET",
}
METRIC_CLASSES = list(dict.fromkeys(MERGED_CLASSES.get(c, c) for c in POS_CATEGORIES))
# POS label id -> METRIC_CLASSES index
_MERGE_IDS = np.array([METRIC_CLASSES.index(MERGED_CLASSES.get(c, c)) for c in POS_CATEGORIES])

COLUMNS = [
    "grammar_name", "lang_0", "lang_1", "prop_shared", "share_singleton_pos", "seed",
    "setting", "model_size", "checkpoint_step", "layer", "num_train_samples",
    "probe_train_lang", "test_lang", "control_type", "input_type", "probe_acc", "chance_acc", "macro_f1",
    *[f"acc_{c}" for c in METRIC_CLASSES],
    *[f"f1_{c}" for c in METRIC_CLASSES],
]
KEY_COLUMNS = COLUMNS[:COLUMNS.index("probe_acc")]
SUBCLASS_COLUMNS = [*KEY_COLUMNS, "pos", "subclass_type", "subclass", "n_tokens", "acc"]
SUBCLASS_TYPES = ["sel_class", "valency", "valency+sel_class"]
DATA_SEED = 42  # probe.py / create_probing_dataset.py --data_seed (default)
CONCEPT_RE = re.compile(r"^([A-Za-z_]+?)(\d+)[ab]?$")


@functools.cache
def _lexical_classes(data_dir: str) -> dict:
    """Lexical classes of the grammar a dataset was built from (its trees.jsonl
    header, src/grammar.py): noun concepts with a lexical feature, verb
    concepts with an object / subject restriction, and verb transitivity
    (verbs missing from verb_transitivity are transitive); concepts 0-based."""
    grammar_name = pathlib.Path(data_dir).parent.name
    trees_path = pathlib.Path(GRAMMAR_DIR) / grammar_name / "trees.jsonl"
    if not trees_path.exists():
        log.warning(f"{trees_path} not found; no subclass results for grammar {grammar_name}")
        grammar = {}
    else:
        with open(trees_path) as f:
            grammar = json.loads(f.readline())["grammar"]
    return {
        "noun_features": {int(n) for nouns in (grammar.get("noun_features") or {}).values() for n in nouns},
        "verb_obj": {int(v) for v in grammar.get("verb_obj_feature") or {}},
        "verb_subj": {int(v) for v in grammar.get("verb_subj_feature") or {}},
        "verb_transitivity": {int(v): t for v, t in (grammar.get("verb_transitivity") or {}).items()},
    }


def _has_subclasses(data_dir: str) -> bool:
    """Whether the dataset's grammar defines any lexical subclasses."""
    return any(_lexical_classes(data_dir).values())


def _token_subclasses(concept_token: str, lexical: dict) -> dict[str, str]:
    """subclass_type -> subclass of one concept token ("N23", "V4"); {} for other POS."""
    pos, idx = CONCEPT_RE.match(concept_token).groups()
    concept = int(idx) - 1
    if pos == "N":
        if not lexical["noun_features"]:
            return {}
        return {"sel_class": "N[+feat]" if concept in lexical["noun_features"] else "N[-feat]"}
    if pos != "V":
        return {}
    classes = {"valency": lexical["verb_transitivity"].get(concept, "transitive")}
    if lexical["verb_obj"] or lexical["verb_subj"]:
        roles = [r for r in ("subj", "obj") if concept in lexical[f"verb_{r}"]]
        classes["sel_class"] = f"V[{'+'.join(roles)}]" if roles else "V[-]"
        classes["valency+sel_class"] = f"{classes['valency']}|{classes['sel_class']}"
    return classes


# result paths are processed in sorted order, so a run's test sets are reused back to back
@functools.lru_cache(maxsize=8)
def _test_line_subclasses(data_dir: str, lang: int, total_num_seq: int, train_test_split: float,
                          num_test_seq: int | None) -> pd.DataFrame:
    """One row per token of a probing test split (line by line, token by token, as
    in the label arrays): its POS and a column per SUBCLASS_TYPES ("" if none)."""
    _, test_data = get_probe_sequences(
        os.path.join(data_dir, f"eval_{lang}.jsonl"), seed=DATA_SEED, total_num_seq=total_num_seq,
        train_test_split=train_test_split, num_test_seq=num_test_seq,
    )
    surface_to_concept = {s: c for c, s in load_lang_map(data_dir, lang).items()}
    lexical = _lexical_classes(data_dir)
    cache = {}
    rows = []
    for token in (t for line in test_data for t in line.split()):
        if token not in cache:
            pos = token_pos_category(token)
            concept = surface_to_concept.get(token)
            cache[token] = {"pos": pos, **(_token_subclasses(concept, lexical) if concept else {})}
        rows.append(cache[token])
    return pd.DataFrame(rows).reindex(columns=["pos", *SUBCLASS_TYPES]).fillna("")


@functools.lru_cache(maxsize=16)
def _test_set_subclasses(run_dir: pathlib.Path, data_dir: str, lang: int, cross_lang: bool,
                         nofirst: bool) -> pd.DataFrame:
    """_test_line_subclasses filtered like probe.py's (non-control) test set of
    `lang` (load_probing_dataset_split), i.e. aligned with its prediction rows."""
    labels_dir = run_dir / "labels" / f"eval_{lang}"
    meta = load_split_meta(str(labels_dir))
    tokens = _test_line_subclasses(data_dir, lang, meta["total_num_seq"], meta["train_test_split"], meta["num_test_seq"])
    labels = np.load(labels_dir / "test" / "pos.npy")
    if not np.array_equal(labels, tokens["pos"].map(POS_CATEGORIES.index).to_numpy()):
        raise ValueError(f"Test tokens rebuilt from {data_dir} don't match the labels in {labels_dir}")
    concept_split = np.load(labels_dir / "test" / "pos_concept_split.npy")
    keep = np.isin(concept_split, [1, 2] if cross_lang else [1])
    if nofirst:
        keep &= ~np.load(labels_dir / "test" / "pos_first_sentence.npy")
    return tokens[keep].reset_index(drop=True)


def _subclass_metrics(gold: np.ndarray, pred: np.ndarray, tokens: pd.DataFrame) -> list[dict]:
    """Per (subclass_type, subclass) token count and accuracy of gold N / V tokens."""
    if len(tokens) != len(gold):
        raise ValueError(f"{len(tokens)} rebuilt test tokens vs {len(gold)} predictions")
    df = tokens.assign(correct=gold == pred)
    rows = []
    for subclass_type in SUBCLASS_TYPES:
        sub = df[df[subclass_type] != ""]
        for (pos, subclass), g in sub.groupby(["pos", subclass_type], sort=True):
            rows.append({"pos": pos, "subclass_type": subclass_type, "subclass": subclass,
                         "n_tokens": len(g), "acc": g["correct"].mean()})
    return rows


def _pred_path(
    json_path: pathlib.Path, n: str, control_type: str,
    train_lang: int, test_lang: int, layer: int, input_type: str, nofirst: bool = False,
) -> pathlib.Path | None:
    """Per-token prediction CSV probe.py wrote for one (train lang, test lang, layer)."""
    input_suffix = f"_input={input_type}" + ("_nofirst" if nofirst else "")
    preds_dir = json_path.parent / "preds" / f"pos_n={n}{input_suffix}"
    if control_type == "none":
        subdir = "within_lang" if train_lang == test_lang else "cross_lang"
        candidates = [preds_dir / subdir / f"train_lang={train_lang}" / f"layer={layer}_eval_lang={test_lang}_pred.csv"]
    else:
        run_dir = preds_dir / f"control={control_type}" / f"train_lang={train_lang}"
        # older runs named control files by test set index (always 0), not eval lang
        candidates = [run_dir / f"layer={layer}_eval_lang={i}_pred.csv" for i in (test_lang, 0)]
    return next((c for c in candidates if c.exists()), None)


def _load_preds(pred_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """(gold, pred) METRIC_CLASSES indices from a probe.py prediction CSV."""
    df = pd.read_csv(pred_path)
    return _MERGE_IDS[df["gold"].to_numpy()], _MERGE_IDS[df["pred"].to_numpy()]


def _pred_metrics(gold: np.ndarray, pred: np.ndarray) -> dict:
    """Accuracy, chance, macro F1 and per-class accuracy / F1 over the (merged)
    classes present in gold."""
    classes, counts = np.unique(gold, return_counts=True)
    _, recall, f1, _ = precision_recall_fscore_support(
        gold, pred, labels=classes, zero_division=0,
    )
    metrics = {
        "probe_acc": (gold == pred).mean(),
        "chance_acc": counts.max() / counts.sum(),
        "macro_f1": f1.mean(),
    }
    for c, c_acc, c_f1 in zip(classes, recall, f1):
        metrics[f"acc_{METRIC_CLASSES[c]}"] = c_acc
        metrics[f"f1_{METRIC_CLASSES[c]}"] = c_f1
    return metrics


def _parse_json(path: pathlib.Path, probe_root: pathlib.Path) -> tuple[list[dict], list[dict]]:
    """(metric rows, subclass rows) of one probe.py results JSON."""
    m = RESULTS_RE.match(path.name)
    # <grammar>/<lang dir>/<size>/<setting>_<seed>/checkpoint-<step>/logistic_regression/seed=<s>/<file>
    grammar, lang_dir, model_size, run_dir, ckpt_dir, _, _ = path.relative_to(probe_root).parts[:-1]
    lm = LANG_DIR_RE.match(lang_dir)
    if lm is None:
        log.warning(f"Skipping unrecognised lang dir: {path}")
        return [], []
    setting, seed = run_dir.rsplit("_", 1)
    control_type = m["control"] or "none"
    input_type = m["input"]
    n = None if m["n"] == "None" else int(m["n"])

    with open(path) as f:
        probe_dict = json.load(f)
    results = probe_dict[probe_dict["metric"]]

    meta = {
        "grammar_name": grammar,
        "lang_0": lm["lang_0"],
        "lang_1": lm["lang_1"],
        "prop_shared": float(lm["prop_shared"]),
        "share_singleton_pos": lm["ssp"] == "True",
        "seed": int(seed),
        "setting": setting,
        "model_size": model_size,
        "checkpoint_step": int(ckpt_dir.removeprefix("checkpoint-")),
        "num_train_samples": n,
        "control_type": control_type,
        "input_type": input_type,
    }
    rows, subclass_rows = [], []
    for train_lang in (0, 1):
        for layer, res in results[f"probe_lang_{train_lang}"].items():
            for idx, acc in res["probe_acc"].items():
                # random-label control runs pass a single within-language test
                # set (index 0); all other runs index test sets by eval lang
                test_lang = train_lang if control_type == "random" else int(idx)
                pred_path = _pred_path(
                    path, m["n"], control_type, train_lang, test_lang, int(layer),
                    input_type, bool(m["nofirst"]),
                )
                if pred_path is None:
                    log.warning(
                        f"No predictions for train_lang={train_lang} test_lang={test_lang} "
                        f"layer={layer} of {path}; using unmerged JSON accuracy, per-class metrics left NaN"
                    )
                pred_metrics = {}
                if pred_path is not None:
                    gold, pred = _load_preds(pred_path)
                    pred_metrics = _pred_metrics(gold, pred)
                    if control_type == "none" and _has_subclasses(probe_dict["data_dir"]):
                        tokens = _test_set_subclasses(
                            path.parents[3], probe_dict["data_dir"], test_lang, test_lang != train_lang,
                            bool(m["nofirst"]),
                        )
                        key = {**meta, "layer": int(layer), "probe_train_lang": train_lang, "test_lang": test_lang}
                        subclass_rows.extend({**key, **r} for r in _subclass_metrics(gold, pred, tokens))
                rows.append({
                    **meta,
                    "layer": int(layer),
                    "probe_train_lang": train_lang,
                    "test_lang": test_lang,
                    "probe_acc": acc,
                    "chance_acc": res["chance_acc"][idx],
                    **pred_metrics,
                })
    return rows, subclass_rows


def main(
    grammar_name: str = "base",
    probe_root: str = PROBING_DIR,
    probe_seed: int = 42,
    num_train_samples: int | str | None = 5000,
    lang_0: str = "svo",
    exclude_first_sentence: bool = True,
    output_dir: str = OUTPUT_DIR,
):
    """
    Args:
        grammar_name: collect only runs of this grammar (the <grammar>/ subdir of
            probe_root); None collects every grammar.
        probe_root: probe.py's --output_dir (contains <grammar>/ subdirs; default: $PROBING_DIR).
        probe_seed: probe.py's --seed (the seed=<s> subdir).
        num_train_samples: keep only runs with this n; None/"None" keeps full-data
            runs (n=None); "all" keeps every n.
        lang_0: collect only runs with this L0 (default: L0 = SVO).
        exclude_first_sentence: collect the probe.py --exclude_first_sentence runs (test sets
            without each packed line's first sentence; default, as in the paper); outputs get a
            _nofirst suffix.
        output_dir: rows are split by grammar and L0 and written to
            <output_dir>/<grammar>/lang_0=<l0>/pos_probe_results.csv
            (default: OUTPUT_DIR, results/probing).
        For grammars with lexical subclasses, the N / V subclass accuracies are also
        written next to each output as pos_probe_subclass_results.csv (needs the
        probes' datasets (data_dir) and DATA_DIR/grammars/<grammar>/trees.jsonl).
    """
    if probe_root is None:
        raise ValueError("Set the PROBING_DIR env var or pass --probe_root.")
    probe_root = pathlib.Path(probe_root)
    output_dir = pathlib.Path(output_dir)
    keep_all_n = num_train_samples == "all"
    nofirst = "_nofirst" if exclude_first_sentence else ""
    if num_train_samples == "None":
        num_train_samples = None

    paths = sorted(probe_root.glob(
        f"{grammar_name or '*'}/*/*/*/checkpoint-*/logistic_regression/seed={probe_seed}/pos_n=*_probe_results.json"
    ))
    rows, subclass_rows = [], []
    for path in paths:
        m = RESULTS_RE.match(path.name)
        if m is None or bool(m["nofirst"]) != exclude_first_sentence:
            continue
        n = None if m["n"] == "None" else int(m["n"])
        if not keep_all_n and n != num_train_samples:
            continue
        if lang_0 is not None and LANG_DIR_RE.match(path.relative_to(probe_root).parts[1])["lang_0"] != lang_0:
            continue
        path_rows, path_subclass_rows = _parse_json(path, probe_root)
        rows.extend(path_rows)
        subclass_rows.extend(path_subclass_rows)
    if not rows:
        raise FileNotFoundError(
            f"No matching POS probe results under {probe_root}"
            + (f" for grammar {grammar_name}" if grammar_name else "")
            + (f" with lang_0={lang_0}" if lang_0 else "")
        )

    df = pd.DataFrame(rows).reindex(columns=COLUMNS)
    df = df.sort_values(KEY_COLUMNS, kind="stable").reset_index(drop=True)
    subclass_df = pd.DataFrame(subclass_rows).reindex(columns=SUBCLASS_COLUMNS)
    subclass_df["subclass_type"] = pd.Categorical(subclass_df["subclass_type"], SUBCLASS_TYPES)
    subclass_df = subclass_df.sort_values([*KEY_COLUMNS, "subclass_type", "pos", "subclass"], kind="stable")
    subclass_df["subclass_type"] = subclass_df["subclass_type"].astype(str)
    outputs = [
        (output_dir / grammar / f"lang_0={l0}" / f"pos_probe_results{nofirst}.csv",
         output_dir / grammar / f"lang_0={l0}" / f"pos_probe_subclass_results{nofirst}.csv",
         sub, subclass_df[(subclass_df["grammar_name"] == grammar) & (subclass_df["lang_0"] == l0)])
        for (grammar, l0), sub in df.groupby(["grammar_name", "lang_0"], sort=True)
    ]
    for out, subclass_out, sub, subclass_sub in outputs:
        out.parent.mkdir(parents=True, exist_ok=True)
        sub[COLUMNS].to_csv(out, index=False)
        n_runs = sub.groupby(['lang_0', 'lang_1', 'prop_shared', 'share_singleton_pos', 'seed']).ngroups
        log.info(f"Collected {len(sub)} rows from {n_runs} runs -> {out}")
        if len(subclass_sub):
            subclass_sub.to_csv(subclass_out, index=False)
            log.info(f"Wrote {len(subclass_sub)} N / V subclass rows -> {subclass_out}")


if __name__ == "__main__":
    fire.Fire(main)
