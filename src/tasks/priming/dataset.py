"""
Loader for cross-lingual structural priming stimuli.

Wraps the per-language, vocab-mapped sentence CSVs written by
scripts/evaluate_transfer/priming/construct_stimuli_sentences.py
(data/priming/<grammar_name>/<lang_0=..+lang_1=..+prop_shared=..>/<setting>.csv)
into the splits scripts/evaluate_transfer/priming/priming.py indexes:

    dataset["<split>_<lang>-<structure>"]  ->  list[str]

with split in {"train", "test"}, lang in {0, 1}, and structure one of the two
alternants of `setting` (see SETTING_STRUCTURES). Each list element is a single
linearized sentence. Same-index entries across a split/lang's two structures
are a minimal pair (identical content concepts, differing only in the
structure under test); CSV row order is preserved so that alignment holds.
"""

import os

import fire
import pandas as pd

from src.utils import PRIMING_DIR, get_logger

log = get_logger(__name__)


SETTINGS = ["active_passive", "adj_relclause"]

SPLITS = ("train", "test")
LANGS = (0, 1)


def _exp_name(
    lang_0: str, lang_1: str, proportion_shared: float, share_singleton_pos: bool
) -> str:
    name = f"lang_0={lang_0}+lang_1={lang_1}+prop_shared={proportion_shared}"
    if share_singleton_pos:
        name += "+share_singleton_pos=True"
    return name


def stimuli_csv_path(
    grammar_name: str,
    lang_0: str,
    lang_1: str,
    proportion_shared: float,
    share_singleton_pos: bool,
    setting: str,
    priming_dir: str = PRIMING_DIR,
) -> str:
    if setting not in SETTINGS:
        raise ValueError(f"unknown priming setting {setting!r}; expected one of {SETTINGS}")
    exp_name = _exp_name(lang_0, lang_1, proportion_shared, share_singleton_pos)
    setting_csv = f"{setting}.csv"
    return os.path.join(priming_dir, grammar_name, exp_name, setting_csv)


class PrimingDataset:
    """Structural priming stimuli for one (grammar, language pair,
    proportion_shared, setting).

    Indexable by "<split>_<lang>-<structure>" (e.g. "train_0-active",
    "test_1-relclause") -> list[str] of single-sentence stimuli.
    """

    def __init__(
        self,
        grammar_name: str,
        lang_0: str,
        lang_1: str,
        proportion_shared: float,
        share_singleton_pos: bool,
        setting: str,
        priming_dir: str = PRIMING_DIR,
    ):
        if setting not in SETTINGS:
            raise ValueError(f"unknown priming setting {setting!r}; expected one of {SETTINGS}")

        self.grammar_name = grammar_name
        self.lang_0 = lang_0
        self.lang_1 = lang_1
        self.proportion_shared = proportion_shared
        self.share_singleton_pos = share_singleton_pos
        self.setting = setting
        self.structures = setting.split("_")

        self.csv_path = stimuli_csv_path(
            grammar_name, lang_0, lang_1, proportion_shared, share_singleton_pos, setting, priming_dir
        )
        if not os.path.exists(self.csv_path):
            raise FileNotFoundError(
                f"{self.csv_path} not found — run "
                f"`scripts/evaluate_transfer/priming/construct_stimuli_sentences.py {setting} "
                f"--grammar_name={grammar_name} --language_0={lang_0} --language_1={lang_1} "
                f"--proportion_shared={proportion_shared}` first."
            )

        df = pd.read_csv(self.csv_path)
        if "split" not in df.columns:
            raise KeyError(f"{self.csv_path} has no 'split' column")

        self._splits: dict[str, list[str]] = {}
        for split in SPLITS:
            split_df = df[df["split"] == split]
            for lang in LANGS:
                for structure in self.structures:
                    col = f"{structure}_text_{lang}"
                    if col not in df.columns:
                        raise KeyError(f"{self.csv_path} has no column {col!r}")
                    self._splits[f"{split}_{lang}-{structure}"] = split_df[col].tolist()

        log.info(
            f"Loaded {self.csv_path} ({self.setting}): "
            f"{ {k: len(v) for k, v in self._splits.items()} }"
        )

    def __getitem__(self, key: str) -> list[str]:
        return self._splits[key]

    def __contains__(self, key: str) -> bool:
        return key in self._splits

    def __len__(self) -> int:
        return len(self._splits)

    def keys(self):
        return self._splits.keys()

    def items(self):
        return self._splits.items()

    def split_sizes(self) -> dict[str, int]:
        return {k: len(v) for k, v in self._splits.items()}


def _print_summary(
    grammar_name: str,
    language_0: str,
    language_1: str,
    proportion_shared: float = 0.0,
    share_singleton_pos: bool = False,
    setting: str = None,
    priming_dir: str = PRIMING_DIR,
):
    """Load and print split sizes / a sample sentence for one (or all) settings."""
    settings = SETTINGS if setting is None else [setting]
    for s in settings:
        ds = PrimingDataset(
            grammar_name, language_0, language_1, proportion_shared, share_singleton_pos, s, priming_dir
        )
        print(f"\n=== {s} ({ds.csv_path}) ===")
        for key, sentences in ds.items():
            example = sentences[0] if sentences else "<empty>"
            print(f"  {key:>22}: n={len(sentences):<5} e.g. {example!r}")


if __name__ == "__main__":
    fire.Fire(_print_summary)
