import os
import queue
import threading

import numpy as np
import pandas as pd
from torch.utils.data import IterableDataset, get_worker_info

from src.tokenizer import CustomTokenizer
from src.utils import FACT_DIR, get_logger

log = get_logger(__name__)


N_FACTS_PER_EXAMPLE = 10

# Splits each language is allowed to train on.
ELIGIBLE_SPLITS = {
    0: {"parallel", "train_0_only", "train_0_test_1"},
    1: {"parallel", "train_1_only", "train_1_test_0"},
}


def get_exp_name(
    lang_0: str,
    lang_1: str,
    prop_shared: float,
    share_singleton_pos: bool = False,
    swap_fact_splits: bool = False,
) -> str:
    name = f"lang_0={lang_0}+lang_1={lang_1}+prop_shared={prop_shared}"
    if share_singleton_pos:
        name += "+share_singleton_pos=True"
    if swap_fact_splits:
        name += "+swap_fact_splits=True"
    return name


def load_facts(grammar_name: str, exp_name: str, fact_dir: str = FACT_DIR) -> pd.DataFrame:
    path = os.path.join(fact_dir, grammar_name, exp_name, "facts.csv")
    assert os.path.exists(path), f"facts.csv for {grammar_name}/{exp_name} does not exist: {path}"
    return pd.read_csv(path)


class FactBufferDataset(IterableDataset):
    """Streams tokenized fact-recall training examples from a background thread.

    Each example concatenates N_FACTS_PER_EXAMPLE facts sampled (with
    replacement) from a single language's trainable splits.
    """

    def __init__(
        self,
        grammar_name: str,
        lang_0: str,
        lang_1: str,
        prop_shared: float,
        tokenizer: CustomTokenizer,
        buffer_size: int = 256,
        seed: int = 42,
        max_length: int = 1024,
        fact_dir: str = FACT_DIR,
        share_singleton_pos: bool = False,
        swap_fact_splits: bool = False,
    ):
        self.grammar_name = grammar_name
        self.exp_name = get_exp_name(
            lang_0, lang_1, prop_shared, share_singleton_pos, swap_fact_splits
        )
        self.tokenizer = tokenizer
        self.buffer_size = buffer_size
        self.seed = seed
        self.max_length = max_length

        self.facts_df = load_facts(grammar_name, self.exp_name, fact_dir)
        self.train_texts_by_lang = {
            0: self.facts_df[self.facts_df["split"].isin(ELIGIBLE_SPLITS[0])]["text_0"].to_list(),
            1: self.facts_df[self.facts_df["split"].isin(ELIGIBLE_SPLITS[1])]["text_1"].to_list()
        }

    def _sample_text(self, rng: np.random.Generator) -> tuple[int, str]:
        """(lang_id, untokenized text) of the next example."""
        lang_id = int(rng.integers(0, 2))
        sampled_facts = rng.choice(self.train_texts_by_lang[lang_id], size=N_FACTS_PER_EXAMPLE)
        return lang_id, " ".join(sampled_facts)

    def _sample_example(self, rng: np.random.Generator) -> dict:
        _, combined_text = self._sample_text(rng)
        input_ids = self.tokenizer(
            combined_text,
            truncation=True,
            max_length=self.max_length,
            return_tensors=None,
        )["input_ids"]
        return {
            "input_ids": input_ids,
        }

    def _producer(self, buf: "queue.Queue[dict]", stop_event: threading.Event, seed: int):
        rng = np.random.default_rng(seed)
        while not stop_event.is_set():
            example = self._sample_example(rng)
            while not stop_event.is_set():
                try:
                    buf.put(example, timeout=0.5)
                    break
                except queue.Full:
                    continue

    def __iter__(self):
        worker_info = get_worker_info()
        worker_id = worker_info.id if worker_info is not None else 0
        seed = self.seed + worker_id

        buf: "queue.Queue[dict]" = queue.Queue(maxsize=self.buffer_size)
        stop_event = threading.Event()
        producer_thread = threading.Thread(
            target=self._producer, args=(buf, stop_event, seed), daemon=True
        )
        producer_thread.start()

        try:
            while True:
                yield buf.get()
        finally:
            stop_event.set()
