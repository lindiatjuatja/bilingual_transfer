# Script to generate dataset for LM training
import fire
import gc
import json
import logging
import natsort
import os
import pandas as pd
import random
import re

from collections import deque

from src.utils import GRAMMAR_DIR, DATASET_DIR, get_logger
from src.vocabulary import PUNCT

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)
log = get_logger(__name__)

DATASET_SEED = int(os.getenv("DATASET_CONSTRUCTION_SEED", 42))


def pack_and_write_sequences(
    samples: list[list[str]],
    orig_indices: list[int],
    context_length: int,
    f,
    label: str = "",
) -> list[list[int]]:
    """
    Packs tokenized samples into context-length sequences, writing each one
    to the open file handle `f`. Returns per-row original sample indices.
    """
    logging.info("[%s] Sentences to pack: %d", label, len(samples))
    seq_indices: list[list[int]] = []
    current_sequence: list[str] = []
    cur_seq_indices: list[int] = []
    first_n: list[str] = []
    last_n: deque = deque(maxlen=5)

    def _write(seq: list[str]) -> None:
        text = ' '.join(seq)
        json.dump({"text": text}, f)
        f.write('\n')
        if len(first_n) < 5:
            first_n.append(text)
        last_n.append(text)

    for i, sample in enumerate(samples):
        if len(current_sequence) + len(sample) <= context_length:
            current_sequence.extend(sample)
            cur_seq_indices.append(orig_indices[i])
        else:
            _write(current_sequence)
            seq_indices.append(cur_seq_indices)
            current_sequence = list(sample)
            cur_seq_indices = [orig_indices[i]]
    if len(current_sequence) > 0:
        _write(current_sequence)
        seq_indices.append(cur_seq_indices)

    logging.info("[%s] First %d sequences:", label, len(first_n))
    for seq in first_n:
        logging.info("  %s", seq)
    logging.info("[%s] Last %d sequences:", label, len(last_n))
    for seq in last_n:
        logging.info("  %s", seq)

    return seq_indices


def _pack_and_save_split(
    samples: list[list[str]],
    orig_indices: list[int],
    context_length: int,
    jsonl_path: str,
    indices_csv_path: str,
    label: str,
) -> None:
    with open(jsonl_path, 'w') as f:
        sample_indices = pack_and_write_sequences(samples, orig_indices, context_length, f, label=label)
    df = pd.DataFrame({
        "row": list(range(len(sample_indices))),
        "sample_indices": sample_indices,
    })
    df.to_csv(indices_csv_path, index=False)
    logging.info("Saved %s split to %s", label, jsonl_path)


def _split_and_pack_sequences(
    lang_0_samples: list[list[str]],
    lang_1_samples: list[list[str]],
    context_length: int = 1024,
    train_eval_split: float = 0.95,
    save_dir: str = DATASET_DIR,
) -> None:
    """
    Splits samples into train and eval sets and packs sequences from two
    languages into a single dataset.
    """
    n = len(lang_0_samples)
    all_indices = list(range(n))
    random.shuffle(all_indices)
    split_point = int(n * train_eval_split)
    train_indices = all_indices[:split_point]
    eval_indices = all_indices[split_point:]
    del all_indices

    eval_0 = [lang_0_samples[i] for i in eval_indices]
    _pack_and_save_split(
        eval_0, eval_indices, context_length,
        os.path.join(save_dir, 'eval_0.jsonl'),
        os.path.join(save_dir, 'eval_0_indices.csv'),
        label="eval 0",
    )
    del eval_0
    gc.collect()

    eval_1 = [lang_1_samples[i] for i in eval_indices]
    _pack_and_save_split(
        eval_1, eval_indices, context_length,
        os.path.join(save_dir, 'eval_1.jsonl'),
        os.path.join(save_dir, 'eval_1_indices.csv'),
        label="eval 1",
    )
    del eval_1
    gc.collect()

    train_0 = [lang_0_samples[i] for i in train_indices]
    train_1 = [lang_1_samples[i] for i in train_indices]
    del lang_0_samples, lang_1_samples
    gc.collect()

    train_save_path = os.path.join(save_dir, f'train.jsonl')
    with open(train_save_path, 'w') as f:
        train_0_sample_indices = pack_and_write_sequences(train_0, train_indices, context_length, f, label="train 0")
        del train_0
        gc.collect()
        train_1_sample_indices = pack_and_write_sequences(train_1, train_indices, context_length, f, label="train 1")
        del train_1
        gc.collect()
    logging.info("Saved train split to %s", train_save_path)

    train_sample_indices = train_0_sample_indices + train_1_sample_indices
    lang_id = [0]*len(train_0_sample_indices) + [1]*len(train_1_sample_indices)
    # No need to shuffle languages as they will be shuffled during training

    train_df = pd.DataFrame({
        "row": list(range(len(train_sample_indices))),
        "sample_indices": train_sample_indices,
        "lang_id": lang_id
    })
    train_df.to_csv(os.path.join(save_dir, f'train_indices.csv'), index=False)

def _build_vocab_mapping(
    samples_0_path: str,
    samples_1_path: str,
    proportion_shared: float,
    seed: int,
    share_singleton_pos: bool = False,
) -> tuple[dict[str, str], dict[str, str], dict[str, int]]:
    """
    Scan both sample files to find all concept tokens, then assign final surface tokens.

    L0 exclusive  → token unchanged  (e.g. N1)
    L1 exclusive  → ! prefix         (e.g. !N1)
    Shared        → ? prefix         (e.g. ?N1, same in both languages)

    By default, POS categories with only one concept (e.g. a single copula)
    are never shared, since sharing the sole item would trivially and
    deterministically reveal the mapping between the two languages'
    vocabularies. Pass share_singleton_pos=True to allow them to be shared
    too (e.g. to build a dataset where 100% vocab shared truly means every
    token, including such function words, is shared).

    Returns:
        map_0:  intermediate token → final L0 surface token
        map_1:  intermediate token → final L1 surface token
        vocab:  final token → integer index (natsorted, includes PUNCT)
    """
    all_tokens: set[str] = set()
    for path in [samples_0_path, samples_1_path]:
        with open(path) as f:
            for line in f:
                all_tokens.update(json.loads(line)["text"].split())

    tokens = sorted(all_tokens)

    # Tokens are "{POS_prefix}{1-based concept index}" with an optional a/b
    # suffix for compound parts (e.g. N1, ADJ2, N4a). Group by (POS prefix,
    # concept index) to find POS categories with only a single concept.
    token_pos: dict[str, str] = {}
    pos_concept_indices: dict[str, set[str]] = {}
    for tok in tokens:
        pos, concept_idx = re.match(r"^([A-Za-z]+)(\d+)[ab]?$", tok).groups()
        token_pos[tok] = pos
        pos_concept_indices.setdefault(pos, set()).add(concept_idx)

    if share_singleton_pos:
        shareable_tokens = tokens
    else:
        shareable_tokens = [tok for tok in tokens if len(pos_concept_indices[token_pos[tok]]) > 1]

    # proportion_shared is a fraction of the full token set; singleton-category
    # tokens are never shareable, so cap n_shared at the shareable pool size.
    n_shared = min(int(len(tokens) * proportion_shared), len(shareable_tokens))
    rng = random.Random(seed)
    shared = set(rng.sample(shareable_tokens, n_shared))

    map_0: dict[str, str] = {}
    map_1: dict[str, str] = {}
    for tok in tokens:
        if tok in shared:
            map_0[tok] = f"?{tok}"
            map_1[tok] = f"?{tok}"
        else:
            map_0[tok] = tok
            map_1[tok] = f"!{tok}"

    final_tokens = set(map_0.values()) | set(map_1.values()) | {PUNCT}
    vocab = {tok: idx for idx, tok in enumerate(natsort.natsorted(final_tokens))}
    return map_0, map_1, vocab


def dataset(
    grammar_name: str,
    language_0: str,
    language_1: str,
    context_length: int = 512,
    train_eval_split: float = 0.9,
    save_dir: str = DATASET_DIR,
    proportion_shared: float = 0.0,
    vocab_seed: int = DATASET_SEED,
    grammars_dir: str = GRAMMAR_DIR,
    share_singleton_pos: bool = False,
) -> None:
    """
    Applies vocabulary assignment to samples from two languages and packs sequences
    for LM training.  Both sample files must use the shared per-POS indexed token
    format produced by generate_language_samples.

    Reads samples_{language_0}.jsonl and samples_{language_1}.jsonl from
    grammars_dir/<grammar_name>/.

    Token assignment (done here, not at sample-generation time):
      - L0 exclusive tokens: no prefix   (N1, V2, ...)
      - L1 exclusive tokens: ! prefix    (!N1, !V2, ...)
      - Shared tokens:       ? prefix    (?N1, ?V2, ...)

    By default, tokens from POS categories with only one concept (e.g. a
    single copula) are never shared, since sharing the sole item would
    trivially reveal the vocabulary mapping between languages. Set
    share_singleton_pos=True to allow those tokens to be shared as well, so
    that proportion_shared=1.0 shares every token, including such function
    words.
    """
    samples_0_path = os.path.join(grammars_dir, grammar_name, f"samples_{language_0}.jsonl")
    samples_1_path = os.path.join(grammars_dir, grammar_name, f"samples_{language_1}.jsonl")
    assert os.path.exists(samples_0_path), f"Samples file not found: {samples_0_path}"
    assert os.path.exists(samples_1_path), f"Samples file not found: {samples_1_path}"

    random.seed(DATASET_SEED)
    save_dir = os.path.join(save_dir, grammar_name, f"lang_0={language_0}+lang_1={language_1}+prop_shared={proportion_shared}")
    if share_singleton_pos:
        save_dir += "+share_singleton_pos=True"
    os.makedirs(save_dir, exist_ok=True)

    logging.info("Sharing %.0f%% of vocab", proportion_shared * 100)
    map_0, map_1, vocab = _build_vocab_mapping(
        samples_0_path, samples_1_path, proportion_shared, vocab_seed,
        share_singleton_pos=share_singleton_pos,
    )

    vocab_save_path = os.path.join(save_dir, "vocab.json")
    with open(vocab_save_path, "w") as f:
        json.dump({"vocab": vocab, "map_0": map_0, "map_1": map_1}, f, indent=2)
    logging.info("Saved vocab to %s", vocab_save_path)

    samples_0 = []
    with open(samples_0_path) as f:
        for line in f:
            tokens = json.loads(line)["text"].split()
            samples_0.append([map_0[t] for t in tokens] + [PUNCT])

    samples_1 = []
    with open(samples_1_path) as f:
        for line in f:
            tokens = json.loads(line)["text"].split()
            samples_1.append([map_1[t] for t in tokens] + [PUNCT])

    _split_and_pack_sequences(
        lang_0_samples=samples_0,
        lang_1_samples=samples_1,
        context_length=context_length,
        train_eval_split=train_eval_split,
        save_dir=save_dir,
    )


# TODO: add options to vary proportion of language data

if __name__ == "__main__":
    fire.Fire(dataset)
