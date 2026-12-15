"""
Bigram mapping

Computes one bigram matrix per LM dataset over its packed training
sequences (train.jsonl), pooling both languages into a single matrix indexed
by the dataset's vocab.json ids plus one extra id, "!<punct>": <punct> in L1
sequences ("<punct>" is then <punct> in L0 sequences). 

Saves to
results/similarity_metrics/bigram_mapping/<grammar_name>/lang_0=<lang_0>/<dataset_dir_name>/
as bigram.npz + vocab.json (tokens in id order).
"""

import itertools
import json
import os
import re

import fire
import numpy as np
import pandas as pd
import scipy.sparse as sp
from tqdm import tqdm

from src.utils import PROJECT_ROOT, DATASET_DIR, get_langs_and_prop_shared_from_dirname

# raw per-dataset outputs: results/similarity_metrics/bigram_mapping/<grammar>/lang_0=<l0>/<dataset>/
# derived tables (bis.py, pcfg_rule_overlap.py): results/similarity_metrics/<grammar>/<metric>/lang_0=<l0>/
SIMILARITY_RESULTS_DIR = PROJECT_ROOT / "results/similarity_metrics"
BIGRAM_ROOT = SIMILARITY_RESULTS_DIR / "bigram_mapping"


PUNCT, L1_PUNCT = "<punct>", "!<punct>"


def split_punct_vocab(tok_to_id: dict[str, int]) -> dict[str, int]:
    """`tok_to_id` plus an L1 copy of <punct>, "!<punct>", appended after the
    model's ids (so every other id still matches the model)."""
    return {**tok_to_id, L1_PUNCT: len(tok_to_id)}


def _token_ids(seq: str, tok_to_id: dict[str, int], lang_id: int = None) -> list[int]:
    """Ids of a sequence's tokens; <punct> in an L1 (lang_id=1) sequence maps to
    "!<punct>" (vocab from `split_punct_vocab`)."""
    toks = seq.split()
    if lang_id == 1:
        toks = [L1_PUNCT if tok == PUNCT else tok for tok in toks]
    return [tok_to_id[tok] for tok in toks]


def _bigram_counts(
    sequences, tok_to_id: dict[str, int], lang_ids=None, chunk_size: int = 10_000
) -> sp.csr_matrix:
    """Sparse |V| x |V| counts of within-sequence bigrams (see `bigram_mapping`)."""
    lang_ids = itertools.repeat(None) if lang_ids is None else lang_ids
    id_seqs = (_token_ids(seq, tok_to_id, lang_id) for seq, lang_id in zip(sequences, lang_ids))
    shape = (len(tok_to_id), len(tok_to_id))
    counts = sp.csr_matrix(shape, dtype=np.int64)
    while chunk := list(itertools.islice(id_seqs, chunk_size)):
        prev_ids = [i for ids in chunk for i in ids[:-1]]
        next_ids = [i for ids in chunk for i in ids[1:]]
        counts += sp.coo_matrix(
            (np.ones(len(prev_ids), dtype=np.int64), (prev_ids, next_ids)), shape=shape
        ).tocsr()
    return counts


def bigram_mapping(
    sequences, tok_to_id: dict[str, int], lang_ids=None, chunk_size: int = 10_000
) -> sp.csr_matrix:
    """
    Bigram matrix B: B[i, j] = P(e_i) P(e_j | e_i)

    Returns B as a matrix of shape (|V|, |V|).
    """
    counts = _bigram_counts(sequences, tok_to_id, lang_ids, chunk_size)
    n_bigrams = counts.sum()
    if n_bigrams == 0:
        raise ValueError("No bigrams: every sequence has fewer than 2 tokens.")
    return counts / n_bigrams


def interchangeability_mapping(b: sp.spmatrix) -> sp.csr_matrix:
    """
    Interchangeability matrix Sigma_B = B^T B (Eq. 10) of a bigram matrix
    from `bigram_mapping`: entry (i, j) sums B[k, i] * B[k, j] over previous
    tokens e_k, so tokens preceded by similar tokens score high, weighted by
    frequency. Symmetric.
    """
    return (b.T @ b).tocsr()


VOCAB_STATUS = {"": "L0", "!": "L1", "?": "shared"}


def token_group(token: str) -> str:
    """Token category: its surface form without concept index, i.e. POS with
    the dataset's vocab prefix ("N" = L0-only noun, "!N" = L1-only, "?N" = shared)."""
    return re.sub(r"\d+", "", token)


def vocab_status(group: str) -> str:
    """"L0" / "L1" / "shared" for a `token_group` label ("<punct>" = <punct>
    in L0 sequences, "!<punct>" = in L1 sequences)."""
    return VOCAB_STATUS[group[0] if group[0] in "!?" else ""]


def _group_sort_key(group: str):
    """Language identity first (L0, L1, shared), then POS."""
    return list(VOCAB_STATUS.values()).index(vocab_status(group)), group.lstrip("!?")


def grouped_interchangeability(
    b: sp.spmatrix, vocab: list[str], group_fn=token_group
) -> tuple[np.ndarray, list[str]]:
    """
    Interchangeability summed over token groups: entry (g, h) = sum of
    Sigma_B[i, j] over tokens i in g, j in h, computed exactly as
    (B M)^T (B M) with M the |V| x G group-membership matrix, so the
    token-level Sigma_B is never formed.

    group_fn: token -> group label (default `token_group`: POS x vocab status).
    Returns (dense G x G matrix, group labels), groups ordered by language
    identity (L0, L1, shared), then POS.
    """
    token_groups = [group_fn(tok) for tok in vocab]
    labels = sorted(set(token_groups), key=_group_sort_key)
    group_idx = {g: k for k, g in enumerate(labels)}
    membership = sp.csr_matrix(
        (np.ones(len(vocab)), (np.arange(len(vocab)), [group_idx[g] for g in token_groups])),
        shape=(len(vocab), len(labels)),
    )
    bm = (b @ membership).toarray()
    return bm.T @ bm, labels


def subset_interchangeability(
    b: sp.spmatrix, vocab: list[str], tokens: list[str]
) -> np.ndarray:
    """Token-level Sigma_B restricted to `tokens` (rows and columns in that
    order), computed exactly as B[:, S]^T B[:, S]."""
    tok_to_id = {tok: idx for idx, tok in enumerate(vocab)}
    cols = b[:, [tok_to_id[tok] for tok in tokens]]
    return (cols.T @ cols).toarray()


def cosine_normalize(sigma: np.ndarray) -> np.ndarray:
    """Sigma[i, j] / sqrt(Sigma[i, i] Sigma[j, j]): similarity of previous-token
    distributions with the frequency weighting removed (0 where a diagonal is 0)."""
    norms = np.sqrt(np.diag(sigma))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num(sigma / np.outer(norms, norms))


def load_bigram_mapping(out_dir) -> tuple[sp.csr_matrix, list[str]]:
    """(B, vocab) saved by `main` in `out_dir`."""
    with open(os.path.join(out_dir, "vocab.json")) as f:
        vocab = json.load(f)
    return sp.load_npz(os.path.join(out_dir, "bigram.npz")), vocab


def _iter_train_texts(train_file: str, rows: set[int] = None):
    """Texts of train.jsonl's lines, in file order; only line numbers in `rows` if given."""
    with open(train_file) as f:
        for row, line in enumerate(f):
            if rows is None or row in rows:
                yield json.loads(line)["text"]


def main(
    grammar_name: str = "base",
    lang_0: str = "svo",
    lang_1s: list = None,
    prop_shared: list = None,
    share_singleton_pos: bool = None,
    max_sequences: int = None,
    overwrite: bool = False,
):
    """
    lang_1s / prop_shared: restrict to these partner languages / proportions
        (default: every lang_0=<lang_0> LM dataset, all variants).
    share_singleton_pos: keep only datasets with (True) / without (False) that
        suffix (default: both).
    max_sequences: use only the first n training sequences of each language
        per LM dataset. train.jsonl holds all L0 rows, then all L1 rows packed
        from the same samples in the same order, so the two halves' first n
        rows are (approximately) parallel.
    """
    if isinstance(lang_1s, str):
        lang_1s = [lang_1s]
    if isinstance(prop_shared, (int, float)):
        prop_shared = [prop_shared]
    out_root = BIGRAM_ROOT / grammar_name / f"lang_0={lang_0}"

    dataset_names = sorted(
        name for name in os.listdir(os.path.join(DATASET_DIR, grammar_name))
        if name.startswith(f"lang_0={lang_0}+")
    )
    for name in dataset_names:
        info = get_langs_and_prop_shared_from_dirname(name)
        if lang_1s is not None and info["lang_1"] not in lang_1s:
            continue
        if prop_shared is not None and info["prop_shared"] not in prop_shared:
            continue
        if share_singleton_pos is not None and info["share_singleton_pos"] != share_singleton_pos:
            continue
        out_dir = out_root / name
        if (out_dir / "bigram.npz").exists() and not overwrite:
            print(f"Skipping {name}: already exists")
            continue
        print(f"Dataset: {name}")

        with open(os.path.join(DATASET_DIR, grammar_name, name, "vocab.json")) as f:
            tok_to_id = split_punct_vocab(json.load(f)["vocab"])
        vocab = sorted(tok_to_id, key=tok_to_id.get)
        train_file = os.path.join(DATASET_DIR, grammar_name, name, "train.jsonl")
        # each packed training row is one language (dataset.py's train_indices.csv lang_id)
        lang_ids = pd.read_csv(
            os.path.join(DATASET_DIR, grammar_name, name, "train_indices.csv"), usecols=["lang_id"]
        )["lang_id"].to_list()
        rows = None
        if max_sequences is not None:
            l1_start = lang_ids.index(1)
            assert set(lang_ids[:l1_start]) == {0} and set(lang_ids[l1_start:]) == {1}, (
                f"{name}: train.jsonl rows are not L0 rows followed by L1 rows"
            )
            rows = [*range(min(max_sequences, l1_start)),
                    *range(l1_start, min(l1_start + max_sequences, len(lang_ids)))]
            lang_ids = [lang_ids[row] for row in rows]
            rows = set(rows)
        texts = _iter_train_texts(train_file, rows)
        b = bigram_mapping(tqdm(texts, total=len(lang_ids)), tok_to_id, lang_ids)

        os.makedirs(out_dir, exist_ok=True)
        sp.save_npz(out_dir / "bigram.npz", b)
        with open(out_dir / "vocab.json", "w") as f:
            json.dump(vocab, f)


if __name__ == "__main__":
    fire.Fire(main)
