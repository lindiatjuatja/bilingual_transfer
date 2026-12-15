"""
Bigram interchangeability similarity (BIS): per LM dataset, compares the
L0 x L0 and L1 x L1 blocks of the cosine-normalized POS interchangeability
matrix (B^T B) over off-diagonal POS pairs: Pearson r, mean |L0 - L1|,
n_pairs, and frequency-weighted r.

Writes results/similarity_metrics/<grammar>/bis/lang_0=<l0>/share_singleton_pos=<b>/
bis_L0xL0_vs_L1xL1.csv.
"""

import os

import fire
import numpy as np
import pandas as pd

from bigram_mapping import (
    BIGRAM_ROOT,
    SIMILARITY_RESULTS_DIR,
    cosine_normalize,
    grouped_interchangeability,
    load_bigram_mapping,
    token_group,
)
from src.utils import get_langs_and_prop_shared_from_dirname



def weighted_pearson(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    w = w / w.sum()
    dx, dy = x - (w * x).sum(), y - (w * y).sum()
    return (w * dx * dy).sum() / np.sqrt((w * dx**2).sum() * (w * dy**2).sum())


def block_pairs(sigma: np.ndarray, labels: list[str]) -> tuple[list[tuple[str, str]], np.ndarray, np.ndarray]:
    """(POS pairs, L0 x L0 values, L1 x L1 values) of cosine-normalized `sigma`
    over off-diagonal POS pairs whose L0-only and L1-only groups all exist."""
    cos = cosine_normalize(sigma)
    present = np.diag(sigma) > 0
    idx = {g: k for k, g in enumerate(labels) if present[k]}
    pos = [g for g in labels if g in idx and "!" + g in idx]
    pairs, a, b = [], [], []
    for i, p in enumerate(pos):
        for q in pos[i + 1:]:
            pairs.append((p, q))
            a.append(cos[idx[p], idx[q]])
            b.append(cos[idx["!" + p], idx["!" + q]])
    return pairs, np.array(a), np.array(b)


def group_freq(b, vocab: list[str]) -> dict[str, float]:
    """Unigram frequency per token group: B's row sums (P(e_i)) summed per group."""
    row_sums = np.asarray(b.sum(1)).ravel()
    freq = {}
    for tok, f in zip(vocab, row_sums):
        g = token_group(tok)
        freq[g] = freq.get(g, 0.0) + f
    return freq


def main(grammar_name: str = "base", lang_0: str = "svo", share_singleton_pos: bool = False, output_csv: str = None):
    rel_root = os.path.join(grammar_name, f"lang_0={lang_0}")
    rows = []
    for name in sorted(os.listdir(BIGRAM_ROOT / rel_root)):
        info = get_langs_and_prop_shared_from_dirname(name)
        if info["share_singleton_pos"] != share_singleton_pos:
            continue
        b, vocab = load_bigram_mapping(BIGRAM_ROOT / rel_root / name)
        sigma, labels = grouped_interchangeability(b, vocab)
        freq = group_freq(b, vocab)
        pairs, a, c = block_pairs(sigma, labels)
        g = {p: np.sqrt(freq[p] * freq["!" + p]) for pair in pairs for p in pair}
        w = np.array([g[p] * g[q] for p, q in pairs])
        rows.append({
            "lang_1": info["lang_1"],
            "prop_shared": info["prop_shared"],
            "pearson_r": np.corrcoef(a, c)[0, 1] if len(pairs) > 1 else np.nan,
            "mean_abs_diff": np.abs(a - c).mean() if pairs else np.nan,
            "n_pairs": len(pairs),
            "weighted_pearson_r": weighted_pearson(a, c, w) if len(pairs) > 1 else np.nan,
        })
    df = pd.DataFrame(rows).sort_values(["lang_1", "prop_shared"], ignore_index=True)
    out = output_csv or (
        SIMILARITY_RESULTS_DIR / grammar_name / "bis" / f"lang_0={lang_0}"
        / f"share_singleton_pos={share_singleton_pos}" / "bis_L0xL0_vs_L1xL1.csv"
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    df.to_csv(out, index=False)
    print(f"Saved {out}")
    return df


if __name__ == "__main__":
    fire.Fire(main)
