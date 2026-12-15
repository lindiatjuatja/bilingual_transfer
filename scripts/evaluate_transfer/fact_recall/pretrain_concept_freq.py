"""Per-language PROPN / ADJ concept counts in an LM dataset's pretraining split.

Writes results/fact_recall/<grammar>/pretrain_concept_freq.csv with columns for: concept, pos, count_0, count_1.

uv run --env-file .env scripts/evaluate_transfer/fact_recall/pretrain_concept_freq.py --grammar_name=<grammar_name>
"""
import collections
import json
import os
import re

import fire
import pandas as pd

from src.utils import PROJECT_ROOT, DATASET_DIR

_TOK_RE = re.compile(r"^(!?)((PROPN|ADJ)\d+)$")


def main(grammar_name: str = "base",
         dataset_name: str = "lang_0=svo+lang_1=svo+prop_shared=0.0"):
    path = os.path.join(DATASET_DIR, grammar_name, dataset_name, "train.jsonl")
    counts = [collections.Counter(), collections.Counter()]
    with open(path) as f:
        for line in f:
            for tok in json.loads(line)["text"].split():
                m = _TOK_RE.match(tok)
                if m:
                    counts[1 if m.group(1) else 0][m.group(2)] += 1
    concepts = sorted(set(counts[0]) | set(counts[1]))
    df = pd.DataFrame({
        "concept": concepts,
        "pos": [re.match(r"[A-Z]+", c).group(0) for c in concepts],
        "count_0": [counts[0][c] for c in concepts],
        "count_1": [counts[1][c] for c in concepts],
    })
    out = PROJECT_ROOT / "results/fact_recall" / grammar_name / "pretrain_concept_freq.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"saved {len(df)} concepts to {out}; count_0 == count_1 for {(df.count_0 == df.count_1).mean():.1%}")


if __name__ == "__main__":
    fire.Fire(main)
