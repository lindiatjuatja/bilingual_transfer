"""
Per-pretraining-seed priming effects, averaged over test items and prime subsample draws.

Reads priming.py's results
    results/priming/logprobs/<grammar>/<size>/lang_0=<l0>/<run dir>/seed=<seed>/checkpoint-<step>/<prime>.json
(each run's latest checkpoint unless --checkpoint is given) and writes
    results/priming/<grammar>/pe_per_seed/lang_0=<l0>/share_singleton_pos=<b>/<size>_checkpoint-<step>.csv
with one row per (prime, L1, prop_shared, seed, direction, structure).

The priming effect is the paired quantity calculate_priming_effect.py fits its mixed
models on, surprisal_post[mismatched prime] - surprisal_post[matched prime] (nats), here
averaged over test items and draws. The design is balanced, so the mean over seeds of a
cell equals the mixed-model estimate for that cell in pe_summary.

direction: "into_L0" if the target language is L0, else "into_L1" (for L0 = L1
pairs, the targets are <lang>_test0 -> into_L0 and <lang>_test1 -> into_L1).
"""
import json
import pathlib

import fire
import numpy as np
import pandas as pd

from calculate_priming_effect import PRIMING_LOGPROBS_DIR, PRIMING_RESULTS_DIR, _pick_checkpoint_dir
from src.utils import get_langs_and_prop_shared_from_dirname

PRIMES = ("active_passive", "adj_relclause")
KEYS = ["prime", "lang_0", "lang_1", "prop_shared", "seed", "checkpoint", "direction", "structure"]


def _direction(target_lang: str, lang_0: str) -> str:
    if target_lang.endswith("_test0"):
        return "into_L0"
    if target_lang.endswith("_test1"):
        return "into_L1"
    return "into_L0" if target_lang == lang_0 else "into_L1"


def _run_rows(json_path: pathlib.Path, prime: str, meta: dict) -> list[dict]:
    with open(json_path) as f:
        results = json.load(f)
    rows = []
    for target_lang, by_structure in results.items():
        for structure, res in by_structure.items():
            # log-probs, rows = subsample draws, columns = test items;
            # surprisal(mismatched) - surprisal(matched) = logprob(matched) - logprob(mismatched)
            match = np.array([res["prime_match"][k] for k in sorted(res["prime_match"], key=int)])
            mismatch = np.array([res["prime_mismatch"][k] for k in sorted(res["prime_mismatch"], key=int)])
            assert match.shape == mismatch.shape, f"{json_path}: matched / mismatched shapes differ"
            rows.append({
                **meta, "prime": prime,
                "direction": _direction(target_lang, meta["lang_0"]), "structure": structure,
                "pe": float((match - mismatch).mean()),
                "n_items": match.shape[1], "n_draws": match.shape[0],
            })
    return rows


def main(
    grammar_name: str = "base",
    model_size: str = "xsmall",
    lang_0: str = "svo",
    share_singleton_pos: bool = False,
    checkpoint: int = -1,
    logprobs_dir: str = PRIMING_LOGPROBS_DIR,
    output_dir: str = PRIMING_RESULTS_DIR,
):
    """
    Args:
        checkpoint: step, -1 = each run's latest.
        logprobs_dir: priming.py's output root (default results/priming/logprobs).
        output_dir: CSV goes to <output_dir>/<grammar>/pe_per_seed/... (default results/priming).
    """
    base = pathlib.Path(logprobs_dir) / grammar_name / model_size / f"lang_0={lang_0}"
    rows = []
    for seed_dir in sorted(base.glob("*/seed=*")):
        info = get_langs_and_prop_shared_from_dirname(seed_dir.parent.name)
        if info["share_singleton_pos"] != share_singleton_pos:
            continue
        ckpt_dir = _pick_checkpoint_dir(seed_dir, checkpoint)
        meta = {
            "lang_0": info["lang_0"], "lang_1": info["lang_1"], "prop_shared": info["prop_shared"],
            "seed": int(seed_dir.name.removeprefix("seed=")), "checkpoint": int(ckpt_dir.name.split("-")[-1]),
        }
        for prime in PRIMES:
            json_path = ckpt_dir / f"{prime}.json"
            if json_path.exists():
                rows.extend(_run_rows(json_path, prime, meta))
    if not rows:
        raise FileNotFoundError(f"No priming results under {base}")

    df = pd.DataFrame(rows).sort_values(KEYS, ignore_index=True)
    df = df[KEYS + ["pe", "n_items", "n_draws"]]
    steps = sorted(df["checkpoint"].unique())
    step_tag = f"checkpoint-{steps[0]}" if len(steps) == 1 else "checkpoint-latest"
    out = (pathlib.Path(output_dir) / grammar_name / "pe_per_seed" / f"lang_0={lang_0}"
           / f"share_singleton_pos={share_singleton_pos}" / f"{model_size}_{step_tag}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"wrote {len(df)} rows -> {out}")


if __name__ == "__main__":
    fire.Fire(main)
