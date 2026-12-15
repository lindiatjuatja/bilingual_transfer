# Evaluate saved checkpoints on the packed eval sequences (eval_{0,1}.jsonl, packed exactly
# as in training) and record per-token losses
import fire
import json
import logging
import numpy as np
import os
import pandas as pd
import pathlib
import torch

from tqdm import tqdm
from transformers import GPT2LMHeadModel

from src.tokenizer import CustomTokenizer
from src.utils import (
    PROJECT_ROOT,
    DATASET_DIR,
    set_all_seeds,
    get_logger,
    get_langs_and_prop_shared_from_dirname,
    parse_setting_and_seed,
)
from src.vocabulary import PUNCT

set_all_seeds(42)
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)

log = get_logger(__name__)

# per-run outputs: results/language_modeling/packed_eval_losses/<grammar>/<setting>/<size>/lang_0=<l0>/<run>/seed=N/
RESULTS_DIR = PROJECT_ROOT / "results/language_modeling/packed_eval_losses"
# Same as MAX_EVAL_SEQUENCES in scripts/pretrain/train.py: the in-loop eval uses the first 1000 rows
MAX_EVAL_SEQUENCES = 1000
# Same as train.py's default max_length (tokenize_function truncates to it)
MAX_LENGTH = 1024


def get_model_checkpoints(model_dir: str):
    model_dir = pathlib.Path(model_dir)
    checkpoint_dirs = [d for d in model_dir.iterdir() if d.is_dir() and d.name.startswith("checkpoint-")]
    checkpoint_dirs.sort(key=lambda d: int(d.name.split("-")[1]))
    return checkpoint_dirs


def parse_model_dir(model_dir: str, results_dir: pathlib.Path = RESULTS_DIR) -> dict:
    """Parse a model dir into its run info, dataset dir, results dest dir, and evaluated lang indices."""
    model_dir_path = pathlib.Path(model_dir)
    # model_dir layout: <MODELS_DIR>/<grammar_name>/lang_0=..+lang_1=..+prop_shared=../<model_size>/<setting>_<seed>
    exp_dirname = model_dir_path.parent.parent.name
    grammar_name = model_dir_path.parent.parent.parent.name
    model_size = model_dir_path.parent.name
    dataset_langs = get_langs_and_prop_shared_from_dirname(exp_dirname)
    l0, l1, prop_shared = dataset_langs["lang_0"], dataset_langs["lang_1"], dataset_langs["prop_shared"]
    share_singleton_pos_suffix = "+share_singleton_pos=True" if dataset_langs["share_singleton_pos"] else ""
    setting_and_seed = parse_setting_and_seed(model_dir_path.name)
    setting, seed = setting_and_seed["setting"], setting_and_seed["seed"]
    exp_dest_dir = results_dir / grammar_name / setting / model_size / f"lang_0={l0}" / (
        f"lang_0={l0}+lang_1={l1}+prop_shared={prop_shared}{share_singleton_pos_suffix}"
    ) / f"seed={seed}"

    lang_indices = [0, 1]
    if setting == "mono-0":
        lang_indices = [0]
    elif setting == "mono-1":
        lang_indices = [1]

    return {
        "grammar_name": grammar_name,
        "lang_0": l0,
        "lang_1": l1,
        "setting": setting,
        "model_dataset": os.path.join(DATASET_DIR, grammar_name, exp_dirname),
        "exp_dest_dir": exp_dest_dir,
        "lang_indices": lang_indices,
    }


def load_packed_eval(model_dataset: str, lang_idx: int, max_sequences: int) -> dict:
    """Load the first max_sequences packed rows of eval_{lang_idx}.jsonl, with per-token
    original sample index and position within that sample (samples end with PUNCT)."""
    texts = []
    with open(pathlib.Path(model_dataset) / f"eval_{lang_idx}.jsonl") as f:
        for line in f:
            if len(texts) >= max_sequences:
                break
            texts.append(json.loads(line)["text"])
    indices_df = pd.read_csv(pathlib.Path(model_dataset) / f"eval_{lang_idx}_indices.csv", nrows=len(texts))

    sample_idx, pos_in_sample = [], []
    for text, sample_indices in zip(texts, indices_df["sample_indices"]):
        sample_indices = json.loads(sample_indices)
        row_sample_idx, row_pos = [], []
        seg, pos = 0, 0
        for tok in text.split():
            row_sample_idx.append(sample_indices[seg])
            row_pos.append(pos)
            pos += 1
            if tok == PUNCT:
                seg, pos = seg + 1, 0
        assert seg == len(sample_indices), f"{seg} samples in row, expected {len(sample_indices)}"
        sample_idx.append(row_sample_idx)
        pos_in_sample.append(row_pos)

    return {
        "texts": texts,
        "rows": indices_df["row"].to_numpy(),
        "sample_idx": sample_idx,
        "pos_in_sample": pos_in_sample,
    }


def evaluate_packed(model, tokenizer, data: dict, batch_size: int, device: str) -> dict:
    """Per-token NLL on packed rows; all arrays are (n_rows, max_len), aligned to token positions."""
    encoded = [tokenizer(t, truncation=True, max_length=MAX_LENGTH)["input_ids"] for t in data["texts"]]
    n_rows, max_len = len(encoded), max(len(ids) for ids in encoded)

    token_ids = np.full((n_rows, max_len), -1, dtype=np.int32)
    nll = np.full((n_rows, max_len), np.nan, dtype=np.float32)
    sample_idx = np.full((n_rows, max_len), -1, dtype=np.int64)
    pos_in_sample = np.full((n_rows, max_len), -1, dtype=np.int16)
    for r, ids in enumerate(encoded):
        n = len(ids)
        token_ids[r, :n] = ids
        sample_idx[r, :n] = data["sample_idx"][r][:n]
        pos_in_sample[r, :n] = data["pos_in_sample"][r][:n]

    for start in tqdm(range(0, n_rows, batch_size)):
        batch = token_ids[start:start + batch_size]
        mask = batch >= 0
        input_ids = torch.tensor(np.where(mask, batch, tokenizer.pad_token_id), dtype=torch.long, device=device)
        attention_mask = torch.tensor(mask, dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
            log_probs = torch.log_softmax(logits[:, :-1].float(), dim=-1)
            token_log_probs = log_probs.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
        batch_nll = -token_log_probs.cpu().numpy()
        nll[start:start + len(batch), 1:] = np.where(mask[:, 1:], batch_nll, np.nan)

    return {
        "token_ids": token_ids,
        "nll": nll,
        "sample_idx": sample_idx,
        "pos_in_sample": pos_in_sample,
        "row": data["rows"].astype(np.int32),
    }


def eval_checkpoints_for_model(
    model_dir: str,
    override: bool = False,
    final_only: bool = False,
    max_sequences: int = MAX_EVAL_SEQUENCES,
    batch_size: int = 32,
):
    model_dir_path = pathlib.Path(model_dir)
    run = parse_model_dir(model_dir, results_dir=RESULTS_DIR)

    checkpoint_dirs = get_model_checkpoints(model_dir)
    if final_only:
        if not (model_dir_path / "complete.txt").exists():
            log.info(f"Skipping {model_dir}: training not complete (no complete.txt)")
            return
        checkpoint_dirs = checkpoint_dirs[-1:]

    eval_data = {}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for checkpoint_dir in checkpoint_dirs:
        dest_dir = run["exp_dest_dir"] / checkpoint_dir.name
        todo = [
            l for l in run["lang_indices"]
            if override or not (dest_dir / f"eval_{l}_token_nll.npz").exists()
        ]
        if not todo:
            log.info(f"Checkpoint {checkpoint_dir} already evaluated, skipping.")
            continue

        log.info(f"Evaluating {checkpoint_dir} on packed eval for langs {todo}")
        tokenizer = CustomTokenizer.from_pretrained(checkpoint_dir)
        model = GPT2LMHeadModel.from_pretrained(checkpoint_dir).to(device)
        model.eval()

        dest_dir.mkdir(parents=True, exist_ok=True)
        for lang_idx in todo:
            if lang_idx not in eval_data:
                eval_data[lang_idx] = load_packed_eval(run["model_dataset"], lang_idx, max_sequences)
            out = evaluate_packed(model, tokenizer, eval_data[lang_idx], batch_size, device)
            output_path = dest_dir / f"eval_{lang_idx}_token_nll.npz"
            np.savez_compressed(output_path, **out)
            log.info(f"Saved {output_path} (mean NLL {np.nanmean(out['nll']):.4f})")


def eval_checkpoints_for_all_models(
    model_dir: str,
    model_size: str = None,
    setting: str = None,
    seed: int = None,
    override: bool = False,
    final_only: bool = True,  # paper compares final checkpoints only
    max_sequences: int = MAX_EVAL_SEQUENCES,
    batch_size: int = 32,
):
    # model_dir is an exp_dir (lang_0=..+lang_1=..+prop_shared=..); its children are
    # <model_size> dirs, whose children are the <setting>_<seed> model dirs.
    for model_size_dir in pathlib.Path(model_dir).iterdir():
        if not model_size_dir.is_dir():
            continue
        if model_size is not None and model_size_dir.name != model_size:
            continue
        for run_dir in model_size_dir.iterdir():
            if not run_dir.is_dir():
                continue
            run_info = parse_setting_and_seed(run_dir.name)
            if setting is not None and run_info["setting"] != setting:
                continue
            if seed is not None and run_info["seed"] != seed:
                continue
            log.info(f"Evaluating checkpoints for model {run_dir}")
            eval_checkpoints_for_model(
                str(run_dir), override=override, final_only=final_only,
                max_sequences=max_sequences, batch_size=batch_size,
            )


if __name__ == "__main__":
    fire.Fire(eval_checkpoints_for_all_models)
