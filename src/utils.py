import ast
import fcntl
import json
import logging
import os
import pandas as pd
import pathlib
import random
import re
import time

import numpy as np

from pathlib import Path

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)


def get_logger(name=__name__) -> logging.Logger:
    logger = logging.getLogger(name)
    return logger


log = get_logger(__name__)


def set_all_seeds(seed: int):
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    random.seed(seed)

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        log.info(f"All seeds set to {seed}.")
    except:
        log.info("Torch unable to be imported, seeds set for numpy, random, and OS hash")


def get_project_root() -> Path:
    return Path(__file__).parent.parent


PROJECT_ROOT = get_project_root()
# Data, model and probing locations, set by env vars (see .env.template); data and
# models default to <repo>/data and <repo>/models
DATA_DIR = os.getenv("DATA_DIR", str(PROJECT_ROOT / "data"))
GRAMMAR_DIR = os.path.join(DATA_DIR, "grammars")  # <grammar>/trees.jsonl, samples_<lang>.jsonl, grammar_<lang>.json
DATASET_DIR = os.path.join(DATA_DIR, "datasets")  # <grammar>/<lm dataset>/ (pretrain/build_dataset.py)
FACT_DIR = os.path.join(DATA_DIR, "fact_exp")  # fact recall datasets
PRIMING_DIR = os.path.join(DATA_DIR, "priming")  # priming stimuli
MODELS_DIR = os.getenv("MODELS_DIR", str(PROJECT_ROOT / "models"))
# probing datasets (stored representations + labels) and probe results, laid out per
# model as <grammar>/<lang dir>/<size>/<setting>_<seed>/... (src/tasks/probing/utils.py
# get_output_dir); no default
PROBING_DIR = os.getenv("PROBING_DIR")


def parse_int_or_list(value):
    """Parse a config value as either int or list"""
    try:
        # Try parsing as integer first
        return int(value)
    except ValueError:
        try:
            # Try parsing as a Python literal (list)
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            # Fall back to comma-separated string parsing
            return [item.strip() for item in value.split(',')]


def safe_append_jsonl(filename, data, max_retries=5, retry_delay=0.1):
    """
    Safely append JSON lines to file with retry logic
    
    Args:
        filename: Path to file
        data: Either a single dict/object or a list of dicts/objects
    """
    # Convert data to list if it's a single item
    if not isinstance(data, list):
        data = [data]
    
    # Format all JSON lines before acquiring lock
    json_lines = ''.join(json.dumps(item) + '\n' for item in data)
    
    for attempt in range(max_retries):
        try:
            with open(filename, 'a') as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    f.write(json_lines)
                    f.flush()
                    os.fsync(f.fileno())
                    return True
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
        except BlockingIOError:
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (2 ** attempt))
            else:
                raise
    return False


# --------------- Data utils ---------------
def load_eval_samples(
    eval_indices_file: str,
    samples_file: str,
    n_samples: int = 10000
):
    def select_random_samples(indices_df, n_samples, samples_file):
        all_indices_strings = indices_df["sample_indices"].tolist()
        all_indices_lists = [json.loads(indices_str) for indices_str in all_indices_strings]
        all_indices_flat = [idx for sublist in all_indices_lists for idx in sublist]
        random.seed(42)
        random_indices = random.sample(all_indices_flat, min(n_samples, len(all_indices_flat)))
        wanted = set(random_indices)
        texts_by_idx = {}
        len_by_idx = {}
        with open(samples_file) as f:
            for line_num, line in enumerate(f):
                if line_num in wanted:
                    line_dict = json.loads(line)
                    texts_by_idx[line_num] = line_dict["text"]
                    len_by_idx[line_num] = line_dict["length"]
                    if len(texts_by_idx) == len(wanted):
                        break
        sample_texts = [texts_by_idx[i] for i in random_indices]
        line_lengths = [len_by_idx[i] for i in random_indices]
        return {
            "indices": random_indices,
            "texts": sample_texts,
            "length": line_lengths,
        }

    indices_df = pd.read_csv(eval_indices_file)
    lang_name = samples_file.split("_")[-1].split(".")[0]
    return select_random_samples(indices_df, n_samples, samples_file), lang_name


# --------------- Model analysis utils ---------------
def get_langs_and_prop_shared_from_dirname(dirname: str|pathlib.Path) -> dict:
    parts = str(dirname).split("+")
    if len(parts) < 3:
        raise ValueError(f"Invalid directory name: {dirname}")
    lang_0, lang_1, prop_shared = parts[:3]
    share_singleton_pos = any(part == "share_singleton_pos=True" for part in parts[3:])
    swap_fact_splits = any(part == "swap_fact_splits=True" for part in parts[3:])
    return {
        "lang_0": lang_0.split("=")[1],
        "lang_1": lang_1.split("=")[1],
        "prop_shared": float(prop_shared.split("=")[1]),
        "share_singleton_pos": share_singleton_pos,
        "swap_fact_splits": swap_fact_splits,
    }

# Matches {setting}_{seed}
SETTING_RE = re.compile(r"^(bilingual|mono-\d+)_(\d+)$")

def parse_setting_and_seed(name: str) -> dict:
    m = SETTING_RE.match(name)
    if not m:
        return {"setting": "bilingual", "seed": None}
    return {"setting": m.group(1), "seed": int(m.group(2))}

# for priming, might deprecate
def get_model_output_relpath(model_path: str | pathlib.Path) -> pathlib.Path:
    """
    Returns the trailing path components that identify a checkpoint, mirroring
    how scripts/pretrain/train.py lays out saved models:
    <grammar_name>/<lang_0=..+lang_1=..+prop_shared=..>/<model_size>/<setting>_<seed>/<checkpoint-N>
    """
    parts = pathlib.Path(str(model_path).rstrip("/")).parts
    if len(parts) < 5:
        raise ValueError(f"Model path too short to extract relative structure: {model_path}")
    return pathlib.Path(*parts[-5:])

def get_model_checkpoint_steps(model_dir: str) -> list[int]:
    checkpoint_steps = []
    for checkpoint_dir in os.listdir(model_dir):
        if checkpoint_dir.startswith("checkpoint-"):
            step_str = checkpoint_dir.split("checkpoint-")[-1]
            step = int(step_str)
            checkpoint_steps.append(step)
    return sorted(checkpoint_steps)