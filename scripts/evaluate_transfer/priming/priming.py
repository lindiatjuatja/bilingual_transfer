# Script to run cross-lingual structural priming experiments

import fire
import json
import logging
import random
import torch

from pathlib import Path
from tqdm import tqdm

from transformers import (
    GPT2LMHeadModel,
)
from transformers.utils import logging as hf_logging
from torch.optim import AdamW

from src.tasks.priming.dataset import SETTINGS, PrimingDataset
from src.tokenizer import CustomTokenizer
from src.utils import \
    PROJECT_ROOT, get_logger, set_all_seeds, get_langs_and_prop_shared_from_dirname, parse_setting_and_seed, get_model_checkpoint_steps

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

log = get_logger(__name__)

PRIMING_LOGPROBS_DIR = PROJECT_ROOT / "results/priming/logprobs"

def get_stimuli_logprobs(
    model,
    test_ids_list,
) -> list[float]:
    model.eval()
    all_token_log_probs = []
    for test_ids in test_ids_list:
        with torch.no_grad():
            outputs = model(test_ids)
            shift_logits = outputs.logits[:, :-1, :]
            shift_labels = test_ids[:, 1:]
            log_probs = torch.log_softmax(shift_logits, dim=-1)
            token_log_probs = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
            token_log_probs = token_log_probs.squeeze(0).tolist()
        all_token_log_probs.append(sum(token_log_probs))
    return all_token_log_probs


def finetune_stimuli(
    model,
    lr,
    train_ids_list,
    test_ids_0,
    test_ids_1,
):
    optimizer = AdamW(
        model.parameters(),
        lr=lr,
    )

    model.train()
    # disable dropout
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    for input_ids in train_ids_list:
        optimizer.zero_grad()
        outputs = model(input_ids, labels=input_ids)
        outputs.loss.backward()
        optimizer.step()

    post_test_0_log_probs = get_stimuli_logprobs(model, test_ids_0)
    post_test_1_log_probs = get_stimuli_logprobs(model, test_ids_1)

    return post_test_0_log_probs, post_test_1_log_probs


def priming(
    model_dir: str,
    prime: str = None,
    checkpoint: int = -1,
    results_dir: str = PRIMING_LOGPROBS_DIR,
    lr: float = 5e-5,
    n_finetune_samples: int = 20,
    n_subsample_groups: int = 50,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    model_dir = Path(model_dir)
    results_dir = Path(results_dir)
    # Expected layout: <output_dir>/<grammar_name>/<lang_0=..+lang_1=..+prop_shared=..>/<size>/<setting>_<seed>
    parts = model_dir.parts
    lang_idx = next(
        (i for i, p in enumerate(parts) if p.startswith("lang_0=")),
        None,
    )
    if lang_idx is None or lang_idx < 1 or lang_idx + 2 >= len(parts):
        raise ValueError(
            "model_dir must point at a run directory of the form "
            ".../<grammar_name>/<lang_0=..+lang_1=..+prop_shared=..>/<size>/<setting>_<seed> "
            f"(got {model_dir})"
        )
    model_subdir_parts = parts[lang_idx - 1 : lang_idx + 3]
    grammar_name = model_subdir_parts[0]
    model_info = get_langs_and_prop_shared_from_dirname(model_subdir_parts[1])
    lang_0 = model_info["lang_0"]
    lang_1 = model_info["lang_1"]
    prop_shared = model_info["prop_shared"]
    share_singleton_pos = model_info["share_singleton_pos"]
    size = model_subdir_parts[2]
    setting_and_seed = parse_setting_and_seed(model_subdir_parts[3])
    # logprobs are saved without the training setting, so only bilingual models are primed
    if setting_and_seed["setting"] != "bilingual":
        raise ValueError(f"priming expects a bilingual model, got setting {setting_and_seed['setting']!r}")
    seed = setting_and_seed["seed"]

    results_dir = results_dir / grammar_name / size / f"lang_0={lang_0}"
    share_singleton_pos_suffix = "+share_singleton_pos=True" if share_singleton_pos else ""
    results_dir = results_dir / (
            f"lang_0={lang_0}"
            f"+lang_1={lang_1}"
            f"+prop_shared={prop_shared}"
            f"{share_singleton_pos_suffix}"
    ) / f"seed={seed}"

    if checkpoint is None or checkpoint == -1:
        # find all checkpoint values
        checkpoints = get_model_checkpoint_steps(model_dir)
        assert len(checkpoints) > 0, f"No checkpoints present at {model_dir}"
        if checkpoint == -1:
            checkpoints = [checkpoints[-1]]
    else:
        checkpoints = [checkpoint]

    if prime is None:
        prime_settings = SETTINGS
    else:
        prime_settings = [prime]

    for checkpoint in checkpoints:
        checkpoint_dir = model_dir / f"checkpoint-{checkpoint}"
        tokenizer = CustomTokenizer.from_pretrained(checkpoint_dir)
        log.info(f"Running priming experiment on {checkpoint_dir}")

        for prime in prime_settings:
            logging.info(f"Priming setting: {prime}")
            dataset = PrimingDataset(grammar_name, lang_0, lang_1, prop_shared, share_singleton_pos, prime)
            structure_0, structure_1 = prime.split("_")
            train_langs = [0, 1]
            test_langs = [1, 0]

            results = {}

            for train_lang, test_lang in zip(train_langs, test_langs):
                target_lang_label = lang_1 if train_lang == 0 else lang_0
                # when lang_0 == lang_1 (svo+svo) the two directions (train L0 -> test L1 
                # and train L1 -> test L0) would collide on the same key and the second
                # would overwrite the first; disambiguate by the test-language index
                if lang_0 == lang_1:
                    target_lang_label = f"{target_lang_label}_test{test_lang}"

                results[target_lang_label] = {}
                structure_0_results = {}
                structure_1_results = {}

                train_0 = dataset[f"train_{train_lang}-{structure_0}"]
                train_1 = dataset[f"train_{train_lang}-{structure_1}"]
                test_0 = dataset[f"test_{test_lang}-{structure_0}"]
                test_1 = dataset[f"test_{test_lang}-{structure_1}"]
                assert (len(train_0) == len(train_1)) & (len(test_0) == len(test_1)), f"Datasets should be parallel"

                train_0_ids = [tokenizer.encode(s, return_tensors="pt").to(device) for s in train_0]
                train_1_ids = [tokenizer.encode(s, return_tensors="pt").to(device) for s in train_1]
                test_0_ids = [tokenizer.encode(s, return_tensors="pt").to(device) for s in test_0]
                test_1_ids = [tokenizer.encode(s, return_tensors="pt").to(device) for s in test_1]

                model = GPT2LMHeadModel.from_pretrained(checkpoint_dir)
                model = model.to(device)
                # get pre-finetune log probs for test lang
                structure_0_results["orig_logprobs"] = get_stimuli_logprobs(model, test_0_ids)
                structure_1_results["orig_logprobs"] = get_stimuli_logprobs(model, test_1_ids)

                structure_0_results[f"prime_match"] = {}
                structure_0_results[f"prime_mismatch"] = {}
                structure_1_results[f"prime_match"] = {}
                structure_1_results[f"prime_mismatch"] = {}
                
                for subsample_seed in tqdm(range(n_subsample_groups)):
                    set_all_seeds(subsample_seed)
                    # randomly draw indices for train samples
                    sample_indices = [i for i in range(len(train_0))]
                    train_indices = random.sample(sample_indices, k=n_finetune_samples)
                    # restore model
                    model = GPT2LMHeadModel.from_pretrained(checkpoint_dir)
                    model = model.to(device)
                    # finetune on structure 0 in train lang, get test lang logprobs for structures 0 and 1
                    post_0_test_0_log_probs, post_0_test_1_log_probs = \
                        finetune_stimuli(model, lr, [train_0_ids[i] for i in train_indices], test_0_ids, test_1_ids)
                    # restore model
                    model = GPT2LMHeadModel.from_pretrained(checkpoint_dir)
                    model = model.to(device)
                    # finetune on structure 1 in train lang, get test lang logprobs for structures 0 and 1
                    post_1_test_0_log_probs, post_1_test_1_log_probs = \
                        finetune_stimuli(model, lr, [train_1_ids[i] for i in train_indices], test_0_ids, test_1_ids)

                    structure_0_results[f"prime_match"][subsample_seed] = post_0_test_0_log_probs
                    structure_0_results[f"prime_mismatch"][subsample_seed] = post_1_test_0_log_probs
                    structure_1_results[f"prime_match"][subsample_seed] = post_1_test_1_log_probs
                    structure_1_results[f"prime_mismatch"][subsample_seed] = post_0_test_1_log_probs

                results[target_lang_label][structure_0] = structure_0_results
                results[target_lang_label][structure_1] = structure_1_results
                    
            checkpoint_results_dir = results_dir / f"checkpoint-{checkpoint}"
            checkpoint_results_dir.mkdir(parents=True, exist_ok=True)

            output_file = checkpoint_results_dir / f"{prime}.json"
            with open(output_file, "w") as f:
                json.dump(results, f, indent=4)
            log.info(f"Saved results to {output_file}")

                
if __name__ == "__main__":
    fire.Fire(priming)
