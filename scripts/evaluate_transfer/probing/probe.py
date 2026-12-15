# Script to run POS probing experiments on a trained LM
# Expects probing datasets built by scripts/evaluate_transfer/probing/create_probing_dataset.py

import fire
import gc
import logging
import os
import json
from tqdm import tqdm
from typing import Union

from src.tasks.probing.dataset import (
    INPUT_TYPES, REP_DIR_PREFIX, STORED_INPUT_TYPES, get_labels_dir,
    load_probing_dataset_split, load_token_emb_inputs,
)
from src.tasks.probing.probes import LinearClassProbe
from src.tasks.probing.utils import get_checkpoint_dirs, get_output_dir, parse_input_types
from src.utils import PROBING_DIR, get_logger

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)
log = get_logger(__name__)


def _pred_subdir(random_control: bool, train_lang: int, eval_lang: int) -> str:
    if random_control:
        return "control=random"
    return "within_lang" if eval_lang == train_lang else "cross_lang"


def probe_model(
    model_path: str,
    data_dir: str,
    output_dir: str,
    num_train_samples: int = None,
    layers: Union[list[int], int] = None,
    seed: int = 42,
    random_control: bool = False,
    overwrite: bool = False,
    input_type: str = "hidden",
    data_seed: int = 42,
    exclude_first_sentence: bool = True,
):
    """
    Probes a trained LM for POS information using a linear probe.
    Args:
        model_path (str): Path to the pretrained language model.
        data_dir (str): Path to the directory containing text data.
        output_dir (str): create_probing_dataset.py's output_dir, where probe results are also
            saved.
        num_train_samples (int): Number of training samples to use (if None, use all).
        layers (list[int]): List of layer indices to extract representations from.
        seed (int): Random seed for reproducibility.
        overwrite (bool): Re-run probes even if their results file already exists.
        random_control (bool): probe the random control labels (each token type gets a fixed
            random POS) instead of real POS, within language only; results get a
            _control=random suffix.
        input_type (str): probe inputs: stored per-layer representations, "hidden" (hidden
            states) or "query" / "key" / "value" (attention query / key / value vectors), or
            "token_emb".
        data_seed (int): seed create_probing_dataset.py split the probing lines with (used to
            rebuild them for token_emb inputs).
        exclude_first_sentence (bool): leave the first sentence of each packed line out of the
            test sets (training data unchanged); results and predictions get a _nofirst suffix.
    """
    output_dir = get_output_dir(model_path, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    # Get layers to probe from dataset
    dataset_0_dir = os.path.join(output_dir, "eval_0")
    dataset_1_dir = os.path.join(output_dir, "eval_1")
    assert os.path.exists(dataset_0_dir) or not os.path.exists(dataset_1_dir), \
        "Both language datasets should exist."
        
    if input_type not in INPUT_TYPES:
        raise ValueError(f"Invalid input type: {input_type!r} (expected one of {INPUT_TYPES}).")
    if input_type in STORED_INPUT_TYPES:
        prefix = f"{REP_DIR_PREFIX[input_type]}_"
        eval_0_train_dir = os.path.join(dataset_0_dir, "train")
        eval_1_train_dir = os.path.join(dataset_1_dir, "train")
        layer_dirs_0 = [d for d in os.listdir(eval_0_train_dir) if d.startswith(prefix)]
        layer_dirs_1 = [d for d in os.listdir(eval_1_train_dir) if d.startswith(prefix)]
        if not layer_dirs_0:
            raise FileNotFoundError(
                f"No {prefix}* representation dirs in {eval_0_train_dir}; build them with "
                f"create_probing_dataset.py --input_types={input_type}"
            )
        assert set(layer_dirs_0) == set(layer_dirs_1), \
            "Layer directories in both languages should match."
        if layers is None:
            layers = sorted([int(d.split("_")[1]) for d in layer_dirs_0])
        elif isinstance(layers, int):
            layers = [layers]
    else:
        # token_emb inputs don't depend on the layer; one placeholder key
        layers = [0]

    input_suffix = f"_input={input_type}"
    input_suffix += "_nofirst" if exclude_first_sentence else ""
    probe_output_dir = os.path.join(output_dir, "logistic_regression", f"seed={seed}")
    log.info(f"Probing {input_type} inputs, layers: {layers}")
    control_suffix = "_control=random" if random_control else ""
    probe_results_path = os.path.join(
        probe_output_dir, f"pos_n={num_train_samples}{control_suffix}{input_suffix}_probe_results.json"
    )
    os.makedirs(os.path.dirname(probe_results_path), exist_ok=True)
    if os.path.exists(probe_results_path) and not overwrite:
        log.info(f"Probe results already exist at {probe_results_path}, skipping...")
        return

    probe_preds_dir = os.path.join(probe_output_dir, "preds", f"pos_n={num_train_samples}{input_suffix}")
    os.makedirs(probe_preds_dir, exist_ok=True)

    probe = LinearClassProbe(seed=seed)

    probe_results = {0: {}, 1: {}}
    dataset_dirs = [dataset_0_dir, dataset_1_dir]

    # token_emb inputs for the whole split (None -> load stored representations per layer)
    split_inputs = {(lang, split): None for lang in (0, 1) for split in ("train", "test")}
    if input_type == "token_emb":
        for lang, split in split_inputs:
            split_inputs[(lang, split)] = load_token_emb_inputs(
                model_path=model_path,
                data_path=os.path.join(data_dir, f"eval_{lang}.jsonl"),
                split=split,
                labels_dir=get_labels_dir(dataset_dirs[lang], split),
                data_seed=data_seed,
            )

    for layer in layers:
        log.info(f"Training probes for layer {layer}...")

        cross_flags = (False,) if random_control else (False, True)
        test_sets = {
            (lang, cross): load_probing_dataset_split(
                dataset_dir=dataset_dirs[lang],
                split="test",
                layer=layer,
                random_control=random_control,
                cross_lang=cross,
                inputs=split_inputs[(lang, "test")],
                input_type=input_type,
                exclude_first_sentence=exclude_first_sentence,
            )
            for lang in (0, 1) for cross in cross_flags
        }

        for train_lang in (0, 1):
            eval_langs = [train_lang] if random_control else [0, 1]
            tests = [
                test_sets[(eval_lang, not random_control and eval_lang != train_lang)]
                for eval_lang in eval_langs
            ]
            log.info(f"Training probe for layer {layer} on language {train_lang}...")
            train = load_probing_dataset_split(
                dataset_dir=dataset_dirs[train_lang],
                split="train",
                layer=layer,
                num_samples=num_train_samples,
                random_control=random_control,
                seed=seed,
                inputs=split_inputs[(train_lang, "train")],
                input_type=input_type,
            )
            results, pred_df_list = probe.train_and_eval(
                X_train=train.inputs,
                y_train=train.labels,
                X_test=[t.inputs for t in tests],
                y_test=[t.labels for t in tests],
            )
            # results are keyed by test set index; re-key by eval lang
            layer_results = {
                key: {eval_lang: vals[i] for i, eval_lang in enumerate(eval_langs)}
                for key, vals in results.items()
            }
            for eval_lang, df in zip(eval_langs, pred_df_list):
                pred_dir = os.path.join(probe_preds_dir, _pred_subdir(random_control, train_lang, eval_lang), f"train_lang={train_lang}")
                os.makedirs(pred_dir, exist_ok=True)
                df.to_csv(f"{pred_dir}/layer={layer}_eval_lang={eval_lang}_pred.csv", index=False)

            del train, pred_df_list
            gc.collect()
            probe_results[train_lang][layer] = layer_results

        del test_sets
        gc.collect()
    del split_inputs

    results = {
        "probe_lang_0": probe_results[0],
        "probe_lang_1": probe_results[1],
    }

    metric = probe.metric

    probe_dict = {
        "model_dir": model_path,
        "data_dir": data_dir,
        "probe_type": "logistic_regression",
        "input_type": input_type,
        "metric": metric,
        metric: results,
    }
    with open(probe_results_path, "w") as f:
        json.dump(probe_dict, f, indent=4)

    log.info(f"Probe results saved to {probe_results_path}")
    log.info(probe_dict)


def main(
    model_dir: str,
    data_dir: str,
    output_dir: str = PROBING_DIR,
    num_train_samples: int = 5000,
    layers: Union[list[int], int] = None,
    seed: int = 42,
    random_control: bool = False,
    overwrite: bool = False,
    checkpoint: int = -1,
    input_types: Union[list[str], str] = "hidden,value,token_emb",
    data_seed: int = 42,
    exclude_first_sentence: bool = True,
):
    """
    Probes model checkpoint components for POS information.
    Args:
        model_dir (str): Directory containing model checkpoints.
        data_dir (str): Path to the directory containing text data.
        output_dir (str): create_probing_dataset.py's output_dir, where probe results are also
            saved (default: $PROBING_DIR).
        num_train_samples (int): Number of training samples to use (if None, use all).
        layers (list[int]): List of layer indices to extract representations from.
        seed (int): Random seed for reproducibility.
        overwrite (bool): Re-run probes even if their results file already exists.
        random_control (bool): probe the random control labels (each token type gets a fixed
            random POS) instead of real POS, within language only; results get a
            _control=random suffix.
        checkpoint (int): Only process this checkpoint step (-1 = the latest, the default);
            None processes all checkpoints.
        input_types (Union[list[str], str]): probe input type(s), comma-separated: "hidden",
            "query", "key", "value", "token_emb" (see probe_model); default
            "hidden,value,token_emb" (the three probe types in the paper).
        data_seed (int): seed create_probing_dataset.py split the probing lines with.
        exclude_first_sentence (bool): leave the first sentence of each packed line out of the
            test sets (default, as in the paper); results get a _nofirst suffix.
    """
    if output_dir is None:
        raise ValueError("Set the PROBING_DIR env var or pass --output_dir.")
    input_types = parse_input_types(input_types, INPUT_TYPES)

    checkpoint_dirs = get_checkpoint_dirs(model_dir, checkpoint)
    log.info(f"Found {len(checkpoint_dirs)} checkpoints in {model_dir}")

    for checkpoint in tqdm(checkpoint_dirs):
        for input_type in input_types:
            log.info(f"Probing checkpoint: {checkpoint} ({input_type} inputs)")
            probe_model(
                model_path=checkpoint,
                data_dir=data_dir,
                output_dir=output_dir,
                num_train_samples=num_train_samples,
                layers=layers,
                seed=seed,
                random_control=random_control,
                overwrite=overwrite,
                input_type=input_type,
                data_seed=data_seed,
                exclude_first_sentence=exclude_first_sentence,
            )

if __name__ == "__main__":
    fire.Fire(main)