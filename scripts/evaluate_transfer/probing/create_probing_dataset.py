# Script to build probing datasets (hidden states + labels, train/test splits) for every
# checkpoint of a trained LM. Run before scripts/evaluate_transfer/probing/probe.py.
# --input_types=hidden,value also stores each layer's attention value vectors (query / key:
# attention query / key vectors; all of query, key, value come from one forward pass).
# Labels: POS tags
import fire
import logging
import os
from tqdm import tqdm
from typing import Union

from src.tasks.probing.dataset import STORED_INPUT_TYPES, DatasetBuilder
from src.tasks.probing.utils import get_checkpoint_dirs, get_output_dir, parse_input_types
from src.utils import PROBING_DIR, get_logger

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)
log = get_logger(__name__)


def check_parallel_packing(data_dir: str, eval_split_name: str = "eval") -> None:
    """
    The two languages' probing splits are parallel (same underlying sentences
    in train and in test) only if both eval files are packed identically:
    DatasetBuilder shuffles packed lines with the same seed for each language,
    so identical packing gives the same lines in each split. This holds
    because linearization only reorders a shared latent tree, so a sentence has
    the same length in both languages; fail loudly if that ever stops holding.
    """
    with open(os.path.join(data_dir, f"{eval_split_name}_0_indices.csv")) as f0, \
            open(os.path.join(data_dir, f"{eval_split_name}_1_indices.csv")) as f1:
        if f0.read() != f1.read():
            raise ValueError(
                f"{eval_split_name}_0 and {eval_split_name}_1 in {data_dir} are not packed "
                "identically, so the two languages' probing splits would not be parallel."
            )


def create_probing_dataset(
    model_path: str,
    data_dir: str,
    output_dir: str,
    seed: int = 42,
    eval_split_name: str = "eval",
    input_types: list[str] = ("hidden",),
    num_test_seq: int = None,
):
    """
    Creates and saves POS probing datasets (train/test splits).
    Processes all layers.

    Args:
        model_path (str): Path to the pretrained language model.
        data_dir (str): Path to the directory containing eval text data (JSONL format).
        output_dir (str): Directory to save the probing datasets.
        seed (int): Random seed for reproducibility.
        eval_split_name (str): Name of the evaluation split to use (e.g., "eval"), in case we want to do filtering beforehand.
        input_types (list[str]): stored representations to build: "hidden" (hidden states)
            and/or "query" / "key" / "value" (attention query / key / value vectors), per layer.
        num_test_seq (int): test lines per language (None: the default split, see main).
    """
    output_dir = get_output_dir(model_path, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    lang_0_data = os.path.join(data_dir, f"{eval_split_name}_0.jsonl")
    lang_1_data = os.path.join(data_dir, f"{eval_split_name}_1.jsonl")
    check_parallel_packing(data_dir, eval_split_name)

    for lang_id, data_path in enumerate(tqdm([lang_0_data, lang_1_data])):
        dataset_builder = DatasetBuilder(
            data_path=data_path,
            save_dir=output_dir,
            seed=seed,
            num_test_seq=num_test_seq,
        )
        dataset_builder.build_dataset(
            model_path=model_path,
            lang_id=lang_id,
            input_types=input_types,
        )


def main(
    model_dir: str,
    data_dir: str,
    output_dir: str = PROBING_DIR,
    seed: int = 42,
    checkpoint: int = -1,
    input_types: Union[list[str], str] = "hidden,value",
    num_test_seq: int = 200,
):
    """
    Creates probing datasets for all checkpoints in a directory (or just one).
    Args:
        model_dir (str): Directory containing model checkpoints.
        data_dir (str): Path to the directory containing text data.
        output_dir (str): Directory to save the probing datasets (default: $PROBING_DIR).
        seed (int): Random seed for reproducibility.
        checkpoint (int): Only process this checkpoint step (-1 = the latest, the default);
            None processes all checkpoints.
        input_types (Union[list[str], str]): stored representations to build, comma-separated:
            "hidden", "query" / "key" / "value" (attention query / key / value vectors);
            default "hidden,value" (the paper's contextual probes).
            POS labels are built either way.
        num_test_seq (int): test lines per language (default 200, ~25k tokens, as in the
            paper; None: the 20 left of the first 100 shuffled lines). The 80 train lines stay the same; use a separate output_dir, since
            an output_dir keeps the line selection it was built with.
    """
    if output_dir is None:
        raise ValueError("Set the PROBING_DIR env var or pass --output_dir.")
    input_types = parse_input_types(input_types, STORED_INPUT_TYPES)

    checkpoint_dirs = get_checkpoint_dirs(model_dir, checkpoint)
    log.info(f"Found {len(checkpoint_dirs)} checkpoints in {model_dir}")

    for checkpoint in tqdm(checkpoint_dirs):
        log.info(f"Creating probing dataset for checkpoint: {checkpoint}")
        create_probing_dataset(
            model_path=checkpoint,
            data_dir=data_dir,
            output_dir=output_dir,
            seed=seed,
            input_types=input_types,
            num_test_seq=num_test_seq,
        )


if __name__ == "__main__":
    fire.Fire(main)
