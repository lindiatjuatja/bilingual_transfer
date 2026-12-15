import fire
import json
import logging
import numpy as np
import os
import random
import torch
from transformers import AutoModel
from typing import Union

from src.tasks.probing.labels import get_pos_labels
from src.tasks.probing.extractor import ATTN_PROJECTIONS, HiddenRepExtractor, load_tokenizer
from src.utils import get_logger, set_all_seeds
from src.vocabulary import PUNCT, PUNCT_ALT, TOKEN_CLASSES, token_pos_category

POS_CATEGORIES = TOKEN_CLASSES + ["punct"]

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)

log = get_logger(__name__)


def load_lang_map(dataset_dir: str, lang_id: int) -> dict[str, str]:
    """
    Concept token -> surface token map for one language of a dataset, read
    from that dataset's vocab.json (the full vocabulary, not just tokens seen
    in a particular eval split). Both languages share the same concept tokens
    (the keys, e.g. "N23", "N4a"); map_0/map_1 give each concept's surface
    form (with the "!"/"?" dataset-construction prefix) in that language.
    """
    with open(os.path.join(dataset_dir, "vocab.json"), "r") as f:
        vocab = json.load(f)
    return vocab[f"map_{lang_id}"]


def concept_id(concept_token: str) -> str:
    """Strip the a/b compound-part suffix so both parts of a compound concept
    (e.g. "N4a", "N4b") map to the same underlying concept ("N4")."""
    return concept_token[:-1] if concept_token[-1] in "ab" else concept_token


def get_pos_concept_split_metadata(
    data: list[str],
    lang_map: dict[str, str],
    pos_categories: list[str] = POS_CATEGORIES,
    seed: int = 42,
    split_ratio: float = 0.8,
) -> np.array:
    """
    For each POS category, split that category's underlying concept IDs
    """
    rng = np.random.default_rng(seed)
    concepts_by_pos: dict[str, set[str]] = {pos: set() for pos in pos_categories}
    for concept_token in lang_map:
        pos = token_pos_category(concept_token)
        if pos in concepts_by_pos:
            concepts_by_pos[pos].add(concept_id(concept_token))

    train_concepts = set()
    test_concepts = set()
    singleton_concepts = set()
    for pos, pos_concepts in concepts_by_pos.items():
        if pos == "punct":
            continue
        if len(pos_concepts) < 2:
            # can't hold out a concept when there's only one (or none); these
            # go in train, and in test only for cross-lang evaluation (where the
            # surface form differs from the one seen in training)
            singleton_concepts.update(pos_concepts)
            continue
        pos_concepts = sorted(pos_concepts)
        rng.shuffle(pos_concepts)
        split_idx = int(len(pos_concepts) * split_ratio)
        split_idx = max(1, min(split_idx, len(pos_concepts) - 1))
        train_concepts.update(pos_concepts[:split_idx])
        test_concepts.update(pos_concepts[split_idx:])

    surface_to_concept = {surface: concept_id(c) for c, surface in lang_map.items()}

    concept_split_labels = []
    for text in data:
        for token in text.split():
            # punctuation is excluded from both splits (-1), but still needs a
            # label for alignment with tokens
            if token in (PUNCT, PUNCT_ALT):
                concept_split_labels.append(-1)
                continue
            if token not in surface_to_concept:
                raise ValueError(
                    f"Token {token!r} not found in this language's vocab.json map."
                )
            concept = surface_to_concept[token]
            if concept in singleton_concepts:
                concept_split_labels.append(2)
            elif concept in train_concepts:
                concept_split_labels.append(0)
            elif concept in test_concepts:
                concept_split_labels.append(1)
            else:
                raise ValueError(
                    f"Concept {concept!r} (token {token!r}) not found in either the "
                    "train or test concept split."
                )
    return np.array(concept_split_labels)

# probe input types: stored per-layer representations (extracted by
# create_probing_dataset.py into <rep dir prefix>_<layer>/ shard dirs; query /
# key / value: attention query / key / value vectors) or token_emb, input
# embeddings read on the fly from the weights (load_token_emb_inputs)
STORED_INPUT_TYPES = ["hidden", "query", "key", "value"]
REP_DIR_PREFIX = {"hidden": "layer", "query": "query", "key": "key", "value": "value"}
INPUT_TYPES = STORED_INPUT_TYPES + ["token_emb"]


def built_flag_name(input_type: str) -> str:
    """Flag file marking a stored input type's representations as built
    (hidden states keep the original built.flag)."""
    return "built.flag" if input_type == "hidden" else f"built_{input_type}.flag"


def get_probe_sequences(
    data_path: str,
    seed: int = 42,
    total_num_seq: int = 100,
    train_test_split: float = 0.8,
    num_test_seq: int = None,
) -> tuple[list[str], list[str]]:
    set_all_seeds(seed)
    sequences = []
    with open(data_path, 'r') as f:
        for line in f:
            sequences.append(json.loads(line)["text"])
    orig_indices = list(range(len(sequences)))
    random.shuffle(orig_indices)
    if num_test_seq is not None:
        split_idx = int(min(total_num_seq, len(orig_indices)) * train_test_split)
        test_indices = orig_indices[split_idx:split_idx + num_test_seq]
        if len(test_indices) < num_test_seq:
            raise ValueError(f"{data_path} has only {len(test_indices)} lines left for a {num_test_seq}-line test split")
    else:
        if total_num_seq < len(orig_indices):
            orig_indices = orig_indices[:total_num_seq]
        split_idx = int(len(orig_indices) * train_test_split)
        test_indices = orig_indices[split_idx:]
    train_data = [sequences[i] for i in orig_indices[:split_idx]]
    test_data = [sequences[i] for i in test_indices]
    return train_data, test_data


def first_sentence_mask(data: list[str]) -> np.ndarray:
    mask = []
    for text in data:
        first = True
        for token in text.split():
            mask.append(first)
            if token in (PUNCT, PUNCT_ALT):
                first = False
    return np.array(mask)


def load_split_meta(label_root: str) -> dict:
    """Line-selection arguments a probing dataset was built with (split_meta.json in its
    labels dir, <labels>/<eval_i>); datasets built before it was written used the defaults."""
    path = os.path.join(label_root, "split_meta.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"total_num_seq": 100, "train_test_split": 0.8, "num_test_seq": None}


def get_labels_dir(dataset_dir: str, split: str) -> str:
    """Labels for a checkpoint probing dataset dir (<...>/checkpoint-N/eval_i)
    live under the model dir, shared by all checkpoints: <...>/labels/eval_i/<split>."""
    subset = os.path.basename(dataset_dir)
    return os.path.join(os.path.dirname(os.path.dirname(dataset_dir)), "labels", subset, split)


def load_token_emb_inputs(
    model_path: str,
    data_path: str,
    split: str,
    labels_dir: str,
    data_seed: int = 42,
) -> np.ndarray:
    meta = load_split_meta(os.path.dirname(labels_dir))
    train_data, test_data = get_probe_sequences(
        data_path, seed=data_seed, total_num_seq=meta["total_num_seq"],
        train_test_split=meta["train_test_split"], num_test_seq=meta["num_test_seq"],
    )
    lines = train_data if split == "train" else test_data

    saved_labels = np.load(os.path.join(labels_dir, "pos.npy"))
    rebuilt_labels, _ = get_pos_labels(lines)
    if not np.array_equal(rebuilt_labels, saved_labels):
        raise ValueError(
            f"Probing lines rebuilt from {data_path} (data_seed={data_seed}) don't match "
            f"the saved labels in {labels_dir}; was the dataset built with a different seed?"
        )

    tokenizer = load_tokenizer(model_path)
    model = AutoModel.from_pretrained(model_path, dtype=torch.float32)
    weights = model.get_input_embeddings().weight
    indices = torch.tensor([i for line in lines for i in tokenizer.encode(line)])
    with torch.no_grad():
        inputs = weights[indices].numpy()
    assert inputs.shape[0] == saved_labels.shape[0]
    return inputs


class ProbingDataset():
    def __init__(self, inputs, labels):
        self.inputs = inputs
        self.labels = labels

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return {
            'input': self.inputs[idx],
            'label': self.labels[idx],
        }

def load_probing_dataset_split(
    dataset_dir: str,
    layer: int,
    split: str = "train",
    seed: int = 42,
    num_samples: int = None,
    random_control: bool = False,
    cross_lang: bool = False,
    inputs: np.ndarray = None,
    input_type: str = "hidden",
    exclude_first_sentence: bool = False,
) -> ProbingDataset:
    """
    random_control: use the random control labels (pos_control.npy: each token
        type gets a fixed random POS) instead of the real POS labels, without
        the concept split.
    inputs: per-token probe inputs for the whole split, in label order (e.g.
        from load_token_emb_inputs); when None, read the stored
        representations of `layer` for `input_type` (one of STORED_INPUT_TYPES)
        from dataset_dir.
    exclude_first_sentence: drop tokens in the first sentence of each packed
        line (needs pos_first_sentence.npy, written by build_labels).
    """
    if inputs is None:
        input_files = []
        layer_dir = os.path.join(dataset_dir, split, f"{REP_DIR_PREFIX[input_type]}_{layer}")
        for file in os.listdir(layer_dir):
            if file.endswith(".npy"):
                input_files.append(os.path.join(layer_dir, file))
        input_files = sorted(input_files, key=lambda x: int(x.split("_")[-1].split(".")[0]))

        inputs = []
        for file in input_files:
            shard_inputs = np.load(file, mmap_mode='r')
            inputs.append(shard_inputs)
        inputs = np.concatenate(inputs, axis=0)

    labels_dir = get_labels_dir(dataset_dir, split)
    labels = np.load(os.path.join(labels_dir, "pos_control.npy" if random_control else "pos.npy"))

    assert inputs.shape[0] == labels.shape[0], f"Number of inputs ({inputs.shape[0]}) and labels ({labels.shape[0]}) do not match."

    # Probes other than the random-label control use a concept split
    # Single-concept POS categories (2) can't be held out, so
    # they are always kept for train, and for test only when it is a
    # cross-lang test set (cross_lang=True).
    # Punctuation (-1) is in neither split.
    keep = np.ones(labels.shape[0], dtype=bool)
    if not random_control:
        concept_split_path = os.path.join(labels_dir, "pos_concept_split.npy")
        concept_split_labels = np.load(concept_split_path)
        assert concept_split_labels.shape[0] == labels.shape[0], "Number of concept split labels does not match number of labels."
        if split == "train":
            keep = np.isin(concept_split_labels, [0, 2])
        else:
            keep = np.isin(concept_split_labels, [1, 2] if cross_lang else [1])
    if exclude_first_sentence:
        first_path = os.path.join(labels_dir, "pos_first_sentence.npy")
        if not os.path.exists(first_path):
            raise FileNotFoundError(
                f"{first_path} is missing; rerun create_probing_dataset.py on this output dir to add it "
                "(labels only, the stored representations are kept)"
            )
        first = np.load(first_path)
        assert first.shape[0] == labels.shape[0], "Number of first-sentence flags does not match number of labels."
        keep &= ~first
    labels = labels[keep]
    inputs = inputs[keep]

    if num_samples is not None and num_samples < inputs.shape[0]:
        set_all_seeds(seed)
        indices = np.random.choice(inputs.shape[0], num_samples, replace=False)
        inputs = inputs[indices]
        labels = labels[indices]

    return ProbingDataset(inputs, labels)


class DatasetBuilder():
    def __init__(
        self,
        data_path: str,
        save_dir: str,
        shard_num_seq: int = 100,
        total_num_seq: int = 100,
        seed: int = 42,
        train_test_split: float = 0.8,
        num_test_seq: int = None,
    ):
        self.data_path = data_path
        self.shard_num_seq = shard_num_seq
        self.seed = seed
        self.train_test_split = train_test_split
        
        prefix = os.path.basename(self.data_path).split(".")[0]
        # save representations to checkpoint probing dataset directory
        # e.g. <probing_dir>/<model_name>/<checkpoint_dir>/<probing_dataset>/
        self.checkpoint_rep_dir = os.path.join(save_dir, prefix)
        os.makedirs(self.checkpoint_rep_dir, exist_ok=True)
        # save labels to model probing dataset directory
        # e.g. <probing_dir>/<model_name>/labels/<probing_dataset>
        self.label_dir = os.path.join(os.path.dirname(os.path.dirname(self.checkpoint_rep_dir)), "labels", prefix)
        os.makedirs(self.label_dir, exist_ok=True)

        # the line selection is fixed per output dir: stored representations and labels must match it
        meta = {"total_num_seq": total_num_seq, "train_test_split": train_test_split, "num_test_seq": num_test_seq}
        meta_path = os.path.join(self.label_dir, "split_meta.json")
        if os.path.exists(meta_path) or os.path.exists(os.path.join(self.label_dir, "test")):
            saved = load_split_meta(self.label_dir)
            if saved != meta:
                raise ValueError(
                    f"{self.label_dir} was built with {saved}, not {meta}; use a separate --output_dir"
                )

        self.train_data, self.test_data = get_probe_sequences(
            self.data_path,
            seed=self.seed,
            total_num_seq=total_num_seq,
            train_test_split=self.train_test_split,
            num_test_seq=num_test_seq,
        )
        # record the selection only once it succeeded, so a failed run (e.g. too few
        # eval lines) doesn't pin this output dir to settings it was never built with
        with open(meta_path, "w") as f:
            json.dump(meta, f)

        os.makedirs(f"{self.checkpoint_rep_dir}/train", exist_ok=True)
        os.makedirs(f"{self.checkpoint_rep_dir}/test", exist_ok=True)
        os.makedirs(f"{self.label_dir}/train", exist_ok=True)
        os.makedirs(f"{self.label_dir}/test", exist_ok=True)

    def build_dataset(
        self,
        model_path: str,
        lang_id: int = 0,
        layers: Union[list[int], int] = None,
        input_types: list[str] = ("hidden",),
    ):
        """Build the stored representations of `input_types` and the POS labels
        (each skipped if already built)."""
        to_build = []
        for input_type in input_types:
            if not os.path.exists(f"{self.checkpoint_rep_dir}/{built_flag_name(input_type)}"):
                to_build.append(input_type)
            else:
                log.info(f"{input_type} representations already built at {self.checkpoint_rep_dir}, skipping representation generation.")
        if to_build:
            self.build_representations(
                model_path=model_path,
                layers=layers,
                input_types=to_build,
            )
        log.info(f"Representations saved at {self.checkpoint_rep_dir}")
        label_files = ["pos.npy", "pos_concept_split.npy", "pos_first_sentence.npy"]
        if not all(os.path.exists(f"{self.label_dir}/{split}/{fname}") for split in ("train", "test") for fname in label_files):
            self.build_labels(lang_id=lang_id)
        else:
            log.info("POS labels already exist, skipping label generation.")

    def build_representations(
        self,
        model_path: str,
        layers: Union[list[int], int] = None,
        input_types: list[str] = ("hidden",),
    ):
        """Extract and shard per-layer representations of each of `input_types`:
        "hidden" (hidden states, into layer_<L>/), "query" / "key" / "value"
        (attention query / key / value vectors, into query_<L>/ etc.; all taken
        from one forward pass)."""
        for input_type in input_types:
            if input_type not in STORED_INPUT_TYPES:
                raise ValueError(f"Can't build stored representations for input type {input_type!r}")
        if layers is None:
            # read model config to get number of layers
            with open(os.path.join(model_path, "config.json"), 'r') as f:
                model_config = json.load(f)
            num_layers = model_config.get("n_layer")
            layers = list(range(1, num_layers+1))
        elif isinstance(layers, int):
            layers = [layers]
        projections = [t for t in input_types if t in ATTN_PROJECTIONS]
        rep_names = [f"{REP_DIR_PREFIX[t]}_{layer}" for t in input_types for layer in layers]

        def _line_reps(line, extractor):
            reps = {}
            if "hidden" in input_types:
                reps.update(extractor.extract_hidden_states(line, layers=layers))
            if projections:
                reps.update(extractor.extract_attn_projections(line, components=projections, layers=layers))
            return reps

        extractor = HiddenRepExtractor.from_pretrained(model_path)
        for split, data in (("train", self.train_data), ("test", self.test_data)):
            batches = [data[i:i + self.shard_num_seq] for i in range(0, len(data), self.shard_num_seq)]
            for name in rep_names:
                os.makedirs(f"{self.checkpoint_rep_dir}/{split}/{name}", exist_ok=True)
            for i, batch in enumerate(batches):
                line_reps = [_line_reps(line, extractor) for line in batch]
                for name in rep_names:
                    np.save(f"{self.checkpoint_rep_dir}/{split}/{name}/shard_{i}.npy",
                            np.concatenate([reps[name] for reps in line_reps], axis=0))
        # add empty flag files to indicate that representations have been built
        for input_type in input_types:
            open(f"{self.checkpoint_rep_dir}/{built_flag_name(input_type)}", 'a').close()

    def build_labels(self, lang_id: int):
        """POS labels (+ random control labels, concept split and first-sentence
        mask) for the train and test lines."""
        train_labels, train_labels_control = get_pos_labels(self.train_data)
        test_labels, test_labels_control = get_pos_labels(self.test_data)

        np.save(f"{self.label_dir}/train/pos.npy", train_labels)
        np.save(f"{self.label_dir}/train/pos_control.npy", train_labels_control)
        np.save(f"{self.label_dir}/test/pos.npy", test_labels)
        np.save(f"{self.label_dir}/test/pos_control.npy", test_labels_control)

        dataset_dir = os.path.dirname(self.data_path)
        lang_map = load_lang_map(dataset_dir, lang_id)
        for split, split_data in (("train", self.train_data), ("test", self.test_data)):
            concept_split_labels = get_pos_concept_split_metadata(split_data, lang_map)
            np.save(f"{self.label_dir}/{split}/pos_concept_split.npy", concept_split_labels)
            np.save(f"{self.label_dir}/{split}/pos_first_sentence.npy", first_sentence_mask(split_data))


def build_dataset(
    data_path: str,
    save_dir: str,
    model_path: str,
    lang_id: int = 0,
    layers: Union[list[int], int] = None,
    shard_num_seq: int = 100,
    seed: int = 42,
    train_test_split: float = 0.8,
):
    builder = DatasetBuilder(
        data_path=data_path,
        save_dir=save_dir,
        shard_num_seq=shard_num_seq,
        seed=seed,
        train_test_split=train_test_split,
    )
    builder.build_dataset(
        model_path=model_path,
        lang_id=lang_id,
        layers=layers,
    )


# to test the dataset building from command line
if __name__ == "__main__":
    fire.Fire(build_dataset)