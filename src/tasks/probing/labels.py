import hashlib
import numpy as np

from src.vocabulary import TOKEN_CLASSES, token_pos_category

POS_CATEGORIES = TOKEN_CLASSES + ["punct"]


def _deterministic_token_seed(token: str) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16) % (2**32)


def get_pos_labels(
    data: list[str],
    pos_categories: list[str] = POS_CATEGORIES,
) -> tuple[np.array, np.array]:
    """
    Generate POS tags for each token in the dataset from the token's own
    surface form (POS prefix + per-concept index, e.g. "N23", "!ADJ4").
    Deterministic tags (not based on parser outputs).

    Args:
        data (list[str]): List of text sequences.

    Returns:
        list[int]: List of POS tag indices corresponding to each token in the dataset.
    """
    pos_to_id = {pos: i for i, pos in enumerate(pos_categories)}

    # control labels: each token type gets a fixed random POS tag, derived
    # from a deterministic hash of the token itself so the mapping is stable
    # across runs regardless of which tokens appear in `data`
    token_to_control: dict[str, str] = {}

    pos_labels = []
    control_labels = []
    for text in data:
        for token in text.split():
            pos = token_pos_category(token)
            pos_labels.append(pos_to_id[pos])
            if token not in token_to_control:
                rng = np.random.default_rng(_deterministic_token_seed(token))
                token_to_control[token] = rng.choice(pos_categories)
            control_labels.append(pos_to_id[token_to_control[token]])
    assert sum(len(text.split()) for text in data) == len(pos_labels), "Number of tokens in data does not match number of POS labels."
    assert len(pos_labels) == len(control_labels), "POS labels and control labels must have the same length."
    return np.array(pos_labels), np.array(control_labels)
