# Vocab token constants (POS classes, punctuation) and token -> POS category mapping.

import re

from src.grammar import POS_PREFIX

TOKEN_CLASSES = list(POS_PREFIX.keys())
PUNCT = "<punct>"
PUNCT_ALT = "<PUNCT>"

_PREFIX_TO_POS = {prefix: pos for pos, prefix in POS_PREFIX.items()}
_VOCAB_TOKEN_RE = re.compile(r"^([A-Za-z]+)\d+[ab]?$")


def token_pos_category(token: str) -> str:
    """Map a surface vocab token (e.g. "N23", "!ADJ4", "?Di1a") to its POS
    category (one of the POS_PREFIX keys in src.grammar), stripping the
    dataset-construction exclusive/shared prefix ("!" or "?") and the
    per-concept index (and optional a/b compound suffix).
    """
    if token in (PUNCT, PUNCT_ALT):
        return "punct"
    stripped = token[1:] if token[0] in ("!", "?") else token
    match = _VOCAB_TOKEN_RE.match(stripped)
    if match is None or match.group(1) not in _PREFIX_TO_POS:
        raise ValueError(f"Could not determine POS category for token: {token!r}")
    return _PREFIX_TO_POS[match.group(1)]
