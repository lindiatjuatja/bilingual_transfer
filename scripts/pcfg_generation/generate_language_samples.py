"""
Linearize the trees in DATA_DIR/grammars/<grammar>/trees.jsonl (from sample_trees.py)
for one language, saving to the same dir:
  samples_{label}.jsonl  — linearized text + tree data
  grammar_{label}.json   — PCFG grammar string + word order params
"""

import configparser
import json
import logging
import os

import fire

from src.grammar import (
    CFGParams,
    Grammar,
    grammar_to_pcfg_string,
    linearize,
    make_vocab,
    tree_from_dict,
)
from src.utils import GRAMMAR_DIR, get_logger

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)

log = get_logger(__name__)



def _load_grammar_from_trees(grammar_name: str, trees_dir: str = GRAMMAR_DIR) -> tuple[Grammar, dict]:
    """Read grammar params from the metadata header of trees.jsonl."""
    path = os.path.join(trees_dir, grammar_name, "trees.jsonl")
    with open(path) as f:
        meta = json.loads(f.readline())
    if meta.get("type") != "metadata":
        raise ValueError(
            f"trees.jsonl for {grammar_name!r} is missing a metadata header. "
            "Re-run sample_trees.py to regenerate it."
        )
    grammar_dict = meta["grammar"]
    return Grammar.from_dict(grammar_dict), grammar_dict


def _parse_language_config_file(config_file: str, grammar: Grammar) -> tuple[str, CFGParams]:
    """Parse a standalone [language] config into (label, CFGParams), building vocab on the fly."""
    config = configparser.ConfigParser()
    config.read(config_file)
    if "language" not in config:
        raise ValueError(f"{config_file!r} must have a [language] section.")
    sec = config["language"]
    label = sec.get("label")
    if label is None:
        raise ValueError("The [language] section must have a 'label' field.")
    vocab = make_vocab(grammar)
    params = CFGParams(
        sv_order=sec.getboolean("sv_order", fallback=True),
        vo_order=sec.getboolean("vo_order", fallback=True),
        prep_initial=sec.getboolean("prep_initial", fallback=True),
        adj_before_noun=sec.getboolean("adj_before_noun", fallback=True),
        dem_before_noun=sec.getboolean("dem_before_noun", fallback=True),
        pro_drop=sec.getboolean("pro_drop", fallback=grammar.pro_drop),
        proper_with_det=sec.getboolean("proper_with_det", fallback=grammar.proper_with_det),
        v_to_t=sec.getboolean("v_to_t", fallback=False),
        rel_before_noun=sec.getboolean("rel_before_noun", fallback=True),
        vocab=vocab,
    )
    return label, params


def _generate_language_samples(
    grammar_name: str,
    language: str,
    params: CFGParams,
    grammar: Grammar,
    grammar_dict: dict,
    trees_dir: str = GRAMMAR_DIR,
    output_dir: str = GRAMMAR_DIR,
) -> None:
    """Linearize saved trees for one language; save samples_{language}.jsonl and grammar_{language}.json."""
    trees_path = os.path.join(trees_dir, grammar_name, "trees.jsonl")
    if not os.path.exists(trees_path):
        raise FileNotFoundError(f"Trees file not found: {trees_path}")

    samples_dir = os.path.join(output_dir, grammar_name)
    os.makedirs(samples_dir, exist_ok=True)

    samples_path = os.path.join(samples_dir, f"samples_{language}.jsonl")
    n_samples = 0
    total_tokens = 0
    with open(trees_path) as fin, open(samples_path, "w") as fout:
        meta = json.loads(fin.readline())
        if meta.get("type") != "metadata":
            raise ValueError(
                f"trees.jsonl for {grammar_name!r} is missing a metadata header. "
                "Re-run sample_trees.py to regenerate it."
            )
        for line in fin:
            entry = json.loads(line)
            tree = tree_from_dict(entry["tree"])
            text = linearize(tree, params)
            length = len(text.split())
            total_tokens += length
            n_samples += 1
            fout.write(json.dumps({
                "text": text,
                "tree": entry["tree"],
                "depth": entry["depth"],
                "rng_seed": entry["rng_seed"],
                "length": length,
            }) + "\n")
    log.info(f"Language {language}: {n_samples} samples, {total_tokens} tokens → {samples_path}")

    # grammar_{label}.json — PCFG string + ordering params (no vocab, reconstructable from grammar + symbol)
    params_dict = params.to_dict()
    params_dict.pop("vocab", None)
    grammar_path = os.path.join(samples_dir, f"grammar_{language}.json")
    with open(grammar_path, "w") as f:
        json.dump({
            "type": "language_grammar",
            "name": grammar_name,
            "language": language,
            "grammar_string": grammar_to_pcfg_string(grammar, params),
            "params": params_dict,
            "grammar": grammar_dict,
        }, f, indent=2)
    log.info(f"Grammar saved to {grammar_path}")


def generate_language_samples(
    grammar_name: str,
    language_config: str,
    trees_dir: str = GRAMMAR_DIR,
    output_dir: str = GRAMMAR_DIR,
) -> None:
    """Linearize saved trees for one language; save samples and per-language grammar files."""
    grammar, grammar_dict = _load_grammar_from_trees(grammar_name, trees_dir=trees_dir)
    language, params = _parse_language_config_file(language_config, grammar)
    _generate_language_samples(
        grammar_name, language, params, grammar, grammar_dict,
        trees_dir=trees_dir, output_dir=output_dir,
    )


if __name__ == "__main__":
    fire.Fire(generate_language_samples)
