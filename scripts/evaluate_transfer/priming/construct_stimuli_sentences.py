"""
Samples latent stimuli trees once per grammar, then constructs linearized,
vocabulary-mapped structural priming stimuli for specific trained language
pairs.

Pipeline
--------
1. sample_active_passive / sample_adj_relclause — sample latent stimuli trees
   for a grammar (language-pair independent — depends only on grammar_name),
   save to active_passive_trees.jsonl / adj_relclause_trees.jsonl
2. construct_active_passive_sentences / construct_adj_relclause_sentences —
   load the cached trees, linearize each once per language, then map through
   that language pair's vocab.json mapping.
"""

import json
import os

import fire
import pandas as pd

from src.grammar import DATASET_SEED, CFGParams, Grammar, TreeNode, linearize, make_vocab
from src.tasks.priming.sample_stimuli_sentences import (
    load_active_passive_stimuli_from_file,
    load_adj_relclause_stimuli_from_file,
    sample_active_passive_stimuli_to_file,
    sample_adj_relclause_stimuli_to_file,
)
from src.utils import GRAMMAR_DIR, DATASET_DIR, PRIMING_DIR, get_logger
from src.vocabulary import PUNCT

log = get_logger(__name__)



def _exp_name(language_0: str, language_1: str, proportion_shared: float, share_singleton_pos: bool) -> str:
    name = f"lang_0={language_0}+lang_1={language_1}+prop_shared={proportion_shared}"
    if share_singleton_pos:
        name += "+share_singleton_pos=True"
    return name


def _load_grammar_from_trees(grammar_name: str, grammars_dir: str = GRAMMAR_DIR) -> Grammar:
    """Read the grammar (language-pair independent) from trees.jsonl's metadata header."""
    path = os.path.join(grammars_dir, grammar_name, "trees.jsonl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found — run scripts/pcfg_generation/sample_trees.py for {grammar_name!r} first."
        )
    with open(path) as f:
        meta = json.loads(f.readline())
    if meta.get("type") != "metadata":
        raise ValueError(
            f"trees.jsonl for {grammar_name!r} is missing a metadata header. "
            "Re-run sample_trees.py to regenerate it."
        )
    return Grammar.from_dict(meta["grammar"])


def _load_language_grammar(
    grammar_name: str, language: str, grammars_dir: str = GRAMMAR_DIR
) -> tuple[Grammar, CFGParams]:
    """Load a language's (Grammar, CFGParams) from grammar_{language}.json"""
    path = os.path.join(grammars_dir, grammar_name, f"grammar_{language}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"{path} not found — run scripts/pcfg_generation/generate_language_samples.py "
            f"for {language!r} first."
        )
    with open(path) as f:
        data = json.load(f)
    grammar = Grammar.from_dict(data["grammar"])
    params = CFGParams.from_dict({**data["params"], "vocab": {}})
    params.vocab = make_vocab(grammar)
    return grammar, params


def _load_vocab_mapping(
    grammar_name: str,
    language_0: str,
    language_1: str,
    proportion_shared: float,
    share_singleton_pos: bool,
    datasets_dir: str = DATASET_DIR,
) -> tuple[dict[str, str], dict[str, str]]:
    exp_name = _exp_name(language_0, language_1, proportion_shared, share_singleton_pos)
    vocab_path = os.path.join(datasets_dir, grammar_name, exp_name, "vocab.json")
    if not os.path.exists(vocab_path):
        raise FileNotFoundError(
            f"{vocab_path} not found"
        )
    with open(vocab_path) as f:
        data = json.load(f)
    return data["map_0"], data["map_1"]


def _linearize_and_map(tree: TreeNode, params: CFGParams, vocab_map: dict[str, str]) -> str:
    unmapped_tokens = linearize(tree, params).split()
    missing = [t for t in unmapped_tokens if t not in vocab_map]
    if missing:
        raise KeyError(
            f"Token(s) {missing} have no entry in vocab.json."
        )
    return " ".join([vocab_map[t] for t in unmapped_tokens] + [PUNCT])


def sample_active_passive(
    grammar_name: str,
    train_frac: float = 0.5,
    include_agent: bool = True,
    seed: int = DATASET_SEED,
    n: int | None = None,
    grammars_dir: str = GRAMMAR_DIR,
    output_dir: str = PRIMING_DIR,
) -> str:
    """Sample active/passive latent stimuli trees once for a grammar
    (language-pair independent) and cache them to disk.

    Saves active_passive_trees.jsonl under output_dir/<grammar_name>/. n
    caps the number of stimuli sampled per split (default: the max possible).
    """
    grammar = _load_grammar_from_trees(grammar_name, grammars_dir)
    path = os.path.join(output_dir, grammar_name, "active_passive_trees.jsonl")
    sample_active_passive_stimuli_to_file(
        grammar, path, train_frac=train_frac, include_agent=include_agent, seed=seed, n=n
    )
    log.info(f"Saved active/passive stimuli trees to {path}")
    return path


def construct_active_passive_sentences(
    grammar_name: str,
    language_0: str,
    language_1: str,
    proportion_shared: float | list[float] = [0.0, 0.1, 0.5, 0.8, 1.0],
    share_singleton_pos: bool = False,
    grammars_dir: str = GRAMMAR_DIR,
    datasets_dir: str = DATASET_DIR,
    output_dir: str = PRIMING_DIR,
) -> list[str]:
    """Linearize cached active/passive stimuli trees into both languages of a
    trained pair

    Requires sample_active_passive to have been run first for grammar_name.
    Saves active_passive.csv under
    output_dir/<grammar_name>/<lang_0=...+lang_1=...+prop_shared=...>/ for
    each value in proportion_shared.
    """
    if isinstance(proportion_shared, (float, int)):
        proportion_shared = [proportion_shared]

    _, params_0 = _load_language_grammar(grammar_name, language_0, grammars_dir)
    _, params_1 = _load_language_grammar(grammar_name, language_1, grammars_dir)

    trees_path = os.path.join(output_dir, grammar_name, "active_passive_trees.jsonl")
    if not os.path.exists(trees_path):
        raise FileNotFoundError(
            f"{trees_path} not found — run sample_active_passive for {grammar_name!r} first."
        )
    stimuli = load_active_passive_stimuli_from_file(trees_path)

    output_paths = []
    for p in proportion_shared:
        map_0, map_1 = _load_vocab_mapping(
            grammar_name, language_0, language_1, p, share_singleton_pos, datasets_dir
        )

        rows = []
        for split, items in stimuli.items():
            for item in items:
                rows.append({
                    "split": split,
                    "verb_idx": item.verb_idx,
                    "agent_idx": item.agent_idx,
                    "patient_idx": item.patient_idx,
                    "agent_det_idx": item.agent_det_idx,
                    "patient_det_idx": item.patient_det_idx,
                    "t_idx": item.t_idx,
                    "active_text_0": _linearize_and_map(item.active_tree, params_0, map_0),
                    "active_text_1": _linearize_and_map(item.active_tree, params_1, map_1),
                    "passive_text_0": _linearize_and_map(item.passive_tree, params_0, map_0),
                    "passive_text_1": _linearize_and_map(item.passive_tree, params_1, map_1),
                })
        df = pd.DataFrame(rows)
        log.info(
            f"prop_shared={p}: constructed {len(df)} active/passive stimuli "
            f"({df['split'].value_counts().to_dict()})"
        )
        print(df.head())

        exp_dir = os.path.join(output_dir, grammar_name, _exp_name(language_0, language_1, p, share_singleton_pos))
        os.makedirs(exp_dir, exist_ok=True)
        output_path = os.path.join(exp_dir, "active_passive.csv")
        df.to_csv(output_path, index=False)
        log.info(f"Saved active/passive stimuli to {output_path}")
        output_paths.append(output_path)
    return output_paths


def sample_adj_relclause(
    grammar_name: str,
    train_frac: float = 0.5,
    seed: int = DATASET_SEED,
    n: int | None = None,
    grammars_dir: str = GRAMMAR_DIR,
    output_dir: str = PRIMING_DIR,
) -> str:
    """Sample adjective/relative-clause latent stimuli trees once for a
    grammar (language-pair independent) and cache them to disk.

    Saves adj_relclause_trees.jsonl under output_dir/<grammar_name>/. n
    caps the number of stimuli sampled per split (default: the max possible).
    """
    grammar = _load_grammar_from_trees(grammar_name, grammars_dir)
    path = os.path.join(output_dir, grammar_name, "adj_relclause_trees.jsonl")
    sample_adj_relclause_stimuli_to_file(grammar, path, train_frac=train_frac, seed=seed, n=n)
    log.info(f"Saved adj/relclause stimuli trees to {path}")
    return path


def construct_adj_relclause_sentences(
    grammar_name: str,
    language_0: str,
    language_1: str,
    proportion_shared: float | list[float] = [0.0, 0.1, 0.5, 0.8, 1.0],
    share_singleton_pos: bool = False,
    grammars_dir: str = GRAMMAR_DIR,
    datasets_dir: str = DATASET_DIR,
    output_dir: str = PRIMING_DIR,
) -> list[str]:
    """Linearize cached adjective/relative-clause stimuli trees into both
    languages of a trained pair, mapped through each proportion_shared
    setting's fixed vocab.

    Requires sample_adj_relclause to have been run first for grammar_name.
    Saves adj_relclause.csv under
    output_dir/<grammar_name>/<lang_0=...+lang_1=...+prop_shared=...>/ for
    each value in proportion_shared.
    """
    if isinstance(proportion_shared, (float, int)):
        proportion_shared = [proportion_shared]

    _, params_0 = _load_language_grammar(grammar_name, language_0, grammars_dir)
    _, params_1 = _load_language_grammar(grammar_name, language_1, grammars_dir)

    trees_path = os.path.join(output_dir, grammar_name, "adj_relclause_trees.jsonl")
    if not os.path.exists(trees_path):
        raise FileNotFoundError(
            f"{trees_path} not found — run sample_adj_relclause for {grammar_name!r} first."
        )
    stimuli = load_adj_relclause_stimuli_from_file(trees_path)

    output_paths = []
    for p in proportion_shared:
        map_0, map_1 = _load_vocab_mapping(
            grammar_name, language_0, language_1, p, share_singleton_pos, datasets_dir
        )

        rows = []
        for split, items in stimuli.items():
            for item in items:
                rows.append({
                    "split": split,
                    "pron_idx": item.pron_idx,
                    "noun_idx": item.noun_idx,
                    "adj_idx": item.adj_idx,
                    "det_def_idx": item.det_def_idx,
                    "t_idx": item.t_idx,
                    "adj_text_0": _linearize_and_map(item.adj_tree, params_0, map_0),
                    "adj_text_1": _linearize_and_map(item.adj_tree, params_1, map_1),
                    "relclause_text_0": _linearize_and_map(item.relclause_tree, params_0, map_0),
                    "relclause_text_1": _linearize_and_map(item.relclause_tree, params_1, map_1),
                })
        df = pd.DataFrame(rows)
        log.info(
            f"prop_shared={p}: constructed {len(df)} adj/relclause stimuli "
            f"({df['split'].value_counts().to_dict()})"
        )
        print(df.head())

        exp_dir = os.path.join(output_dir, grammar_name, _exp_name(language_0, language_1, p, share_singleton_pos))
        os.makedirs(exp_dir, exist_ok=True)
        output_path = os.path.join(exp_dir, "adj_relclause.csv")
        df.to_csv(output_path, index=False)
        log.info(f"Saved adj/relclause stimuli to {output_path}")
        output_paths.append(output_path)
    return output_paths


def construct_all(
    grammar_name: str,
    language_0: str,
    language_1: str,
    proportion_shared: float | list[float] = [0.0, 0.1, 0.5, 0.8, 1.0],
    share_singleton_pos: bool = False,
    train_frac: float = 0.5,
    include_agent: bool = True,
    seed: int = DATASET_SEED,
    n: int | None = None,
    grammars_dir: str = GRAMMAR_DIR,
    datasets_dir: str = DATASET_DIR,
    output_dir: str = PRIMING_DIR,
) -> list[str]:
    """Run the full priming-stimuli pipeline for a language pair in sequence:
    sample the active/passive and adj/relclause latent stimuli trees for the
    grammar (language-pair independent), then linearize and vocab-map them
    into both languages for each proportion_shared setting.
    """
    sample_active_passive(
        grammar_name,
        train_frac=train_frac,
        include_agent=include_agent,
        seed=seed,
        n=n,
        grammars_dir=grammars_dir,
        output_dir=output_dir,
    )
    sample_adj_relclause(
        grammar_name,
        train_frac=train_frac,
        seed=seed,
        n=n,
        grammars_dir=grammars_dir,
        output_dir=output_dir,
    )

    output_paths = construct_active_passive_sentences(
        grammar_name,
        language_0,
        language_1,
        proportion_shared=proportion_shared,
        share_singleton_pos=share_singleton_pos,
        grammars_dir=grammars_dir,
        datasets_dir=datasets_dir,
        output_dir=output_dir,
    )
    output_paths += construct_adj_relclause_sentences(
        grammar_name,
        language_0,
        language_1,
        proportion_shared=proportion_shared,
        share_singleton_pos=share_singleton_pos,
        grammars_dir=grammars_dir,
        datasets_dir=datasets_dir,
        output_dir=output_dir,
    )
    return output_paths


if __name__ == "__main__":
    fire.Fire({
        "sample_active_passive": sample_active_passive,
        "sample_adj_relclause": sample_adj_relclause,
        "active_passive": construct_active_passive_sentences,
        "adj_relclause": construct_adj_relclause_sentences,
        "all": construct_all,
    })
