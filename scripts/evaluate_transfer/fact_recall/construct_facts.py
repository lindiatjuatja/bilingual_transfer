import configparser
import json
import os
import re
import pandas as pd
import random

import fire

from src.grammar import CFGParams, Grammar, TreeNode, linearize, make_vocab
from src.utils import DATASET_DIR, FACT_DIR, get_logger
from src.vocabulary import PUNCT

log = get_logger(__name__)

DATASET_SEED = int(os.getenv("DATASET_CONSTRUCTION_SEED", 42))

def LatentFactTree(propn_idx: int, adj_idx: int, cop_idx: int = 0, t_idx: int = 0) -> TreeNode:
    """<PropN> <T> <COP> <ADJ> latent tree, e.g. "Alice is tall".
    """
    propn = TreeNode("PROPN", pos="PROPN", concept_idx=propn_idx)
    np_subj = TreeNode("NP_SUBJ", [(propn, "head")])
    cop = TreeNode("COP", pos="COP", concept_idx=cop_idx)
    adjp = TreeNode("AdjP", [(TreeNode("ADJ", pos="ADJ", concept_idx=adj_idx), "head")])
    predp = TreeNode("PredP", [(cop, "cop"), (adjp, "pred")])
    t = TreeNode("T", pos="T", concept_idx=t_idx)
    tbar = TreeNode("TBAR", [(t, "head"), (predp, "comp")])
    tp = TreeNode("TP", [(np_subj, "spec"), (tbar, "head")])
    cp_matrix = TreeNode("CP_matrix", [(tp, "head")])
    return TreeNode("S", [(cp_matrix, "head")])


def _parse_language_config(language_config: str, grammar: Grammar) -> tuple[str, CFGParams]:
    """Parse a [language] config into (label, CFGParams), building vocab on the fly."""
    config = configparser.ConfigParser()
    config.read(language_config)
    if "language" not in config:
        raise ValueError(f"{language_config!r} must have a [language] section.")
    sec = config["language"]
    label = sec.get("label")
    if label is None:
        raise ValueError("The [language] section must have a 'label' field.")
    params = CFGParams(
        sv_order=sec.getboolean("sv_order", fallback=True),
        vo_order=sec.getboolean("vo_order", fallback=True),
        prep_initial=sec.getboolean("prep_initial", fallback=True),
        adj_before_noun=sec.getboolean("adj_before_noun", fallback=True),
        dem_before_noun=sec.getboolean("dem_before_noun", fallback=True),
        pro_drop=sec.getboolean("pro_drop", fallback=grammar.pro_drop),
        proper_with_det=sec.getboolean("proper_with_det", fallback=grammar.proper_with_det),
        v_to_t=sec.getboolean("v_to_t", fallback=False),
        vocab=make_vocab(grammar),
    )
    return label, params


def _split_prompt_and_target(
    unmapped_text: str, propn_idx: int, adj_idx: int, vocab_map: dict
) -> tuple[str, str, str]:
    """
    Split a linearized (unmapped) fact string into (prompt, target surface, target type).
    """
    adj_pat = re.compile(rf"^ADJ{adj_idx + 1}[ab]?$")
    propn_pat = re.compile(rf"^PROPN{propn_idx + 1}[ab]?$")
    unmapped_tokens = unmapped_text.split()
    adj_span = [i for i, t in enumerate(unmapped_tokens) if adj_pat.match(t)]
    propn_span = [i for i, t in enumerate(unmapped_tokens) if propn_pat.match(t)]
    assert adj_span, f"Could not locate ADJ{adj_idx + 1} in linearized fact: {unmapped_text!r}"
    assert propn_span, f"Could not locate PROPN{propn_idx + 1} in linearized fact: {unmapped_text!r}"

    if propn_span[0] > adj_span[0]:
        target_span, target_type = propn_span, "PROPN"
    else:
        target_span, target_type = adj_span, "ADJ"

    prompt = " ".join(vocab_map[t] for t in unmapped_tokens[:target_span[0]])
    target_surface = " ".join(vocab_map[t] for t in unmapped_tokens[target_span[0]:target_span[-1] + 1])
    return prompt, target_surface, target_type


def construct_facts(
    grammar_type_config: str,
    lang_0_config: str,
    lang_1_config: str,
    prop_shared: float|list[int] = [0.0, 0.1, 0.5, 0.8, 1.0],
    share_singleton_pos: bool = False,
    n_per_group: int = 100,
):
    """Builds facts.csv for each prop_shared, for both the original and the swapped
    (swap_fact_splits=True) split assignment.

    The prompt/target of a fact depends on word order: subject-before-verb
    (sv_order=True) languages predict the Adj from the PropN, others predict
    the PropN from the Adj. Concept groups are assigned to splits per
    combination of L0 / L1 order so that each tested target also appears as a
    target (with a different context) in the parallel facts.

    swap_fact_splits mirrors the concept-group assignment (group a <-> b,
    c <-> d), i.e. train_0_only becomes train_1_only, what was
    train_1_test_0 becomes train_0_test_1, etc. 
    Having both variants makes the 0 -> 1 and 1 -> 0 generalization comparison fair,
    since the concept groups themselves are no longer tied to a direction.
    The swapped facts land in a separate +swap_fact_splits=True experiment dir.
    """
    config = configparser.ConfigParser()
    config.read(grammar_type_config)
    grammar_config = config["grammar"]
    grammar_name = grammar_config.get("grammar_name")

    grammar = Grammar.from_config_section(grammar_config)
    assert grammar.n_propns >= n_per_group * 4, f"Grammar does not contain enough PropNs (expected {n_per_group*4}, grammar contains {grammar.n_propns})"
    assert grammar.n_adjs >= n_per_group * 4, f"Grammar does not contain enough Adjs (expected {n_per_group*4}, grammar contains {grammar.n_adjs})"

    random.seed(DATASET_SEED)
    propn_indices = random.sample([i for i in range(grammar.n_propns)], k=n_per_group*4)
    adj_indices = random.sample([i for i in range(grammar.n_adjs)], k=n_per_group*4)

    if isinstance(prop_shared, float):
        prop_shared = [prop_shared]
    for p in prop_shared:
        lang_0, lang_0_params = _parse_language_config(lang_0_config, grammar)
        lang_0_sv_order = lang_0_params.sv_order
        lang_1, lang_1_params = _parse_language_config(lang_1_config, grammar)
        lang_1_sv_order = lang_1_params.sv_order
        singleton_suffix = "+share_singleton_pos=True" if share_singleton_pos else ""
        lm_exp_name = f"lang_0={lang_0}+lang_1={lang_1}+prop_shared={p}{singleton_suffix}"
        lm_dataset_dir = os.path.join(DATASET_DIR, grammar_name, lm_exp_name)
        with open(f"{lm_dataset_dir}/vocab.json") as f:
            vocab_map = json.load(f)
        map_0 = vocab_map["map_0"]
        map_1 = vocab_map["map_1"]

        for swap_fact_splits in (False, True):
            fact_exp_name = lm_exp_name + ("+swap_fact_splits=True" if swap_fact_splits else "")

            PropN_a = propn_indices[:n_per_group]
            PropN_b = propn_indices[n_per_group:2*n_per_group]
            PropN_c = propn_indices[2*n_per_group:3*n_per_group]
            PropN_d = propn_indices[3*n_per_group:]
        
            Adj_a = adj_indices[:n_per_group]
            Adj_b = adj_indices[n_per_group:2*n_per_group]
            Adj_c = adj_indices[2*n_per_group:3*n_per_group]
            Adj_d = adj_indices[3*n_per_group:]

            if swap_fact_splits:
                PropN_a, PropN_b, PropN_c, PropN_d = PropN_b, PropN_a, PropN_d, PropN_c
                Adj_a, Adj_b, Adj_c, Adj_d = Adj_b, Adj_a, Adj_d, Adj_c

            if lang_0_sv_order and lang_1_sv_order:
                PropN_fill_0 = PropN_a
                PropN_fill_1 = PropN_b
                PropN_target_context_0 = PropN_c
                PropN_target_context_1 = PropN_d

                Adj_fill_0 = Adj_a
                Adj_fill_1 = Adj_b
                Adj_target_0 = Adj_c
                Adj_target_1 = Adj_d

                test_facts_0 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_context_0, Adj_target_0)]
                test_facts_1 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_context_1, Adj_target_1)]

                parallel_facts_0 = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_0, Adj_target_0)]
                parallel_facts_1 = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_1, Adj_target_1)]
                parallel_facts = parallel_facts_0 + parallel_facts_1
                train_0_only = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_0, Adj_fill_0)]
                train_1_only = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_1, Adj_fill_1)]
            elif lang_0_sv_order and not lang_1_sv_order:
                PropN_fill_0 = PropN_a
                PropN_fill_extra_0 = PropN_b
                PropN_target_context_0 = PropN_c
                PropN_target_1 = PropN_d

                Adj_fill_1 = Adj_a
                Adj_fill_extra_1 = Adj_b
                Adj_target_0 = Adj_c
                Adj_target_context_1 = Adj_d

                test_facts_0 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_context_0, Adj_target_0)]
                test_facts_1 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_1, Adj_target_context_1)]

                parallel_facts_0 = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_0, Adj_target_0)]
                parallel_facts_1 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_1, Adj_fill_1)]
                parallel_facts = parallel_facts_1 + parallel_facts_0
                train_0_only = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_0, Adj_fill_extra_1)]
                train_1_only = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_extra_0, Adj_fill_1)]
            elif not lang_0_sv_order and lang_1_sv_order:
                # Mirror of the case above (PropN <-> Adj roles swapped): L0 predicts
                # the PropN from the Adj, L1 predicts the Adj from the PropN.
                Adj_fill_0 = Adj_a
                Adj_fill_extra_1 = Adj_b
                Adj_target_context_0 = Adj_c
                Adj_target_1 = Adj_d

                PropN_fill_1 = PropN_a
                PropN_fill_extra_0 = PropN_b
                PropN_target_0 = PropN_c
                PropN_target_context_1 = PropN_d

                test_facts_0 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_0, Adj_target_context_0)]
                test_facts_1 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_context_1, Adj_target_1)]

                parallel_facts_0 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_0, Adj_fill_0)]
                parallel_facts_1 = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_1, Adj_target_1)]
                parallel_facts = parallel_facts_0 + parallel_facts_1
                train_0_only = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_extra_0, Adj_fill_0)]
                train_1_only = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_1, Adj_fill_extra_1)]
            else:
                # Mirror of the both-SV case (PropN <-> Adj roles swapped): both
                # languages predict the PropN from the Adj.
                Adj_fill_0 = Adj_a
                Adj_fill_1 = Adj_b
                Adj_target_context_0 = Adj_c
                Adj_target_context_1 = Adj_d

                PropN_fill_0 = PropN_a
                PropN_fill_1 = PropN_b
                PropN_target_0 = PropN_c
                PropN_target_1 = PropN_d

                test_facts_0 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_0, Adj_target_context_0)]
                test_facts_1 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_1, Adj_target_context_1)]

                parallel_facts_0 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_0, Adj_fill_0)]
                parallel_facts_1 = [(PropN, Adj) for PropN, Adj in zip(PropN_target_1, Adj_fill_1)]
                parallel_facts = parallel_facts_0 + parallel_facts_1
                train_0_only = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_0, Adj_fill_0)]
                train_1_only = [(PropN, Adj) for PropN, Adj in zip(PropN_fill_1, Adj_fill_1)]

            all_facts = parallel_facts + train_0_only + train_1_only + test_facts_0 + test_facts_1
            splits = ["parallel"] * len(parallel_facts) + ["train_0_only"] * len(train_0_only) + ["train_1_only"] * len(train_1_only) + ["train_1_test_0"] * len(test_facts_0) + ["train_0_test_1"] * len(test_facts_1)
            text_0 = []
            text_1 = []
            prompt_0 = []
            target_surface_0 = []
            target_type_0 = []
            prompt_1 = []
            target_surface_1 = []
            target_type_1 = []

            for fact_tuple in all_facts:
                propn_idx = fact_tuple[0]
                adj_idx = fact_tuple[1]
                fact_tree = LatentFactTree(fact_tuple[0], fact_tuple[1])

                unmapped_text_0 = linearize(fact_tree, lang_0_params)
                text_0.append(" ".join([map_0[t] for t in unmapped_text_0.split()] + [PUNCT]))
                unmapped_text_1 = linearize(fact_tree, lang_1_params)
                text_1.append(" ".join([map_1[t] for t in unmapped_text_1.split()] + [PUNCT]))

                p0, t0, tt0 = _split_prompt_and_target(unmapped_text_0, propn_idx, adj_idx, map_0)
                prompt_0.append(p0)
                target_surface_0.append(t0)
                target_type_0.append(tt0)
                p1, t1, tt1 = _split_prompt_and_target(unmapped_text_1, propn_idx, adj_idx, map_1)
                # the split assignment above assumes SV languages predict the Adj, VS languages the PropN
                for lang, sv_order, target_type in ((lang_0, lang_0_sv_order, tt0), (lang_1, lang_1_sv_order, tt1)):
                    expected = "ADJ" if sv_order else "PROPN"
                    assert target_type == expected, (
                        f"{lang}: fact target is {target_type}, but sv_order={sv_order} assumes {expected}"
                    )
                prompt_1.append(p1)
                target_surface_1.append(t1)
                target_type_1.append(tt1)

            df = pd.DataFrame({
                "split": splits,
                "text_0": text_0,
                "text_1": text_1,
                "prompt_0": prompt_0,
                "target_surface_0": target_surface_0,
                "target_type_0": target_type_0,
                "prompt_1": prompt_1,
                "target_surface_1": target_surface_1,
                "target_type_1": target_type_1,
            })

            print(df.head())

            exp_dir = os.path.join(FACT_DIR, grammar_name, fact_exp_name)
            os.makedirs(exp_dir, exist_ok=True)
            output_file = os.path.join(exp_dir, "facts.csv")
            df.to_csv(output_file, index=False)
            log.info(f"Saved facts to {output_file}")


if __name__ == "__main__":
    fire.Fire(construct_facts)