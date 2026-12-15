"""
Overlap of each language's linearized PCFG rules with the L0 grammar's.

Rules are compared as LHS -> RHS (probabilities ignored). Pure lexical rules
(X -> 'word') are dropped; verb terminals inside phrase-structure rules
(VBAR_V7 -> 'V7' DP, or the flattened v_to_t TP -> 'V7' T NP_SUBJ ...) are
replaced by V[<valency class>], and per-verb nonterminals (TBAR_V7, VP_V7, ...)
are collapsed onto the same class, so each language has one rule per
(valency class, expansion). Valency classes come from the L0 grammar's VBAR
expansions: intrans / trans / optional / clausal/trans / clausal/optional
(any other signature, e.g. per-feature objects under selectional
restrictions, is named after its expansions).

Two comparisons per language:
  all        -- every structural rule
  common_lhs -- only rules whose LHS is a nonterminal both grammars have
                (drops e.g. L0's TBAR/VP/VBAR layers, which a v_to_t language
                flattens into TP)

Writes results/similarity_metrics/<grammar_name>/pcfg_rule_overlap/lang_0=<lang_0>/pcfg_rule_overlap.csv.
"""

import collections
import glob
import json
import os
import re

import fire
import pandas as pd

from src.utils import GRAMMAR_DIR, PROJECT_ROOT

VALENCY_NAMES = {
    frozenset({"V"}): "intrans",
    frozenset({"V DP"}): "trans",
    frozenset({"V", "V DP"}): "optional",
    frozenset({"V CP_embed", "V DP"}): "clausal/trans",
    frozenset({"V", "V CP_embed", "V DP"}): "clausal/optional",
}


def _parse_rules(path: str) -> list[tuple[str, list[str]]]:
    with open(path) as f:
        grammar_string = json.load(f)["grammar_string"]
    rules = []
    for line in grammar_string.splitlines():
        if "->" not in line:
            continue
        lhs, rhs = re.sub(r"\s*\[[0-9.e-]+\]\s*$", "", line.strip()).split("->", 1)
        rules.append((lhs.strip(), rhs.split()))
    return rules


def _valency_classes(rules) -> tuple[dict[str, str], dict[str, str]]:
    """Map verb index -> class and verb terminal -> class from VBAR_V<i> expansions."""
    signatures, word_to_idx = collections.defaultdict(set), {}
    for lhs, rhs in rules:
        m = re.fullmatch(r"VBAR_V(\d+)", lhs)
        if m:
            signatures[m.group(1)].add(" ".join("V" if t[0] == "'" else t for t in rhs))
            word_to_idx[rhs[0]] = m.group(1)
    idx_to_class = {
        i: VALENCY_NAMES.get(frozenset(sig), "+".join(sorted(sig)).replace(" ", "_"))
        for i, sig in signatures.items()
    }
    return idx_to_class, {w: idx_to_class[i] for w, i in word_to_idx.items()}


def _structural_rules(rules, idx_to_class, word_to_class) -> set[tuple[str, str]]:
    def sub(sym):
        return re.sub(r"V(\d+)$", lambda m: f"V[{idx_to_class[m.group(1)]}]", sym)

    out = set()
    for lhs, rhs in rules:
        if all(t[0] == "'" for t in rhs) and not re.search(r"V\d+$", lhs):
            continue  # pure lexical rule
        out.add((sub(lhs), " ".join(f"V[{word_to_class[t]}]" if t[0] == "'" else sub(t) for t in rhs)))
    return out


def _overlap_row(ref: set, other: set) -> dict:
    shared = len(ref & other)
    return {
        "n_rules_lang_0": len(ref),
        "n_rules_lang_1": len(other),
        "n_shared": shared,
        "prop_lang_0_shared": shared / len(ref),
        "jaccard": shared / len(ref | other),
    }


def main(grammar_name: str = "base", lang_0: str = "svo", out_csv: str = None):
    grammar_dir = os.path.join(GRAMMAR_DIR, grammar_name)
    paths = {
        os.path.basename(p)[len("grammar_"):-len(".json")]: p
        for p in sorted(glob.glob(os.path.join(grammar_dir, "grammar_*.json")))
    }
    ref_raw = _parse_rules(paths[lang_0])
    idx_to_class, word_to_class = _valency_classes(ref_raw)
    print(f"Valency classes: {dict(collections.Counter(idx_to_class.values()))}")

    ref = _structural_rules(ref_raw, idx_to_class, word_to_class)
    ref_lhs = {lhs for lhs, _ in ref}
    rows = []
    for lang_1, path in paths.items():
        other = _structural_rules(_parse_rules(path), idx_to_class, word_to_class)
        other_lhs = {lhs for lhs, _ in other}
        common = ref_lhs & other_lhs
        for comparison, (a, b) in {
            "all": (ref, other),
            "common_lhs": ({r for r in ref if r[0] in common}, {r for r in other if r[0] in common}),
        }.items():
            rows.append({
                "lang_0": lang_0,
                "lang_1": lang_1,
                "comparison": comparison,
                "n_lhs_lang_0": len({lhs for lhs, _ in a}),
                "n_lhs_lang_1": len({lhs for lhs, _ in b}),
                **_overlap_row(a, b),
            })

    df = pd.DataFrame(rows).sort_values(["comparison", "prop_lang_0_shared"], ascending=[True, False])
    if out_csv is None:
        out_csv = os.path.join(
            PROJECT_ROOT, "results", "similarity_metrics", grammar_name,
            "pcfg_rule_overlap", f"lang_0={lang_0}", "pcfg_rule_overlap.csv",
        )
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    df.to_csv(out_csv, index=False)
    print(df.to_string(index=False))
    print(f"Saved to {out_csv}")


if __name__ == "__main__":
    fire.Fire(main)
