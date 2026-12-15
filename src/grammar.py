"""
Latent tree grammar for bilingual language model training.

Architecture
------------
Grammar    — defines concept spaces and unordered phrase-structure rules;
             samples latent TreeNodes with concept indices at leaves.
CFGParams  — WALS-based ordering parameters + per-language vocabulary.
make_vocab — builds a per-language vocabulary from a Grammar's concept space.
linearize  — maps (TreeNode, CFGParams) → surface string.

Asymmetric compounds
--------------------
A concept slot may be realized as a compound in one language and a simple word
in another.  This is captured entirely in the per-language vocabulary, so the
same latent tree can produce different surface forms without re-sampling.

Compound types
--------------
  "nn"      NN compound  — two nouns; head is words[0]; ordered by vo_order
  "nadj"    N+Adj compound — words = [noun_part, adj_part]; ordered by adj_before_noun
  "adjadj"  AdjAdj compound — two adjectives; head is words[0]; ordered by vo_order
"""

import configparser
import json
import os
import random
import numpy as np
from dataclasses import dataclass, field

DATASET_SEED = int(os.getenv("DATASET_CONSTRUCTION_SEED", 42))

# ─── Vocabulary ──────────────────────────────────────────────────────────────


@dataclass
class VocabEntry:
    """Surface realization of one concept in a single language."""

    words: list[str]                  # one element for simple, two for compound
    compound_type: str | None = None  # None | "nn" | "nadj" | "adjadj"

    @property
    def is_compound(self) -> bool:
        return self.compound_type is not None

    def to_dict(self) -> dict:
        return {"words": self.words, "compound_type": self.compound_type}

    @classmethod
    def from_dict(cls, d: dict) -> "VocabEntry":
        return cls(words=d["words"], compound_type=d.get("compound_type"))


@dataclass
class CFGParams:
    """WALS-based ordering parameters and per-language vocabulary."""

    # WALS features
    sv_order: bool = True         # True = SV  (NP_SUBJ before TBAR),  False = VS
    vo_order: bool = True         # True = VO  (V before OBJ, T before VP), False = OV
    prep_initial: bool = True     # True = preposition (P before DP),   False = postposition
    adj_before_noun: bool = True  # True = AdjP before NP,              False = NP before AdjP
    dem_before_noun: bool = True  # True = DET before NP,               False = NP before DET

    # Structural options
    pro_drop: bool = False
    proper_with_det: bool = False
    v_to_t: bool = False          # True = finite V raises past the subject (derives VSO from SVO)
    rel_before_noun: bool = True  # True = relative clause before NP,   False = NP before relative clause

    # Vocabulary: pos → [VocabEntry], indexed by concept_idx
    vocab: dict[str, list[VocabEntry]] = field(default_factory=dict)

    # Cached reverse index built lazily
    _terminal_index: dict[str, tuple[str, int]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    @property
    def terminal_index(self) -> dict[str, tuple[str, int]]:
        """Map word string → (pos, concept_idx).  Built once on first access."""
        if not self._terminal_index:
            for pos, entries in self.vocab.items():
                for idx, entry in enumerate(entries):
                    for word in entry.words:
                        self._terminal_index[word] = (pos, idx)
        return self._terminal_index

    def to_dict(self) -> dict:
        return {
            "sv_order": self.sv_order,
            "vo_order": self.vo_order,
            "prep_initial": self.prep_initial,
            "adj_before_noun": self.adj_before_noun,
            "dem_before_noun": self.dem_before_noun,
            "pro_drop": self.pro_drop,
            "proper_with_det": self.proper_with_det,
            "v_to_t": self.v_to_t,
            "rel_before_noun": self.rel_before_noun,
            "vocab": {
                pos: [e.to_dict() for e in entries]
                for pos, entries in self.vocab.items()
            },
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CFGParams":
        vocab = {
            pos: [VocabEntry.from_dict(e) for e in entries]
            for pos, entries in d.get("vocab", {}).items()
        }
        return cls(
            sv_order=d["sv_order"],
            vo_order=d["vo_order"],
            prep_initial=d["prep_initial"],
            adj_before_noun=d["adj_before_noun"],
            dem_before_noun=d["dem_before_noun"],
            pro_drop=d.get("pro_drop", False),
            proper_with_det=d.get("proper_with_det", False),
            v_to_t=d.get("v_to_t", False),
            rel_before_noun=d.get("rel_before_noun", True),
            vocab=vocab,
        )


# ─── Latent tree ─────────────────────────────────────────────────────────────


@dataclass
class TreeNode:
    """Node in an unordered latent parse tree.

    Internal nodes carry (child, role) pairs; the role string tells the
    linearizer which WALS parameter governs the ordering at this position.
    Terminal nodes carry pos + concept_idx instead of children.
    """

    label: str
    children: list[tuple["TreeNode", str]] = field(default_factory=list)
    pos: str | None = None          # set for terminals
    concept_idx: int | None = None  # set for terminals

    @property
    def is_terminal(self) -> bool:
        return self.pos is not None


def tree_max_optional_depth(node: TreeNode, depth: int = 0) -> int:
    """Maximum sampling depth at which any optional node appears.

    Mirrors the depth counter in Grammar._sample so the result is comparable
    to the max_depth used during sampling. Returns -1 if no optional structure
    is present (minimal tree). Used for rejection sampling.
    """
    # PP, CP_embed, and CP_rel are the optional nodes gated by depth < max_depth
    result = depth if node.label in ("PP", "CP_embed", "CP_rel") else -1
    for child, _ in node.children:
        result = max(result, tree_max_optional_depth(child, depth + 1))
    return result


def tree_to_dict(node: TreeNode) -> dict:
    return {
        "label": node.label,
        "children": [[tree_to_dict(c), r] for c, r in node.children],
        "pos": node.pos,
        "concept_idx": node.concept_idx,
    }


def tree_from_dict(d: dict) -> TreeNode:
    children = [(tree_from_dict(c), r) for c, r in d.get("children", [])]
    return TreeNode(
        label=d["label"],
        children=children,
        pos=d.get("pos"),
        concept_idx=d.get("concept_idx"),
    )


# ─── Grammar ─────────────────────────────────────────────────────────────────


class Grammar:
    """
    Generates unordered latent trees.

    Knows vocabulary sizes (concept counts) but not language-specific word forms.
    Compound concept slots occupy the upper index ranges for N and ADJ:

      N concepts:   [0, n_nouns)              → simple nouns
                    [n_nouns, +n_compounds_nn) → NN compound slots
                    [+n_compounds_nn, +n_compounds_nadj) → N+Adj compound slots

      ADJ concepts: [0, n_adjs)               → simple adjectives
                    [n_adjs, +n_compounds_adjadj) → AdjAdj compound slots
    """

    def __init__(
        self,
        n_verbs: int = 3,
        n_nouns: int = 3,
        n_adjs: int = 2,
        n_propns: int = 3,
        n_prons: int = 2,
        n_det_def: int = 2,
        n_det_indef: int = 2,
        n_comps: int = 2,
        n_tenses: int = 1,
        n_preps: int = 2,
        n_auxpass: int = 1,
        n_agt: int = 1,
        n_copulas: int = 1,
        n_rels: int = 1,
        n_compounds_nn: int = 0,
        n_compounds_nadj: int = 0,
        n_compounds_adjadj: int = 0,
        pro_drop: bool = False,
        proper_with_det: bool = False,
        zipf_exponent: float = 1.0,
        zipf_pos: list[str] | None = None,
        concept_rank_seed: int | None = DATASET_SEED,
        # Transitivity
        n_intransitive_verbs: int = 0,
        n_optional_verbs: int = 0,
        p_optional_obj: float = 0.5,
        # Noun features
        n_noun_features: int = 0,
        n_nouns_per_feature: int = 0,
        # Selectional restrictions
        n_verbs_with_obj_restriction: int = 0,
        n_verbs_with_subj_restriction: int = 0,
        n_verbs_with_cp_embed: int = 0,
        # Branching probabilities
        p_vp_pp: float = 0.3,
        p_vbar_cp_embed: float = 0.2,
        p_dp_def: float = 0.5,
        p_dp_def_propn: float = 0.3,    # Only applies if proper_with_det is True
        p_np_adj: float = 0.3,
        p_np_pp: float = 0.2,
        p_tbar_copula: float = 0.15,
        p_cop_pred_adjp: float = 0.5,
        p_cop_pred_pp: float = 0.25,
        p_cop_pred_dp: float = 0.25,
        p_np_rc: float = 0.15,
        p_tbar_passive: float = 0.15,
        p_pass_agent: float = 0.7,
        
        # Pre-resolved assignments (populated by _resolve_lexical_properties or loaded from dict)
        noun_features: dict | None = None,
        verb_transitivity: dict | None = None,
        verb_obj_feature: dict | None = None,
        verb_subj_feature: dict | None = None,
        verb_cp_embed: set | list | None = None,
    ):
        self.n_verbs = n_verbs
        self.n_nouns = n_nouns
        self.n_adjs = n_adjs
        self.n_propns = n_propns
        self.n_prons = n_prons
        self.n_det_def = n_det_def
        self.n_det_indef = n_det_indef
        self.n_comps = n_comps
        self.n_tenses = n_tenses
        self.n_preps = n_preps
        self.n_auxpass = n_auxpass
        self.n_agt = n_agt
        self.n_copulas = n_copulas
        self.n_rels = n_rels
        self.n_compounds_nn = n_compounds_nn
        self.n_compounds_nadj = n_compounds_nadj
        self.n_compounds_adjadj = n_compounds_adjadj
        self.pro_drop = pro_drop
        self.proper_with_det = proper_with_det
        self.zipf_exponent = zipf_exponent
        self.zipf_pos = zipf_pos if zipf_pos is not None else ["N", "V", "ADJ", "PROPN"]
        self.concept_rank_seed = concept_rank_seed
        self.n_intransitive_verbs = n_intransitive_verbs
        self.n_optional_verbs = n_optional_verbs
        self.p_optional_obj = p_optional_obj
        self.n_noun_features = n_noun_features
        self.n_nouns_per_feature = n_nouns_per_feature
        self.n_verbs_with_obj_restriction = n_verbs_with_obj_restriction
        self.n_verbs_with_subj_restriction = n_verbs_with_subj_restriction
        self.n_verbs_with_cp_embed = n_verbs_with_cp_embed
        assert n_intransitive_verbs + n_optional_verbs <= n_verbs, \
            f"n_intransitive_verbs ({n_intransitive_verbs}) + n_optional_verbs ({n_optional_verbs}) exceeds n_verbs ({n_verbs})"
        assert n_verbs_with_obj_restriction <= n_verbs - n_intransitive_verbs, \
            f"n_verbs_with_obj_restriction ({n_verbs_with_obj_restriction}) exceeds non-intransitive verbs ({n_verbs - n_intransitive_verbs})"
        assert n_verbs_with_subj_restriction <= n_verbs, \
            f"n_verbs_with_subj_restriction ({n_verbs_with_subj_restriction}) exceeds n_verbs ({n_verbs})"
        assert n_verbs_with_cp_embed <= n_verbs - n_intransitive_verbs, \
            f"n_verbs_with_cp_embed ({n_verbs_with_cp_embed}) exceeds non-intransitive verbs ({n_verbs - n_intransitive_verbs})"

        self.P_VP_PP = p_vp_pp
        self.P_VBAR_CP_EMBED = p_vbar_cp_embed
        self.P_DP_DEF = p_dp_def
        self.P_DP_DEF_PROPN = p_dp_def_propn
        self.P_NP_ADJ = p_np_adj
        self.P_NP_PP = p_np_pp
        self.P_TBAR_COPULA = p_tbar_copula
        self.P_COP_PRED_ADJP = p_cop_pred_adjp
        self.P_COP_PRED_PP = p_cop_pred_pp
        self.P_COP_PRED_DP = p_cop_pred_dp
        assert self.P_COP_PRED_ADJP + self.P_COP_PRED_PP + self.P_COP_PRED_DP == 1.0, \
            "copula predicate probabilities must sum to 1"
        self.P_NP_RC = p_np_rc
        self.P_TBAR_PASSIVE = p_tbar_passive
        self.P_PASS_AGENT = p_pass_agent

        # Total concept counts (simple + compound slots)
        self.n_noun_concepts = n_nouns + n_compounds_nn + n_compounds_nadj
        self.n_adj_concepts = n_adjs + n_compounds_adjadj

        # Compound index boundaries
        self._nn_start = n_nouns
        self._nn_end = n_nouns + n_compounds_nn
        self._nadj_start = n_nouns + n_compounds_nn
        self._nadj_end = n_nouns + n_compounds_nn + n_compounds_nadj
        self._adjadj_start = n_adjs
        self._adjadj_end = n_adjs + n_compounds_adjadj

        self._weights: dict[str, list[float]] = {}
        self._build_weights()

        if verb_transitivity is not None:
            # Loading from serialized dict: keys may be strings from JSON
            self.noun_features     = {int(k): v for k, v in (noun_features or {}).items()}
            self.verb_transitivity = {int(k): v for k, v in verb_transitivity.items()}
            self.verb_obj_feature  = {int(k): v for k, v in (verb_obj_feature or {}).items()}
            self.verb_subj_feature = {int(k): v for k, v in (verb_subj_feature or {}).items()}
            self.verb_cp_embed     = set(verb_cp_embed) if verb_cp_embed is not None else set()
        else:
            self._resolve_lexical_properties()

    # ── Sampling weights ──────────────────────────────────────────────────────

    def _build_weights(self) -> None:
        counts = {
            "N":        self.n_noun_concepts,
            "V":        self.n_verbs,
            "ADJ":      self.n_adj_concepts,
            "PROPN":    self.n_propns,
            "PRON":     self.n_prons,
            "DET_def":  self.n_det_def,
            "DET_indef": self.n_det_indef,
            "C":        self.n_comps,
            "T":        self.n_tenses,
            "P":        self.n_preps,
            "COP":      self.n_copulas,
            "REL":      self.n_rels,
            "AUXPASS":  self.n_auxpass,
            "AGT":      self.n_agt,
        }
        rng = np.random.default_rng(self.concept_rank_seed)
        for pos, n in counts.items():
            if n == 0:
                self._weights[pos] = []
                continue
            if pos in self.zipf_pos and self.zipf_exponent > 0:
                ranks = np.arange(1, n + 1, dtype=float)
                w = 1.0 / (ranks ** self.zipf_exponent)
                w /= w.sum()
                if self.concept_rank_seed is not None:
                    rng.shuffle(w)
                self._weights[pos] = w.tolist()
            else:
                self._weights[pos] = [1.0 / n] * n

    # ── Lexical property resolution ───────────────────────────────────────────

    def _resolve_lexical_properties(self) -> None:
        """Randomly assign noun features and verb properties using concept_rank_seed."""
        rng = random.Random(self.concept_rank_seed)

        # Noun features: for each feature, pick exactly n_nouns_per_feature nouns
        self.noun_features: dict[int, list[int]] = {}
        if self.n_noun_features > 0 and self.n_nouns_per_feature > 0:
            for fi in range(self.n_noun_features):
                count = min(self.n_nouns_per_feature, self.n_noun_concepts)
                self.noun_features[fi] = sorted(rng.sample(range(self.n_noun_concepts), count))

        # Verb transitivity: shuffle verb indices, assign intransitive then optional
        self.verb_transitivity: dict[int, str] = {}
        verb_indices = list(range(self.n_verbs))
        rng.shuffle(verb_indices)
        for vi in verb_indices[:self.n_intransitive_verbs]:
            self.verb_transitivity[vi] = "intransitive"
        for vi in verb_indices[self.n_intransitive_verbs:self.n_intransitive_verbs + self.n_optional_verbs]:
            self.verb_transitivity[vi] = "optional"

        # Selectional restrictions (only meaningful when noun features exist)
        self.verb_obj_feature:  dict[int, int] = {}
        self.verb_subj_feature: dict[int, int] = {}
        if self.n_noun_features > 0:
            intrans = {vi for vi, t in self.verb_transitivity.items() if t == "intransitive"}
            eligible_obj = [vi for vi in range(self.n_verbs) if vi not in intrans]
            rng.shuffle(eligible_obj)
            for vi in eligible_obj[:self.n_verbs_with_obj_restriction]:
                self.verb_obj_feature[vi] = rng.randrange(self.n_noun_features)

            all_verbs = list(range(self.n_verbs))
            rng.shuffle(all_verbs)
            for vi in all_verbs[:self.n_verbs_with_subj_restriction]:
                self.verb_subj_feature[vi] = rng.randrange(self.n_noun_features)

        # CP-embedding selectional restriction: only these verbs may take CP_embed complements
        self.verb_cp_embed: set[int] = set()
        if self.n_verbs_with_cp_embed > 0:
            intrans = {vi for vi, t in self.verb_transitivity.items() if t == "intransitive"}
            eligible_cp = [vi for vi in range(self.n_verbs) if vi not in intrans]
            rng.shuffle(eligible_cp)
            self.verb_cp_embed = set(eligible_cp[:self.n_verbs_with_cp_embed])

    def _allowed_noun_indices(self, feature_idx: int | None) -> list[int] | None:
        if feature_idx is None or not self.noun_features:
            return None
        return self.noun_features.get(feature_idx)

    def _find_verb_idx(self, node: "TreeNode") -> int | None:
        """Return concept_idx of the first V terminal found in the subtree."""
        if node.is_terminal and node.pos == "V":
            return node.concept_idx
        for child, _ in node.children:
            result = self._find_verb_idx(child)
            if result is not None:
                return result
        return None

    # ── Concept metadata ──────────────────────────────────────────────────────

    def concept_compound_type(self, pos: str, concept_idx: int) -> str | None:
        """Default compound type for a concept (used by make_vocab)."""
        if pos == "N":
            if self._nn_start <= concept_idx < self._nn_end:
                return "nn"
            if self._nadj_start <= concept_idx < self._nadj_end:
                return "nadj"
        elif pos == "ADJ":
            if self._adjadj_start <= concept_idx < self._adjadj_end:
                return "adjadj"
        return None

    # ── Tree sampling ─────────────────────────────────────────────────────────

    def _terminal(self, pos: str, rng: random.Random, allowed_indices: list[int] | None = None) -> TreeNode:
        weights = self._weights[pos]
        if allowed_indices is not None:
            pairs = [(i, weights[i]) for i in allowed_indices if i < len(weights)]
            if pairs:
                idxs, ws = zip(*pairs)
                total = sum(ws)
                ws = [w / total for w in ws]
                idx = rng.choices(list(idxs), weights=list(ws), k=1)[0]
                return TreeNode(label=pos, pos=pos, concept_idx=idx)
        idx = rng.choices(range(len(weights)), weights=weights, k=1)[0]
        return TreeNode(label=pos, pos=pos, concept_idx=idx)

    def sample(
        self,
        rng: random.Random,
        min_depth: int = 0,
        max_depth: int = 1,
    ) -> TreeNode | None:
        return self._sample("S", rng, 0, min_depth, max_depth)

    def _sample(
        self,
        symbol: str,
        rng: random.Random,
        depth: int,
        min_depth: int,
        max_depth: int,
        allowed_noun_indices: list[int] | None = None,
    ) -> TreeNode | None:

        if symbol == "S":
            cp = self._sample("CP_matrix", rng, depth, min_depth, max_depth)
            return None if cp is None else TreeNode("S", [(cp, "head")])

        elif symbol == "CP_matrix":
            tp = self._sample("TP", rng, depth + 1, min_depth, max_depth)
            if tp is None:
                return None
            cnull = TreeNode("CNULL", pos="NULL", concept_idx=0)
            return TreeNode("CP_matrix", [(cnull, "head"), (tp, "comp")])

        elif symbol == "CP_embed":
            tp = self._sample("TP", rng, depth + 1, min_depth, max_depth)
            if tp is None:
                return None
            c = self._terminal("C", rng)
            return TreeNode("CP_embed", [(c, "head"), (tp, "comp")])

        elif symbol == "TP":
            # Sample TBAR first so we can extract the verb for subject/agent restrictions
            t = self._terminal("T", rng)
            if rng.random() < self.P_TBAR_COPULA:
                predp = self._sample("Predicate", rng, depth + 1, min_depth, max_depth)
                if predp is None:
                    return None
                tbar = TreeNode("TBAR", [(t, "head"), (predp, "comp")])
                subj_allowed = None
            else:
                vp = self._sample("VP", rng, depth + 1, min_depth, max_depth)
                if vp is None:
                    return None
                vbar = next((c for c, r in vp.children if r == "head"), None)
                has_dp_obj = vbar is not None and any(
                    r == "comp" and c.label == "DP" for c, r in vbar.children
                )
                vi = self._find_verb_idx(vp)
                subj_allowed = self._allowed_noun_indices(self.verb_subj_feature.get(vi))

                if has_dp_obj and rng.random() < self.P_TBAR_PASSIVE:
                    # Passive construction: the object stays put inside VBAR; the demoted
                    # agent occupies TP's "spec" in the same manner as active voice. 
                    # Promotion of the object to surface subject, 
                    # and demotion of the agent to optional "by"-PP, are
                    # done at linearization time — see _order_children.
                    aux = self._terminal("AUXPASS", rng)
                    auxp_children: list[tuple[TreeNode, str]] = [(aux, "head"), (vp, "comp")]
                    if rng.random() < self.P_PASS_AGENT:
                        agt = self._terminal("AGT", rng)
                        auxp_children.append((agt, "agt_marker"))
                        subj = self._sample("NP_SUBJ", rng, depth + 1, min_depth, max_depth,
                                            allowed_noun_indices=subj_allowed)
                        if subj is None:
                            return None
                    else:
                        subj = TreeNode("AGT_NULL", pos="NULL", concept_idx=0)
                    auxp = TreeNode("AUXP", auxp_children)
                    tbar = TreeNode("TBAR", [(t, "head"), (auxp, "comp")])
                    return TreeNode("TP", [(subj, "spec"), (tbar, "head")])

                tbar = TreeNode("TBAR", [(t, "head"), (vp, "comp")])

            subj = self._sample("NP_SUBJ", rng, depth + 1, min_depth, max_depth,
                                allowed_noun_indices=subj_allowed)
            if subj is None:
                return None
            return TreeNode("TP", [(subj, "spec"), (tbar, "head")])

        elif symbol == "NP_SUBJ":
            choices = ["PRON", "DP"]
            if not self.proper_with_det:
                choices.append("PROPN")
            if self.pro_drop:
                choices.append("PRO")
            choice = rng.choice(choices)
            if choice == "PRON":
                return TreeNode("NP_SUBJ", [(self._terminal("PRON", rng), "head")])
            elif choice == "PROPN":
                return TreeNode("NP_SUBJ", [(self._terminal("PROPN", rng), "head")])
            elif choice == "PRO":
                pro = TreeNode("PRO", pos="NULL", concept_idx=0)
                return TreeNode("NP_SUBJ", [(pro, "head")])
            else:
                dp = self._sample("DP", rng, depth + 1, min_depth, max_depth,
                                  allowed_noun_indices=allowed_noun_indices)
                return None if dp is None else TreeNode("NP_SUBJ", [(dp, "head")])

        elif symbol == "VP":
            vbar = self._sample("VBAR", rng, depth, min_depth, max_depth)
            if vbar is None:
                return None
            children: list[tuple[TreeNode, str]] = [(vbar, "head")]
            if depth < max_depth and rng.random() < self.P_VP_PP:
                pp = self._sample("PP", rng, depth + 1, min_depth, max_depth)
                if pp is not None:
                    children.append((pp, "adjunct"))
            return TreeNode("VP", children)

        elif symbol == "VBAR":
            v = self._terminal("V", rng)
            vi = v.concept_idx
            transitivity = self.verb_transitivity.get(vi, "transitive")
            take_obj = transitivity == "transitive" or (
                transitivity == "optional" and rng.random() < self.p_optional_obj
            )
            if not take_obj:
                return TreeNode("VBAR", [(v, "head")])
            obj_allowed = self._allowed_noun_indices(self.verb_obj_feature.get(vi))
            can_embed = vi in self.verb_cp_embed
            if depth < max_depth and can_embed and rng.random() < self.P_VBAR_CP_EMBED:
                obj = self._sample("CP_embed", rng, depth + 1, min_depth, max_depth)
            else:
                obj = self._sample("DP", rng, depth + 1, min_depth, max_depth,
                                   allowed_noun_indices=obj_allowed)
            return None if obj is None else TreeNode("VBAR", [(v, "head"), (obj, "comp")])

        elif symbol == "DP":
            if rng.random() < self.P_DP_DEF:
                det = self._terminal("DET_def", rng)
                dp_label = "DP_def"
                if self.proper_with_det and rng.random() < self.P_DP_DEF_PROPN:
                    propn = self._terminal("PROPN", rng)
                    inner = TreeNode(dp_label, [(det, "head"), (propn, "comp")])
                    return TreeNode("DP", [(inner, "head")])
            else:
                det = self._terminal("DET_indef", rng)
                dp_label = "DP_indef"
            np_ = self._sample("NP", rng, depth + 1, min_depth, max_depth,
                               allowed_noun_indices=allowed_noun_indices)
            if np_ is None:
                return None
            inner = TreeNode(dp_label, [(det, "head"), (np_, "comp")])
            return TreeNode("DP", [(inner, "head")])

        elif symbol == "NP":
            n = self._terminal("N", rng, allowed_indices=allowed_noun_indices)
            children: list[tuple[TreeNode, str]] = [(n, "head")]
            if rng.random() < self.P_NP_ADJ:
                adj = self._terminal("ADJ", rng)
                children.append((TreeNode("AdjP", [(adj, "head")]), "adjunct_adj"))
            if depth < max_depth and rng.random() < self.P_NP_PP:
                # PP adjunct has its own DP — no selectional restriction
                pp = self._sample("PP", rng, depth + 1, min_depth, max_depth)
                if pp is not None:
                    children.append((pp, "adjunct_pp"))
            if depth < max_depth and rng.random() < self.P_NP_RC:
                rc = self._sample("CP_rel", rng, depth + 1, min_depth, max_depth)
                if rc is not None:
                    children.append((rc, "adjunct_rc"))
            return TreeNode("NP", children)

        elif symbol == "PP":
            p = self._terminal("P", rng)
            dp = self._sample("DP", rng, depth + 1, min_depth, max_depth)
            return None if dp is None else TreeNode("PP", [(p, "head"), (dp, "comp")])

        elif symbol == "Predicate":
            choices = ["AdjP", "PP", "DP"] if depth < max_depth else ["AdjP"]
            weights = (
                [self.P_COP_PRED_ADJP, self.P_COP_PRED_PP, self.P_COP_PRED_DP]
                if depth < max_depth else [1.0]
            )
            choice = rng.choices(choices, weights=weights, k=1)[0]
            if choice == "AdjP":
                adj = self._terminal("ADJ", rng)
                pred = TreeNode("AdjP", [(adj, "head")])
            elif choice == "PP":
                pred = self._sample("PP", rng, depth + 1, min_depth, max_depth)
            else:
                pred = self._sample("DP", rng, depth + 1, min_depth, max_depth)
            if pred is None:
                return None
            cop = self._terminal("COP", rng)
            return TreeNode("PredP", [(cop, "cop"), (pred, "pred")])

        elif symbol == "CP_rel":
            predp = self._sample("Predicate", rng, depth + 1, min_depth, max_depth)
            if predp is None:
                return None
            rel = self._terminal("REL", rng)
            return TreeNode("CP_rel", [(rel, "head"), (predp, "comp")])

        return None

    # ── Serialization ─────────────────────────────────────────────────────────

    def to_dict(self) -> dict:
        return {
            "n_verbs": self.n_verbs,
            "n_nouns": self.n_nouns,
            "n_adjs": self.n_adjs,
            "n_propns": self.n_propns,
            "n_prons": self.n_prons,
            "n_det_def": self.n_det_def,
            "n_det_indef": self.n_det_indef,
            "n_comps": self.n_comps,
            "n_tenses": self.n_tenses,
            "n_preps": self.n_preps,
            "n_auxpass": self.n_auxpass,
            "n_agt": self.n_agt,
            "n_compounds_nn": self.n_compounds_nn,
            "n_compounds_nadj": self.n_compounds_nadj,
            "n_compounds_adjadj": self.n_compounds_adjadj,
            "pro_drop": self.pro_drop,
            "proper_with_det": self.proper_with_det,
            "zipf_exponent": self.zipf_exponent,
            "zipf_pos": self.zipf_pos,
            "concept_rank_seed": self.concept_rank_seed,
            # Transitivity / feature params (high-level, for human readability)
            "n_intransitive_verbs": self.n_intransitive_verbs,
            "n_optional_verbs": self.n_optional_verbs,
            "p_optional_obj": self.p_optional_obj,
            "n_noun_features": self.n_noun_features,
            "n_nouns_per_feature": self.n_nouns_per_feature,
            "n_verbs_with_obj_restriction": self.n_verbs_with_obj_restriction,
            "n_verbs_with_subj_restriction": self.n_verbs_with_subj_restriction,
            "n_verbs_with_cp_embed": self.n_verbs_with_cp_embed,
            # Copula / relative clause
            "n_copulas": self.n_copulas,
            "n_rels": self.n_rels,
            # Branching probabilities
            "p_vp_pp": self.P_VP_PP,
            "p_vbar_cp_embed": self.P_VBAR_CP_EMBED,
            "p_dp_def": self.P_DP_DEF,
            "p_dp_def_propn": self.P_DP_DEF_PROPN,
            "p_np_adj": self.P_NP_ADJ,
            "p_np_pp": self.P_NP_PP,
            "p_tbar_copula": self.P_TBAR_COPULA,
            "p_cop_pred_adjp": self.P_COP_PRED_ADJP,
            "p_cop_pred_pp": self.P_COP_PRED_PP,
            "p_cop_pred_dp": self.P_COP_PRED_DP,
            "p_np_rc": self.P_NP_RC,
            "p_tbar_passive": self.P_TBAR_PASSIVE,
            "p_pass_agent": self.P_PASS_AGENT,
            # Feature assignments
            "noun_features": self.noun_features,
            "verb_transitivity": self.verb_transitivity,
            "verb_obj_feature": self.verb_obj_feature,
            "verb_subj_feature": self.verb_subj_feature,
            "verb_cp_embed": sorted(self.verb_cp_embed),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Grammar":
        return cls(**{k: v for k, v in d.items() if k in cls.__init__.__code__.co_varnames})

    @classmethod
    def from_config_section(cls, g_sec: "configparser.SectionProxy") -> "Grammar":
        """Build a Grammar from the [grammar] section of an INI config.

        Shared by scripts/pcfg_generation/sample_trees.py and any other code that
        needs to resolve a config file to the same Grammar it will produce,
        e.g. to inspect verb weights/featurization before sampling.
        """
        return cls(
            n_verbs=g_sec.getint("n_verbs", fallback=3),
            n_nouns=g_sec.getint("n_nouns", fallback=3),
            n_adjs=g_sec.getint("n_adjs", fallback=2),
            n_propns=g_sec.getint("n_propns", fallback=3),
            n_prons=g_sec.getint("n_prons", fallback=2),
            n_det_def=g_sec.getint("n_det_def", fallback=2),
            n_det_indef=g_sec.getint("n_det_indef", fallback=2),
            n_comps=g_sec.getint("n_comps", fallback=2),
            n_tenses=g_sec.getint("n_tenses", fallback=1),
            n_preps=g_sec.getint("n_preps", fallback=2),
            n_auxpass=g_sec.getint("n_auxpass", fallback=1),
            n_agt=g_sec.getint("n_agt", fallback=1),
            n_compounds_nn=g_sec.getint("n_compounds_nn", fallback=0),
            n_compounds_nadj=g_sec.getint("n_compounds_nadj", fallback=0),
            n_compounds_adjadj=g_sec.getint("n_compounds_adjadj", fallback=0),
            pro_drop=g_sec.getboolean("pro_drop", fallback=False),
            proper_with_det=g_sec.getboolean("proper_with_det", fallback=False),
            zipf_exponent=g_sec.getfloat("zipf_exponent", fallback=1.0),
            zipf_pos=json.loads(g_sec.get("zipf_pos", '["N", "V", "ADJ"]')),
            concept_rank_seed=g_sec.getint("concept_rank_seed", fallback=DATASET_SEED),
            n_intransitive_verbs=g_sec.getint("n_intransitive_verbs", fallback=0),
            n_optional_verbs=g_sec.getint("n_optional_verbs", fallback=0),
            p_optional_obj=g_sec.getfloat("p_optional_obj", fallback=0.5),
            n_noun_features=g_sec.getint("n_noun_features", fallback=0),
            n_nouns_per_feature=g_sec.getint("n_nouns_per_feature", fallback=0),
            n_verbs_with_obj_restriction=g_sec.getint("n_verbs_with_obj_restriction", fallback=0),
            n_verbs_with_subj_restriction=g_sec.getint("n_verbs_with_subj_restriction", fallback=0),
            n_verbs_with_cp_embed=g_sec.getint("n_verbs_with_cp_embed", fallback=0),
            n_copulas=g_sec.getint("n_copulas", fallback=1),
            n_rels=g_sec.getint("n_rels", fallback=1),
            p_vp_pp=g_sec.getfloat("p_vp_pp", fallback=0.3),
            p_vbar_cp_embed=g_sec.getfloat("p_vbar_cp_embed", fallback=0.2),
            p_dp_def=g_sec.getfloat("p_dp_def", fallback=0.5),
            p_dp_def_propn=g_sec.getfloat("p_dp_def_propn", fallback=0.3),
            p_np_adj=g_sec.getfloat("p_np_adj", fallback=0.3),
            p_np_pp=g_sec.getfloat("p_np_pp", fallback=0.2),
            p_tbar_copula=g_sec.getfloat("p_tbar_copula", fallback=0.15),
            p_cop_pred_adjp=g_sec.getfloat("p_cop_pred_adjp", fallback=0.5),
            p_cop_pred_pp=g_sec.getfloat("p_cop_pred_pp", fallback=0.25),
            p_cop_pred_dp=g_sec.getfloat("p_cop_pred_dp", fallback=0.25),
            p_np_rc=g_sec.getfloat("p_np_rc", fallback=0.15),
            p_tbar_passive=g_sec.getfloat("p_tbar_passive", fallback=0.15),
            p_pass_agent=g_sec.getfloat("p_pass_agent", fallback=0.7),
        )

    @classmethod
    def from_file(cls, path: str) -> "Grammar":
        with open(path) as f:
            data = json.load(f)
        return cls.from_dict(data["grammar"])

    # ── Log probability ───────────────────────────────────────────────────────

    def tree_log_prob(self, tree: TreeNode, _allowed_noun_indices: list[int] | None = None) -> float:
        """
        Log probability of a tree under this grammar's generative model.

        Terminal nodes contribute their Zipf sampling weight (renormalized over
        the allowed noun subset when selectional restrictions are in scope).
        Internal nodes contribute the log probability of the branching choice
        made at that node (fixed probabilities matching Grammar._sample).
        """
        if tree.is_terminal:
            if tree.pos == "NULL" or tree.concept_idx is None:
                return 0.0
            weights = self._weights.get(tree.pos, [])
            if not weights or tree.concept_idx >= len(weights):
                return 0.0
            if tree.pos == "N" and _allowed_noun_indices is not None:
                total = sum(weights[i] for i in _allowed_noun_indices if i < len(weights))
                return np.log(weights[tree.concept_idx] / total) if total > 0 else 0.0
            return np.log(weights[tree.concept_idx])

        lp = self._node_rule_log_prob(tree)

        if tree.label == "VBAR":
            v_node = next((c for c, _ in tree.children if c.is_terminal and c.pos == "V"), None)
            vi = v_node.concept_idx if v_node else None
            obj_allowed = self._allowed_noun_indices(self.verb_obj_feature.get(vi)) if vi is not None else None
            for child, _ in tree.children:
                if child.is_terminal and child.pos == "V":
                    lp += self.tree_log_prob(child)
                elif child.label == "CP_embed":
                    lp += self.tree_log_prob(child)
                else:
                    lp += self.tree_log_prob(child, obj_allowed)
            return lp

        if tree.label == "TP":
            subj_allowed = None
            if self.verb_subj_feature:
                tbar = next((c for c, r in tree.children if r == "head"), None)
                if tbar:
                    vi = self._find_verb_idx(tbar)
                    subj_allowed = self._allowed_noun_indices(self.verb_subj_feature.get(vi))
            for child, role in tree.children:
                if role == "spec":
                    lp += self.tree_log_prob(child, subj_allowed)
                else:
                    lp += self.tree_log_prob(child)  # TBAR handles obj constraints internally
            return lp

        for child, role in tree.children:
            # Adjunct PPs are independent arguments — no inherited restriction
            child_allowed = None if child.label == "PP" else _allowed_noun_indices
            lp += self.tree_log_prob(child, child_allowed)
        return lp

    def _node_rule_log_prob(self, tree: TreeNode) -> float:
        """Log probability of the branching choice at this internal node."""
        label = tree.label
        roles = [r for _, r in tree.children]

        if label == "NP_SUBJ":
            n_choices = 2  # PRON, DP always available
            if not self.proper_with_det:
                n_choices += 1
            if self.pro_drop:
                n_choices += 1
            return np.log(1.0 / n_choices)

        elif label == "VP":
            has_pp = "adjunct" in roles
            return np.log(self.P_VP_PP if has_pp else 1.0 - self.P_VP_PP)

        elif label == "VBAR":
            v_node = next((c for c, _ in tree.children if c.is_terminal and c.pos == "V"), None)
            vi = v_node.concept_idx if v_node else None
            transitivity = self.verb_transitivity.get(vi, "transitive") if vi is not None else "transitive"
            has_obj = any(r == "comp" for _, r in tree.children)
            has_cp = any(c.label == "CP_embed" for c, _ in tree.children)
            lp = 0.0
            if transitivity == "optional":
                lp += np.log(self.p_optional_obj if has_obj else 1.0 - self.p_optional_obj)
            if has_obj:
                can_embed = vi is not None and vi in self.verb_cp_embed
                if can_embed:
                    lp += np.log(self.P_VBAR_CP_EMBED if has_cp else 1.0 - self.P_VBAR_CP_EMBED)
            return lp

        elif label == "DP":
            # P_DP_DEF for definite, 1 - P_DP_DEF for indefinite; symmetric at 0.5
            return np.log(self.P_DP_DEF)

        elif label == "DP_def" and self.proper_with_det:
            has_propn = any(c.pos == "PROPN" for c, _ in tree.children)
            return np.log(self.P_DP_DEF_PROPN if has_propn else 1.0 - self.P_DP_DEF_PROPN)

        elif label == "NP":
            has_adj = "adjunct_adj" in roles
            has_pp = "adjunct_pp" in roles
            has_rc = "adjunct_rc" in roles
            return (
                np.log(self.P_NP_ADJ if has_adj else 1.0 - self.P_NP_ADJ)
                + np.log(self.P_NP_PP if has_pp else 1.0 - self.P_NP_PP)
                + np.log(self.P_NP_RC if has_rc else 1.0 - self.P_NP_RC)
            )

        elif label == "TBAR":
            comp = next((c for c, r in tree.children if r == "comp"), None)
            comp_label = comp.label if comp is not None else None
            if comp_label == "PredP":
                return np.log(self.P_TBAR_COPULA)
            lp = np.log(1.0 - self.P_TBAR_COPULA)
            if comp_label == "AUXP":
                lp += np.log(self.P_TBAR_PASSIVE)
            elif comp_label == "VP":
                vbar = next((c for c, r in comp.children if r == "head"), None)
                has_dp_obj = vbar is not None and any(
                    r == "comp" and c.label == "DP" for c, r in vbar.children
                )
                if has_dp_obj:
                    lp += np.log(1.0 - self.P_TBAR_PASSIVE)
            return lp

        elif label == "AUXP":
            has_agent = any(r == "agt_marker" for _, r in tree.children)
            return np.log(self.P_PASS_AGENT if has_agent else 1.0 - self.P_PASS_AGENT)

        elif label == "PredP":
            pred = next((c for c, r in tree.children if r == "pred"), None)
            pred_label = pred.label if pred is not None else None
            p = {
                "AdjP": self.P_COP_PRED_ADJP,
                "PP": self.P_COP_PRED_PP,
                "DP": self.P_COP_PRED_DP,
            }.get(pred_label, 1.0)
            return np.log(p)

        # All other nodes have a single deterministic expansion
        return 0.0


# ─── Vocabulary generation ────────────────────────────────────────────────────


POS_PREFIX: dict[str, str] = {
    "N":         "N",
    "ADJ":       "ADJ",
    "V":         "V",
    "PROPN":     "PROPN",
    "PRON":      "PRON",
    "DET_def":   "Dd",
    "DET_indef": "Di",
    "C":         "C",
    "T":         "T",
    "P":         "P",
    "COP":       "COP",
    "REL":       "REL",
    "AUXPASS":   "AUXPASS",
    "AGT":       "AGT",
}


def make_vocab(
    grammar: Grammar,
    compound_overrides: dict[tuple[str, int], str | None] | None = None,
) -> dict[str, list[VocabEntry]]:
    """
    Build a vocabulary from a Grammar's concept space using per-POS indexed tokens.

    Tokens are ``{POS_prefix}{1-based index}`` (e.g. N1, V3, ADJ2).
    Compound parts get an ``a``/``b`` suffix (e.g. N4a, N4b).
    Both languages share the same token names; language identity is assigned at
    dataset construction time via prefix (none / ! / ?).

    compound_overrides lets a language realize a concept differently from the
    grammar default.  Keys are (pos, concept_idx); values are the desired
    compound_type (or None for a simple word).
    """
    def compound_type_for(pos: str, idx: int) -> str | None:
        if compound_overrides and (pos, idx) in compound_overrides:
            return compound_overrides[(pos, idx)]
        return grammar.concept_compound_type(pos, idx)

    def make_entries(pos: str, n: int) -> list[VocabEntry]:
        prefix = POS_PREFIX[pos]
        entries = []
        for i in range(n):
            ct = compound_type_for(pos, i)
            token = f"{prefix}{i + 1}"
            if ct in ("nn", "nadj", "adjadj"):
                entries.append(VocabEntry([f"{token}a", f"{token}b"], ct))
            else:
                entries.append(VocabEntry([token]))
        return entries

    return {
        "N":         make_entries("N",         grammar.n_noun_concepts),
        "ADJ":       make_entries("ADJ",       grammar.n_adj_concepts),
        "V":         make_entries("V",         grammar.n_verbs),
        "PROPN":     make_entries("PROPN",     grammar.n_propns),
        "PRON":      make_entries("PRON",      grammar.n_prons),
        "DET_def":   make_entries("DET_def",   grammar.n_det_def),
        "DET_indef": make_entries("DET_indef", grammar.n_det_indef),
        "C":         make_entries("C",         grammar.n_comps),
        "T":         make_entries("T",         grammar.n_tenses),
        "P":         make_entries("P",         grammar.n_preps),
        "COP":       make_entries("COP",       grammar.n_copulas),
        "REL":       make_entries("REL",       grammar.n_rels),
        "AUXPASS":   make_entries("AUXPASS",   grammar.n_auxpass),
        "AGT":       make_entries("AGT",       grammar.n_agt),
    }


# ─── Linearization ────────────────────────────────────────────────────────────


def linearize(tree: TreeNode, params: CFGParams) -> str:
    """Produce a surface string from a latent tree according to WALS params."""
    return " ".join(_tokens(tree, params))


def _tokens(tree: TreeNode, params: CFGParams) -> list[str]:
    if tree.is_terminal:
        if tree.pos == "NULL":
            return []
        entries = params.vocab.get(tree.pos, [])
        if tree.concept_idx is None or tree.concept_idx >= len(entries):
            return []
        entry = entries[tree.concept_idx]
        return _compound_tokens(entry, params) if entry.is_compound else [entry.words[0]]

    result: list[str] = []
    for child in _order_children(tree.label, tree.children, params):
        result.extend(_tokens(child, params))
    return result


def _compound_tokens(entry: VocabEntry, params: CFGParams) -> list[str]:
    w1, w2 = entry.words
    if entry.compound_type == "nn":
        # head is words[0]; general head direction governs order
        return [w1, w2] if params.vo_order else [w2, w1]
    elif entry.compound_type == "nadj":
        # words = [noun_part, adj_part]
        return [w2, w1] if params.adj_before_noun else [w1, w2]
    elif entry.compound_type == "adjadj":
        # head is words[0]
        return [w1, w2] if params.vo_order else [w2, w1]
    return [w1, w2]


def _extract_terminal(node: TreeNode, pos: str) -> tuple[TreeNode | None, TreeNode]:
    """Find and detach the first `pos`-terminal in `node`'s subtree (depth-first,
    children in order). Returns (terminal, node_without_it), or (None, node) if
    no such terminal is present.

    Used for V-to-T raising: finds V wherever it sits (nested under VP/VBAR for
    ordinary clauses, or directly as TBAR's head for construct_facts.py's
    copula trees) without needing to know which shape it's in.
    """
    if node.is_terminal:
        return (None, node)
    new_children: list[tuple[TreeNode, str]] = []
    found: TreeNode | None = None
    for child, role in node.children:
        if found is None:
            if child.is_terminal and child.pos == pos:
                found = child
                continue
            sub_found, sub_child = _extract_terminal(child, pos)
            if sub_found is not None:
                found = sub_found
                new_children.append((sub_child, role))
                continue
        new_children.append((child, role))
    return found, TreeNode(node.label, new_children, node.pos, node.concept_idx)


def _passive_strip_object(vp: TreeNode) -> tuple[TreeNode | None, TreeNode]:
    """VP[VBAR[V, DP(comp)], ...] -> (DP, VP[VBAR[V], ...]).

    Detaches the VBAR's DP object so it can be promoted to surface subject
    position. Used only for linearizing passive clauses — the sampled tree
    keeps the object inside VBAR (see Grammar._sample) so probability
    accounting stays identical to the active case; this rearrangement is
    purely a surface-string construction, never persisted.
    """
    new_children: list[tuple[TreeNode, str]] = []
    obj: TreeNode | None = None
    for child, role in vp.children:
        if role == "head" and child.label == "VBAR":
            vbar_children = []
            for vc, vr in child.children:
                if vr == "comp" and vc.label == "DP":
                    obj = vc
                    continue
                vbar_children.append((vc, vr))
            new_children.append((TreeNode("VBAR", vbar_children), "head"))
        else:
            new_children.append((child, role))
    return obj, TreeNode("VP", new_children)


def _order_children(
    label: str,
    children: list[tuple[TreeNode, str]],
    params: CFGParams,
) -> list[TreeNode]:
    def get(role: str) -> list[TreeNode]:
        return [c for c, r in children if r == role]

    def order(a: list[TreeNode], b: list[TreeNode], a_first: bool) -> list[TreeNode]:
        return a + b if a_first else b + a

    if label == "TP":
        tbar_list = get("head")
        tbar = tbar_list[0] if tbar_list else None
        comp = next((c for c, r in tbar.children if r == "comp"), None) if tbar is not None else None
        is_passive = comp is not None and comp.label == "AUXP"

        if is_passive:
            auxp = comp
            aux_head = next((c for c, r in auxp.children if r == "head"), None)
            vp = next((c for c, r in auxp.children if r == "comp"), None)
            agt_marker = next((c for c, r in auxp.children if r == "agt_marker"), None)
            agent_subj = get("spec")[0] if get("spec") else None
            has_agent = agt_marker is not None and not (
                agent_subj is not None and agent_subj.is_terminal and agent_subj.pos == "NULL"
            )

            obj, vp_no_obj = _passive_strip_object(vp)
            if has_agent:
                pp = TreeNode("PP", [(agt_marker, "head"), (agent_subj, "comp")])
                vp_no_obj = TreeNode("VP", vp_no_obj.children + [(pp, "adjunct_agent")])
            new_auxp = TreeNode("AUXP", [(aux_head, "head"), (vp_no_obj, "comp")])
            t_head = next((c for c, r in tbar.children if r == "head"), None)
            new_tbar = TreeNode("TBAR", [(t_head, "head"), (new_auxp, "comp")])

            if params.v_to_t:
                aux_node, tbar_no_aux = _extract_terminal(new_tbar, "AUXPASS")
                t_node, tbar_no_aux_t = _extract_terminal(tbar_no_aux, "T")
                raised = [n for n in (aux_node, t_node) if n is not None]  # AUX left of T
                return raised + [obj] + [tbar_no_aux_t]
            return order([obj], [new_tbar], params.sv_order)

        if params.v_to_t:
            if not tbar_list:
                return [c for c, _ in children]
            v_node, tbar_no_v = _extract_terminal(tbar, "V")
            t_node, tbar_no_v_t = _extract_terminal(tbar_no_v, "T")
            raised = [n for n in (v_node, t_node) if n is not None]  # V left of T
            return raised + get("spec") + [tbar_no_v_t]
        return order(get("spec"), get("head"), params.sv_order)

    elif label == "TBAR":
        return order(get("head"), get("comp"), params.vo_order)

    elif label == "AUXP":
        return order(get("head"), get("comp"), params.vo_order)

    elif label == "VBAR":
        return order(get("head"), get("comp"), params.vo_order)

    elif label == "CP_embed":
        return order(get("head"), get("comp"), params.vo_order)

    elif label == "VP":
        base = order(get("head"), get("adjunct"), params.prep_initial)
        return order(base, get("adjunct_agent"), params.prep_initial)

    elif label in ("DP_def", "DP_indef"):
        return order(get("head"), get("comp"), params.dem_before_noun)

    elif label == "NP":
        # Place adjective relative to noun head, then place PP, then place RC
        n_adj = order(get("adjunct_adj"), get("head"), params.adj_before_noun)
        n_adj_pp = order(n_adj, get("adjunct_pp"), params.prep_initial)
        return order(get("adjunct_rc"), n_adj_pp, params.rel_before_noun)

    elif label == "PP":
        return order(get("head"), get("comp"), params.prep_initial)

    elif label == "PredP":
        return order(get("cop"), get("pred"), params.vo_order)

    elif label == "CP_rel":
        return order(get("head"), get("comp"), params.vo_order)

    # Passthrough: S, CP_matrix, DP, NP_SUBJ, AdjP
    return [c for c, _ in children]


# ─── PCFG serialization ───────────────────────────────────────────────────────


def _pcfg_np_rules(
    grammar: Grammar,
    params: CFGParams,
    lines: list[str],
    np_sym: str,
    n_sym: str,
) -> None:
    """Emit NP and N terminal rules for one nonterminal pair (generic or per-feature)."""

    def r(lhs: str, rhs: str, prob: float) -> None:
        lines.append(f"{lhs} -> {rhs} [{prob:.8f}]")

    p_adj = grammar.P_NP_ADJ
    p_pp  = grammar.P_NP_PP
    p_rc  = grammar.P_NP_RC
    core_sym = f"{np_sym}_core"

    def np_rhs(has_adj: bool, has_pp: bool) -> str:
        n_adj = (["AdjP", n_sym] if params.adj_before_noun else [n_sym, "AdjP"]) if has_adj else [n_sym]
        parts = (n_adj + ["PP"] if params.prep_initial else ["PP"] + n_adj) if has_pp else n_adj
        return " ".join(parts)

    # NP wraps an optional relative-clause adjunct around a "core" adj/pp expansion
    r(np_sym, core_sym, 1.0 - p_rc)
    r(np_sym,
      f"CP_rel {core_sym}" if params.rel_before_noun else f"{core_sym} CP_rel",
      p_rc)

    p_both     = p_adj * p_pp
    p_adj_only = p_adj * (1.0 - p_pp)
    p_pp_only  = (1.0 - p_adj) * p_pp
    p_none     = 1.0 - p_both - p_adj_only - p_pp_only
    r(core_sym, np_rhs(False, False), p_none)
    r(core_sym, np_rhs(True,  False), p_adj_only)
    r(core_sym, np_rhs(False, True),  p_pp_only)
    r(core_sym, np_rhs(True,  True),  p_both)


def _pcfg_n_terminal_rules(
    grammar: Grammar,
    params: CFGParams,
    lines: list[str],
    n_sym: str,
    allowed_indices: list[int] | None = None,
) -> None:
    """Emit N terminal rules, optionally restricted to and renormalized over allowed_indices."""
    weights = grammar._weights.get("N", [])
    entries = params.vocab.get("N", [])
    n = min(len(entries), len(weights))
    if allowed_indices is not None:
        pairs = [(i, weights[i]) for i in allowed_indices if i < n]
    else:
        pairs = [(i, weights[i]) for i in range(n)]
    if not pairs:
        return
    total = sum(w for _, w in pairs)
    normed = [(i, w / total) for i, w in pairs]
    # Ensure last weight sums exactly to 1.0
    ws_list = [w for _, w in normed]
    ws_list[-1] = 1.0 - sum(ws_list[:-1])
    for (idx, _), w in zip(normed, ws_list):
        entry = entries[idx]
        tokens = _compound_tokens(entry, params) if entry.is_compound else [entry.words[0]]
        rhs = " ".join(f"'{t}'" for t in tokens)
        lines.append(f"{n_sym} -> {rhs} [{w:.8f}]")


def _pcfg_dp_rules(
    grammar: Grammar,
    params: CFGParams,
    lines: list[str],
    dp_sym: str,
    np_sym: str,
) -> None:
    """Emit DP_def/DP_indef rules routing to a given NP nonterminal."""

    def r(lhs: str, rhs: str, prob: float) -> None:
        lines.append(f"{lhs} -> {rhs} [{prob:.8f}]")

    dp_def_sym   = f"{dp_sym}_def"
    dp_indef_sym = f"{dp_sym}_indef"
    r(dp_sym, dp_def_sym,   grammar.P_DP_DEF)
    r(dp_sym, dp_indef_sym, 1.0 - grammar.P_DP_DEF)

    if params.proper_with_det:
        if params.dem_before_noun:
            r(dp_def_sym, f"DET_def {np_sym}",    1.0 - grammar.P_DP_DEF_PROPN)
            r(dp_def_sym, "DET_def PROPN",         grammar.P_DP_DEF_PROPN)
        else:
            r(dp_def_sym, f"{np_sym} DET_def",    1.0 - grammar.P_DP_DEF_PROPN)
            r(dp_def_sym, "PROPN DET_def",         grammar.P_DP_DEF_PROPN)
    else:
        r(dp_def_sym,
          f"DET_def {np_sym}" if params.dem_before_noun else f"{np_sym} DET_def",
          1.0)
    r(dp_indef_sym,
      f"DET_indef {np_sym}" if params.dem_before_noun else f"{np_sym} DET_indef",
      1.0)


def _pcfg_passive_rules(
    grammar: Grammar,
    params: CFGParams,
    lines: list[str],
    p_verbal: float,
    v_entries: list["VocabEntry"],
    v_ws: list[float],
    n_v: int,
) -> None:
    """Emit passive-voice TP rules, one lexicalized branch per verb capable of
    taking a DP object (transitive verbs, or optional verbs' DP-object outcome —
    CP_embed-object verbs never passivize). Always split per verb regardless of
    the active branches' has_subj/lexicalize flags, since which DP_feat/NP_SUBJ_feat
    symbol routes the promoted object / demoted agent depends on verb identity.

    The corresponding active-branch rules in grammar_to_pcfg_string are reduced
    by the complementary amount so each LHS's probabilities still sum to 1.
    """

    def r(lhs: str, rhs: str, prob: float) -> None:
        lines.append(f"{lhs} -> {rhs} [{prob:.8f}]")

    p_pass = grammar.P_TBAR_PASSIVE
    p_agent = grammar.P_PASS_AGENT
    p_pp = grammar.P_VP_PP

    for vi in range(n_v):
        transitivity = grammar.verb_transitivity.get(vi, "transitive")
        if transitivity == "intransitive":
            continue
        p_obj_dp = (grammar.p_optional_obj if transitivity == "optional" else 1.0) \
            * (1.0 - grammar.P_VBAR_CP_EMBED)
        if p_obj_dp <= 0.0:
            continue

        v_tok = f"'{v_entries[vi].words[0]}'"
        obj_fi = grammar.verb_obj_feature.get(vi)
        subj_fi = grammar.verb_subj_feature.get(vi)
        subj_promoted_sym = f"DP_feat{obj_fi}" if obj_fi is not None else "DP"
        agent_sym = f"NP_SUBJ_feat{subj_fi}" if subj_fi is not None else "NP_SUBJ"
        w = p_verbal * v_ws[vi] * p_obj_dp * p_pass

        if params.v_to_t:
            # Flattened directly into TP, same convention as the active v_to_t
            # branch: AUX (+T) raises past the promoted subject; V stays in the
            # VP, which is ordered as in the non-raised branch below (and linearize).
            for has_pp, p_pp_branch in ((False, 1.0 - p_pp), (True, p_pp)):
                pp_part = ["PP"] if has_pp else []
                base = [v_tok] + pp_part if params.prep_initial else pp_part + [v_tok]
                for has_agent, p_agent_branch in ((False, 1.0 - p_agent), (True, p_agent)):
                    agent_part = (["AGT", agent_sym] if params.prep_initial else [agent_sym, "AGT"]) \
                        if has_agent else []
                    vp_parts = base + agent_part if params.prep_initial else agent_part + base
                    parts = ["AUXPASS", "T", subj_promoted_sym] + vp_parts
                    r("TP", " ".join(parts), w * p_pp_branch * p_agent_branch)
        else:
            tbar_sym = f"TBAR_pass_V{vi}"
            auxp_sym = f"AUXP_V{vi}"
            vp_sym = f"VP_pass_V{vi}"
            r("TP",
              f"{subj_promoted_sym} {tbar_sym}" if params.sv_order else f"{tbar_sym} {subj_promoted_sym}",
              w)
            r(tbar_sym, f"T {auxp_sym}" if params.vo_order else f"{auxp_sym} T", 1.0)
            r(auxp_sym, f"AUXPASS {vp_sym}" if params.vo_order else f"{vp_sym} AUXPASS", 1.0)

            for has_pp, p_pp_branch in ((False, 1.0 - p_pp), (True, p_pp)):
                pp_part = ["PP"] if has_pp else []
                base = [v_tok] + pp_part if params.prep_initial else pp_part + [v_tok]
                for has_agent, p_agent_branch in ((False, 1.0 - p_agent), (True, p_agent)):
                    agent_part = (["AGT", agent_sym] if params.prep_initial else [agent_sym, "AGT"]) \
                        if has_agent else []
                    parts = base + agent_part if params.prep_initial else agent_part + base
                    r(vp_sym, " ".join(parts), p_pp_branch * p_agent_branch)


def grammar_to_pcfg_string(grammar: Grammar, params: CFGParams) -> str:
    """
    Serialize the grammar as an NLTK-readable PCFG string for one language.

    When the grammar has transitivity or selectional restrictions, VBAR is
    lexicalized per verb and per-feature DP/NP nonterminals are introduced so
    the PCFG remains a valid context-free grammar (no cross-sibling conditioning).
    Subject restrictions additionally split TP/TBAR/VP by verb.

    Without any restrictions the output is identical to the original flat grammar.
    """
    lines: list[str] = []

    def r(lhs: str, rhs: str, prob: float) -> None:
        lines.append(f"{lhs} -> {rhs} [{prob:.8f}]")

    has_trans    = bool(grammar.verb_transitivity)
    has_obj      = bool(grammar.verb_obj_feature)
    has_subj     = bool(grammar.verb_subj_feature)
    has_cp_embed = bool(grammar.verb_cp_embed)
    lexicalize   = has_trans or has_obj or has_subj or has_cp_embed

    # TP probability mass splits between the verbal branches below and the
    # copula alternative appended after them; every verbal TP weight computed
    # in this function gets scaled down by this factor.
    p_verbal = 1.0 - grammar.P_TBAR_COPULA

    # Whenever a verb's DP-object branch is taken, that mass further splits
    # between staying active and passivizing (see _pcfg_passive_rules below);
    # active DP-object rules must be scaled down by this factor to match.
    p_active_given_dp_obj = 1.0 - grammar.P_TBAR_PASSIVE

    # Verb surface tokens and their Zipf weights
    v_entries = params.vocab.get("V", [])
    v_weights = grammar._weights.get("V", [])
    n_v = min(len(v_entries), len(v_weights))
    v_ws_raw = v_weights[:n_v]
    total_v = sum(v_ws_raw)
    v_ws = [w / total_v for w in v_ws_raw]
    v_ws[-1] = 1.0 - sum(v_ws[:-1])

    # ── Phrase structure ──────────────────────────────────────────────────────

    r("S", "CP_matrix", 1.0)
    r("CP_matrix", "TP", 1.0)

    if params.v_to_t:
        # V (+ T) raises past the subject: TP -> V T NP_SUBJ [obj] [PP], enumerated
        # per verb (when lexicalized) directly, rather than via TBAR/VP/VBAR — V no
        # longer sits inside those, so they'd have nothing left to route through it.
        # Absent elements (no object, no PP) are simply omitted from the RHS, the
        # same convention already used for null heads like CNULL, rather than using
        # epsilon productions.
        if lexicalize:
            for vi in range(n_v):
                subj_fi = grammar.verb_subj_feature.get(vi) if has_subj else None
                subj_sym = f"NP_SUBJ_feat{subj_fi}" if subj_fi is not None else "NP_SUBJ"
                v_tok = f"'{v_entries[vi].words[0]}'"
                transitivity = grammar.verb_transitivity.get(vi, "transitive")
                obj_fi = grammar.verb_obj_feature.get(vi)
                obj_sym = f"DP_feat{obj_fi}" if obj_fi is not None else "DP"

                can_embed = vi in grammar.verb_cp_embed
                if transitivity == "intransitive":
                    obj_variants = [(None, 1.0)]
                elif transitivity == "optional":
                    p_obj = grammar.p_optional_obj
                    p_cp = grammar.P_VBAR_CP_EMBED if can_embed else 0.0
                    obj_variants = [
                        (obj_sym,    p_obj * (1.0 - p_cp) * p_active_given_dp_obj),
                        ("CP_embed", p_obj * p_cp),
                        (None,       1.0 - p_obj),
                    ]
                else:  # transitive
                    p_cp = grammar.P_VBAR_CP_EMBED if can_embed else 0.0
                    obj_variants = [
                        (obj_sym,    (1.0 - p_cp) * p_active_given_dp_obj),
                        ("CP_embed", p_cp),
                    ]

                for obj_part, p_obj_branch in obj_variants:
                    if p_obj_branch == 0.0:
                        continue
                    for has_pp, p_pp_branch in ((False, 1.0 - grammar.P_VP_PP), (True, grammar.P_VP_PP)):
                        parts = [v_tok, "T", subj_sym]
                        if obj_part is not None:
                            parts.append(obj_part)
                        if has_pp:
                            parts.append("PP")
                        r("TP", " ".join(parts), p_verbal * v_ws[vi] * p_obj_branch * p_pp_branch)
        else:
            for obj_part, p_obj_branch in (
                ("DP", (1.0 - grammar.P_VBAR_CP_EMBED) * p_active_given_dp_obj),
                ("CP_embed", grammar.P_VBAR_CP_EMBED),
            ):
                for has_pp, p_pp_branch in ((False, 1.0 - grammar.P_VP_PP), (True, grammar.P_VP_PP)):
                    parts = ["V", "T", "NP_SUBJ", obj_part]
                    if has_pp:
                        parts.append("PP")
                    r("TP", " ".join(parts), p_verbal * p_obj_branch * p_pp_branch)
    else:
        def _p_obj_dp(vi: int) -> float:
            """P(this verb ends up with a DP object)"""
            transitivity = grammar.verb_transitivity.get(vi, "transitive")
            if transitivity == "intransitive":
                return 0.0
            p_obj = grammar.p_optional_obj if transitivity == "optional" else 1.0
            return p_obj * (1.0 - grammar.P_VBAR_CP_EMBED)

        if has_subj or has_trans:
            # TP splits by verb so that: (a) NP_SUBJ can use per-verb subject
            # feature restrictions, and (b) the passive diversion is exact per verb
            for vi in range(n_v):
                subj_fi = grammar.verb_subj_feature.get(vi)
                subj_sym = f"NP_SUBJ_feat{subj_fi}" if subj_fi is not None else "NP_SUBJ"
                tbar_sym = f"TBAR_V{vi}"
                w = p_verbal * v_ws[vi] * (1.0 - _p_obj_dp(vi) * grammar.P_TBAR_PASSIVE)
                r("TP",
                  f"{subj_sym} {tbar_sym}" if params.sv_order else f"{tbar_sym} {subj_sym}",
                  w)
            for vi in range(n_v):
                vp_sym = f"VP_V{vi}"
                r(f"TBAR_V{vi}", f"T {vp_sym}" if params.vo_order else f"{vp_sym} T", 1.0)
                r(vp_sym, f"VBAR_V{vi}", 1.0 - grammar.P_VP_PP)
                r(vp_sym,
                  f"VBAR_V{vi} PP" if params.prep_initial else f"PP VBAR_V{vi}",
                  grammar.P_VP_PP)
        else:
            avg_p_obj_dp = sum(v_ws[vi] * _p_obj_dp(vi) for vi in range(n_v))
            r("TP", "NP_SUBJ TBAR" if params.sv_order else "TBAR NP_SUBJ",
              p_verbal * (1.0 - avg_p_obj_dp * grammar.P_TBAR_PASSIVE))
            r("TBAR", "T VP" if params.vo_order else "VP T", 1.0)
            r("VP", "VBAR", 1.0 - grammar.P_VP_PP)
            r("VP", "VBAR PP" if params.prep_initial else "PP VBAR", grammar.P_VP_PP)

        if lexicalize:
            if not (has_subj or has_trans):
                # TP/TBAR/VP are generic; route VBAR to per-verb rules via a
                # Zipf-weighted mixture so the verb identity is still resolved.
                for vi in range(n_v):
                    r("VBAR", f"VBAR_V{vi}", v_ws[vi])

            for vi in range(n_v):
                v_tok = f"'{v_entries[vi].words[0]}'"
                transitivity = grammar.verb_transitivity.get(vi, "transitive")
                obj_fi = grammar.verb_obj_feature.get(vi)
                obj_sym = f"DP_feat{obj_fi}" if obj_fi is not None else "DP"
                can_embed = vi in grammar.verb_cp_embed
                p_cp = grammar.P_VBAR_CP_EMBED if can_embed else 0.0

                if transitivity == "intransitive":
                    r(f"VBAR_V{vi}", v_tok, 1.0)
                elif transitivity == "optional":
                    p_obj = grammar.p_optional_obj
                    if params.vo_order:
                        r(f"VBAR_V{vi}", f"{v_tok} {obj_sym}",   p_obj * (1.0 - p_cp))
                        if can_embed:
                            r(f"VBAR_V{vi}", f"{v_tok} CP_embed", p_obj * p_cp)
                    else:
                        r(f"VBAR_V{vi}", f"{obj_sym} {v_tok}",   p_obj * (1.0 - p_cp))
                        if can_embed:
                            r(f"VBAR_V{vi}", f"CP_embed {v_tok}", p_obj * p_cp)
                    r(f"VBAR_V{vi}", v_tok, 1.0 - p_obj)
                else:  # transitive
                    if params.vo_order:
                        r(f"VBAR_V{vi}", f"{v_tok} {obj_sym}",   1.0 - p_cp)
                        if can_embed:
                            r(f"VBAR_V{vi}", f"{v_tok} CP_embed", p_cp)
                    else:
                        r(f"VBAR_V{vi}", f"{obj_sym} {v_tok}",   1.0 - p_cp)
                        if can_embed:
                            r(f"VBAR_V{vi}", f"CP_embed {v_tok}", p_cp)
        else:
            if params.vo_order:
                r("VBAR", "V DP",       1.0 - grammar.P_VBAR_CP_EMBED)
                r("VBAR", "V CP_embed", grammar.P_VBAR_CP_EMBED)
            else:
                r("VBAR", "DP V",       1.0 - grammar.P_VBAR_CP_EMBED)
                r("VBAR", "CP_embed V", grammar.P_VBAR_CP_EMBED)

    r("CP_embed", "C TP" if params.vo_order else "TP C", 1.0)

    # ── Copula alternative ────────────────────────────────────────────────────
    # Added once, unconditionally, regardless of v_to_t/has_subj/lexicalize —
    # copula clauses have no verb, so they don't interact with those axes.
    # (No COP-raising: v_to_t only raises V/T for verbal clauses.)
    r("TP", "NP_SUBJ TBAR_cop" if params.sv_order else "TBAR_cop NP_SUBJ", grammar.P_TBAR_COPULA)
    r("TBAR_cop", "T PredP" if params.vo_order else "PredP T", 1.0)
    r("PredP", "COP AdjP" if params.vo_order else "AdjP COP", grammar.P_COP_PRED_ADJP)
    r("PredP", "COP PP" if params.vo_order else "PP COP", grammar.P_COP_PRED_PP)
    r("PredP", "COP DP" if params.vo_order else "DP COP", grammar.P_COP_PRED_DP)
    r("CP_rel", "REL PredP" if params.vo_order else "PredP REL", 1.0)

    # ── Passive alternative ───────────────────────────────────────────────────
    _pcfg_passive_rules(grammar, params, lines, p_verbal, v_entries, v_ws, n_v)

    # ── NP_SUBJ ───────────────────────────────────────────────────────────────

    # Collect the set of NP_SUBJ variants needed (generic + any per-feature ones)
    subj_variants: set[str] = {"NP_SUBJ"}
    if has_subj:
        for fi in grammar.verb_subj_feature.values():
            subj_variants.add(f"NP_SUBJ_feat{fi}")

    for subj_sym in subj_variants:
        feat_suffix = subj_sym[len("NP_SUBJ_"):]  # "" for generic, "feat{i}" for restricted
        dp_sym = f"DP_{feat_suffix}" if feat_suffix else "DP"
        subj_choices = ["PRON", dp_sym]
        if not params.proper_with_det:
            subj_choices.append("PROPN")
        if params.pro_drop:
            subj_choices.append("PRO")
        n_sc = len(subj_choices)
        sc_probs = [1.0 / n_sc] * (n_sc - 1)
        sc_probs.append(1.0 - sum(sc_probs))
        for sym, p in zip(subj_choices, sc_probs):
            r(subj_sym, sym, p)

    # ── DP / NP rules (generic + per-feature) ────────────────────────────────

    # Generic DP (used for objects of unrestricted verbs, PP args, and generic NP_SUBJ)
    _pcfg_dp_rules(grammar, params, lines, "DP", "NP")
    _pcfg_np_rules(grammar, params, lines, "NP", "N")

    # Per-feature DP/NP for any feature used in obj or subj restrictions
    used_features: set[int] = set(grammar.verb_obj_feature.values()) | set(grammar.verb_subj_feature.values())
    for fi in used_features:
        dp_sym = f"DP_feat{fi}"
        np_sym = f"NP_feat{fi}"
        n_sym  = f"N_feat{fi}"
        _pcfg_dp_rules(grammar, params, lines, dp_sym, np_sym)
        _pcfg_np_rules(grammar, params, lines, np_sym, n_sym)
        _pcfg_n_terminal_rules(grammar, params, lines, n_sym,
                               allowed_indices=grammar.noun_features.get(fi))

    # PP
    r("PP", "P DP" if params.prep_initial else "DP P", 1.0)

    # AdjP
    r("AdjP", "ADJ", 1.0)

    if params.pro_drop:
        lines.append("PRO -> 'PRO' [1.00000000]")

    # ── Terminal rules ────────────────────────────────────────────────────────

    for pos, entries in params.vocab.items():
        if pos == "N":
            continue  # N terminals are emitted below via _pcfg_n_terminal_rules
        if lexicalize and pos == "V":
            continue  # V terminals are baked into per-verb VBAR_Vi/TP rules
        weights = grammar._weights.get(pos, [])
        if not weights or not entries:
            continue
        n = min(len(entries), len(weights))
        ws = [w / sum(weights[:n]) for w in weights[:n]]
        ws[-1] = 1.0 - sum(ws[:-1])
        for entry, w in zip(entries[:n], ws):
            tokens = _compound_tokens(entry, params) if entry.is_compound else [entry.words[0]]
            rhs = " ".join(f"'{t}'" for t in tokens)
            lines.append(f"{pos} -> {rhs} [{w:.8f}]")

    # Generic N terminal rules (used by unrestricted NP)
    _pcfg_n_terminal_rules(grammar, params, lines, "N")

    return "\n".join(lines)
