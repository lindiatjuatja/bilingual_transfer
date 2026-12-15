"""
Hand-built latent trees for cross-lingual structural priming stimuli.

Each function below constructs a *pair* of TreeNodes that share the same
content concepts (verb/noun/adj indices) but differ only in structure

Fill the returned trees into individual languages with:
    linearize(tree, cfg_params)
"""

from src.grammar import TreeNode


# ─── Shared helpers ────────────────────────────────────────────────────────


def _dp(noun_idx: int, det_def_idx: int, adj_idx: int | None = None) -> TreeNode:
    """DP[DP_def[DET_def, NP[N, (AdjP)]]], e.g. "the (tall) dog"."""
    det = TreeNode("DET_def", pos="DET_def", concept_idx=det_def_idx)
    n = TreeNode("N", pos="N", concept_idx=noun_idx)
    np_children = [(n, "head")]
    if adj_idx is not None:
        adj = TreeNode("ADJ", pos="ADJ", concept_idx=adj_idx)
        adjp = TreeNode("AdjP", [(adj, "head")])
        np_children.append((adjp, "adjunct_adj"))
    np_ = TreeNode("NP", np_children)
    dp_def = TreeNode("DP_def", [(det, "head"), (np_, "comp")])
    return TreeNode("DP", [(dp_def, "head")])


def _wrap_sentence(tp: TreeNode) -> TreeNode:
    """TP -> CP_matrix -> S. CNULL is omitted (as in LatentFactTree/construct_facts.py);
    it's pos="NULL" and contributes no surface tokens, so linearization is unaffected."""
    cp_matrix = TreeNode("CP_matrix", [(tp, "head")])
    return TreeNode("S", [(cp_matrix, "head")])


# ─── Active / passive ──────────────────────────────────────────────────────


def ActivePassiveTrees(
    verb_idx: int,
    agent_idx: int,
    patient_idx: int,
    agent_det_idx: int,
    patient_det_idx: int,
    t_idx: int,
    auxpass_idx: int = 0,
    agt_idx: int = 0,
    include_agent: bool = True,
) -> tuple[TreeNode, TreeNode]:
    v = TreeNode("V", pos="V", concept_idx=verb_idx)
    t = TreeNode("T", pos="T", concept_idx=t_idx)
    agent_np_subj = TreeNode("NP_SUBJ", [(_dp(agent_idx, agent_det_idx), "head")])

    # Active: TP[ agent (spec), TBAR[ T (head), VP[VBAR[V, patient DP (comp)]] (comp) ] (head) ]
    active_vbar = TreeNode("VBAR", [(v, "head"), (_dp(patient_idx, patient_det_idx), "comp")])
    active_vp = TreeNode("VP", [(active_vbar, "head")])
    active_tbar = TreeNode("TBAR", [(t, "head"), (active_vp, "comp")])
    active_tp = TreeNode("TP", [(agent_np_subj, "spec"), (active_tbar, "head")])

    # Passive: TP.spec holds the (demoted) agent
    passive_vbar = TreeNode("VBAR", [(v, "head"), (_dp(patient_idx, patient_det_idx), "comp")])
    passive_vp = TreeNode("VP", [(passive_vbar, "head")])
    aux = TreeNode("AUXPASS", pos="AUXPASS", concept_idx=auxpass_idx)
    auxp_children: list[tuple[TreeNode, str]] = [(aux, "head"), (passive_vp, "comp")]
    if include_agent:
        agt = TreeNode("AGT", pos="AGT", concept_idx=agt_idx)
        auxp_children.append((agt, "agt_marker"))
        passive_spec = agent_np_subj
    else:
        passive_spec = TreeNode("AGT_NULL", pos="NULL", concept_idx=0)
    auxp = TreeNode("AUXP", auxp_children)
    passive_tbar = TreeNode("TBAR", [(t, "head"), (auxp, "comp")])
    passive_tp = TreeNode("TP", [(passive_spec, "spec"), (passive_tbar, "head")])

    return _wrap_sentence(active_tp), _wrap_sentence(passive_tp)


# ─── Adjective / relative-clause modification ──────────────────────────────


def AdjRelClauseTrees(
    pron_idx: int,
    noun_idx: int,
    adj_idx: int,
    det_def_idx: int,
    t_idx: int,
    cop_idx: int = 0,
    rel_idx: int = 0,
) -> tuple[TreeNode, TreeNode]:
    pron = TreeNode("PRON", pos="PRON", concept_idx=pron_idx)
    np_subj = TreeNode("NP_SUBJ", [(pron, "head")])
    t = TreeNode("T", pos="T", concept_idx=t_idx)

    def make_tree(pred_dp: TreeNode) -> TreeNode:
        cop = TreeNode("COP", pos="COP", concept_idx=cop_idx)
        predp = TreeNode("PredP", [(cop, "cop"), (pred_dp, "pred")])
        tbar = TreeNode("TBAR", [(t, "head"), (predp, "comp")])
        tp = TreeNode("TP", [(np_subj, "spec"), (tbar, "head")])
        return _wrap_sentence(tp)

    # Adjective modification: NP -> AdjP N  (adjunct_adj)
    adj_dp = _dp(noun_idx, det_def_idx, adj_idx=adj_idx)
    adj_tree = make_tree(adj_dp)

    # Relative-clause modification: NP -> N CP_rel[REL, PredP[COP, AdjP]]  (adjunct_rc)
    n = TreeNode("N", pos="N", concept_idx=noun_idx)
    rc_adj = TreeNode("ADJ", pos="ADJ", concept_idx=adj_idx)
    rc_adjp = TreeNode("AdjP", [(rc_adj, "head")])
    rc_cop = TreeNode("COP", pos="COP", concept_idx=cop_idx)
    rc_predp = TreeNode("PredP", [(rc_cop, "cop"), (rc_adjp, "pred")])
    rel = TreeNode("REL", pos="REL", concept_idx=rel_idx)
    cp_rel = TreeNode("CP_rel", [(rel, "head"), (rc_predp, "comp")])
    np_ = TreeNode("NP", [(n, "head"), (cp_rel, "adjunct_rc")])
    det = TreeNode("DET_def", pos="DET_def", concept_idx=det_def_idx)
    dp_def = TreeNode("DP_def", [(det, "head"), (np_, "comp")])
    rc_dp = TreeNode("DP", [(dp_def, "head")])
    rc_tree = make_tree(rc_dp)

    return adj_tree, rc_tree
