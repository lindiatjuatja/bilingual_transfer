"""
Sampling layer for cross-lingual structural priming stimuli.
--------------------------------------------------------------
- Train/test split is per-POS (50/50 by default, train_frac): every
  verb/noun/adjective/pronoun/tense/determiner index belongs to exactly one
  split.
- Content concepts (V, N, ADJ) are drawn without replacement, so each
  appears in at most one sampled sentence. T, DET_def, and PRON are drawn
  with replacement
- Each sample_*_stimuli entry point samples the max possible per split; with
  a 50/50 concept-pool split (the default), train and test come out roughly
  equal in size.
"""

import json
import os
import random
from dataclasses import dataclass
from tqdm import tqdm

from src.grammar import DATASET_SEED, Grammar, TreeNode, tree_from_dict, tree_to_dict
from src.tasks.priming.stimuli_structures import ActivePassiveTrees, AdjRelClauseTrees

Split = str  # "train" | "test"


def _save_stimuli(stimuli: dict[Split, list], path: str, meta: dict) -> None:
    """Write a metadata header line followed by one to_dict() line per stimulus."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(json.dumps({"type": "metadata", **meta}) + "\n")
        for split in ("train", "test"):
            for item in stimuli[split]:
                f.write(json.dumps(item.to_dict()) + "\n")


def _load_stimuli(path: str, cls) -> dict[Split, list]:
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} not found.")
    result: dict[Split, list] = {"train": [], "test": []}
    with open(path) as f:
        meta = json.loads(f.readline())
        if meta.get("type") != "metadata":
            raise ValueError(f"{path} is missing a metadata header. Re-run the sample step to regenerate it.")
        for line in f:
            d = json.loads(line)
            result[d["split"]].append(cls.from_dict(d))
    return result


# ─── Generic pool primitives ───────────────────────────────────────────


class _Pool:
    """Concept indices for one POS within one split.

    Drawn without replacement by default (content POS: verb/noun/adjective),
    so each concept appears in at most one sampled sentence. Pass
    reusable=True for functional/closed-class POS (T/DET_def/PRON) to draw
    with replacement.
    """

    def __init__(self, indices: list[int], reusable: bool = False):
        self.remaining = list(indices)
        self._reusable = reusable

    def has_capacity(self, k: int = 1) -> bool:
        return bool(self.remaining) if self._reusable else len(self.remaining) >= k

    def draw_any(self, rng: random.Random) -> int | None:
        if not self.remaining:
            return None
        idx = rng.choice(self.remaining)
        if not self._reusable:
            self.remaining.remove(idx)
        return idx

    def remove(self, idx: int) -> None:
        if not self._reusable:
            self.remaining.remove(idx)


def _split_pool_indices(
    n: int, rng: random.Random, train_frac: float, reusable: bool
) -> tuple[list[int], list[int]]:
    """
    Partition range(n) into (train, test) index lists.
    """
    indices = list(range(n))
    rng.shuffle(indices)
    if n == 0:
        return [], []
    if n == 1:
        if reusable:
            return indices[:], indices[:]
        return sorted(indices), []
    cut = round(n * train_frac)
    if reusable:
        cut = max(1, min(n - 1, cut))  # keep both splits non-empty
    return sorted(indices[:cut]), sorted(indices[cut:])


def _make_pool(n: int, rng: random.Random, train_frac: float, reusable: bool = False) -> dict[Split, _Pool]:
    train, test = _split_pool_indices(n, rng, train_frac, reusable)
    return {"train": _Pool(train, reusable), "test": _Pool(test, reusable)}


# ─── Active / passive ───────────────────────────────────────────────────────


@dataclass
class ActivePassivePools:
    verb: dict[Split, _Pool]
    noun: dict[Split, _Pool]
    det_def: dict[Split, _Pool]
    tense: dict[Split, _Pool]


def make_active_passive_pools(
    grammar: Grammar,
    rng: random.Random,
    train_frac: float = 0.5,
    include_compound_nouns: bool = False,
) -> ActivePassivePools:
    """Build this alternation's own train/test concept pools.

    Compound noun slots are excluded by default.
    """
    n_noun = grammar.n_noun_concepts if include_compound_nouns else grammar.n_nouns
    return ActivePassivePools(
        verb=_make_pool(grammar.n_verbs, rng, train_frac),
        noun=_make_pool(n_noun, rng, train_frac),
        det_def=_make_pool(grammar.n_det_def, rng, train_frac, reusable=True),
        tense=_make_pool(grammar.n_tenses, rng, train_frac, reusable=True),
    )


@dataclass
class ActivePassiveStimulus:
    split: Split
    verb_idx: int
    agent_idx: int
    patient_idx: int
    agent_det_idx: int
    patient_det_idx: int
    t_idx: int
    active_tree: TreeNode
    passive_tree: TreeNode

    def to_dict(self) -> dict:
        return {
            "split": self.split,
            "verb_idx": self.verb_idx,
            "agent_idx": self.agent_idx,
            "patient_idx": self.patient_idx,
            "agent_det_idx": self.agent_det_idx,
            "patient_det_idx": self.patient_det_idx,
            "t_idx": self.t_idx,
            "active_tree": tree_to_dict(self.active_tree),
            "passive_tree": tree_to_dict(self.passive_tree),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ActivePassiveStimulus":
        return cls(
            split=d["split"],
            verb_idx=d["verb_idx"],
            agent_idx=d["agent_idx"],
            patient_idx=d["patient_idx"],
            agent_det_idx=d["agent_det_idx"],
            patient_det_idx=d["patient_det_idx"],
            t_idx=d["t_idx"],
            active_tree=tree_from_dict(d["active_tree"]),
            passive_tree=tree_from_dict(d["passive_tree"]),
        )


def _draw_agent_patient(
    noun_pool: _Pool,
    rng: random.Random,
    subj_allowed: set[int] | None,
    obj_allowed: set[int] | None,
) -> tuple[int, int] | None:
    """Draw two distinct, not-yet-used noun concepts from noun_pool satisfying
    a verb's subject/object selectional restrictions, or None if the pool
    can't currently supply both (does not mutate the pool on failure)."""
    patients = [i for i in noun_pool.remaining if obj_allowed is None or i in obj_allowed]
    rng.shuffle(patients)
    for patient in patients:
        agents = [
            i for i in noun_pool.remaining
            if i != patient and (subj_allowed is None or i in subj_allowed)
        ]
        if agents:
            agent = rng.choice(agents)
            noun_pool.remove(agent)
            noun_pool.remove(patient)
            return agent, patient
    return None


def sample_active_passive(
    grammar: Grammar,
    pools: ActivePassivePools,
    split: Split,
    rng: random.Random,
    n: int | None = None,
    include_agent: bool = True,
) -> list[ActivePassiveStimulus]:
    """Sample active/passive stimulus pairs from `split`'s concept pools.

    n=None (the default) samples the maximum possible: it keeps drawing
    until no remaining eligible verb can be paired with two distinct,
    restriction-satisfying nouns still left in this alternation's noun pool
    — draws are without replacement. Pass an int to cap the count instead
    (still capped by the same exhaustion condition).
    """
    verb_pool = pools.verb[split]
    noun_pool = pools.noun[split]
    t_pool = pools.tense[split]
    det_pool = pools.det_def[split]

    # t_pool/det_pool are reusable (drawn with replacement)
    if not t_pool.has_capacity() or not det_pool.has_capacity():
        return []

    stimuli: list[ActivePassiveStimulus] = []
    # Upper bound: each stimulus consumes 1 verb + 2 nouns. Selectional
    # restrictions can make the loop stop short of this
    max_possible = min(len(verb_pool.remaining), len(noun_pool.remaining) // 2)
    if n is not None:
        max_possible = min(max_possible, n)

    with tqdm(total=max_possible, desc=f"{split} active/passive", leave=False) as pbar:
        while n is None or len(stimuli) < n:
            eligible_verbs = [
                vi for vi in verb_pool.remaining
                if grammar.verb_transitivity.get(vi, "transitive") != "intransitive"
            ]
            rng.shuffle(eligible_verbs)

            drawn = None
            for vi in eligible_verbs:
                obj_fi = grammar.verb_obj_feature.get(vi)
                subj_fi = grammar.verb_subj_feature.get(vi)
                obj_allowed = set(grammar.noun_features[obj_fi]) if obj_fi is not None else None
                subj_allowed = set(grammar.noun_features[subj_fi]) if subj_fi is not None else None
                pair = _draw_agent_patient(noun_pool, rng, subj_allowed, obj_allowed)
                if pair is not None:
                    drawn = (vi, *pair)
                    break
            if drawn is None:
                break

            verb_idx, agent_idx, patient_idx = drawn
            verb_pool.remove(verb_idx)
            t_idx = t_pool.draw_any(rng)
            agent_det_idx = det_pool.draw_any(rng)
            patient_det_idx = det_pool.draw_any(rng)

            active_tree, passive_tree = ActivePassiveTrees(
                verb_idx=verb_idx,
                agent_idx=agent_idx,
                patient_idx=patient_idx,
                agent_det_idx=agent_det_idx,
                patient_det_idx=patient_det_idx,
                t_idx=t_idx,
                include_agent=include_agent,
            )
            stimuli.append(ActivePassiveStimulus(
                split=split,
                verb_idx=verb_idx,
                agent_idx=agent_idx,
                patient_idx=patient_idx,
                agent_det_idx=agent_det_idx,
                patient_det_idx=patient_det_idx,
                t_idx=t_idx,
                active_tree=active_tree,
                passive_tree=passive_tree,
            ))
            pbar.update(1)
    return stimuli


def sample_active_passive_stimuli(
    grammar: Grammar,
    train_frac: float = 0.5,
    include_agent: bool = True,
    seed: int = DATASET_SEED,
    n: int | None = None,
) -> dict[Split, list[ActivePassiveStimulus]]:
    rng = random.Random(seed)
    pools = make_active_passive_pools(grammar, rng, train_frac=train_frac)
    return {
        split: sample_active_passive(grammar, pools, split, rng, n=n, include_agent=include_agent)
        for split in ("train", "test")
    }


def sample_active_passive_stimuli_to_file(
    grammar: Grammar,
    path: str,
    train_frac: float = 0.5,
    include_agent: bool = True,
    seed: int = DATASET_SEED,
    n: int | None = None,
) -> None:
    """Sample active/passive stimuli once (language-pair independent) and cache to `path`."""
    stimuli = sample_active_passive_stimuli(grammar, train_frac=train_frac, include_agent=include_agent, seed=seed, n=n)
    meta = {"train_frac": train_frac, "include_agent": include_agent, "seed": seed, "n": n}
    _save_stimuli(stimuli, path, meta)


def load_active_passive_stimuli_from_file(path: str) -> dict[Split, list[ActivePassiveStimulus]]:
    return _load_stimuli(path, ActivePassiveStimulus)


# ─── Adjective / relative-clause modification ──────────────────────────────


@dataclass
class AdjRelClausePools:
    pron: dict[Split, _Pool]
    noun: dict[Split, _Pool]
    adj: dict[Split, _Pool]
    det_def: dict[Split, _Pool]
    tense: dict[Split, _Pool]


def make_adj_relclause_pools(
    grammar: Grammar,
    rng: random.Random,
    train_frac: float = 0.5,
    include_compound_nouns: bool = False,
    include_compound_adjs: bool = False,
) -> AdjRelClausePools:
    n_noun = grammar.n_noun_concepts if include_compound_nouns else grammar.n_nouns
    n_adj = grammar.n_adj_concepts if include_compound_adjs else grammar.n_adjs
    return AdjRelClausePools(
        pron=_make_pool(grammar.n_prons, rng, train_frac, reusable=True),
        noun=_make_pool(n_noun, rng, train_frac),
        adj=_make_pool(n_adj, rng, train_frac),
        det_def=_make_pool(grammar.n_det_def, rng, train_frac, reusable=True),
        tense=_make_pool(grammar.n_tenses, rng, train_frac, reusable=True),
    )


@dataclass
class AdjRelClauseStimulus:
    split: Split
    pron_idx: int
    noun_idx: int
    adj_idx: int
    det_def_idx: int
    t_idx: int
    adj_tree: TreeNode
    relclause_tree: TreeNode

    def to_dict(self) -> dict:
        return {
            "split": self.split,
            "pron_idx": self.pron_idx,
            "noun_idx": self.noun_idx,
            "adj_idx": self.adj_idx,
            "det_def_idx": self.det_def_idx,
            "t_idx": self.t_idx,
            "adj_tree": tree_to_dict(self.adj_tree),
            "relclause_tree": tree_to_dict(self.relclause_tree),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "AdjRelClauseStimulus":
        return cls(
            split=d["split"],
            pron_idx=d["pron_idx"],
            noun_idx=d["noun_idx"],
            adj_idx=d["adj_idx"],
            det_def_idx=d["det_def_idx"],
            t_idx=d["t_idx"],
            adj_tree=tree_from_dict(d["adj_tree"]),
            relclause_tree=tree_from_dict(d["relclause_tree"]),
        )


def sample_adj_relclause(
    pools: AdjRelClausePools,
    split: Split,
    rng: random.Random,
    n: int | None = None,
) -> list[AdjRelClauseStimulus]:
    pron_pool = pools.pron[split]
    noun_pool = pools.noun[split]
    adj_pool = pools.adj[split]
    t_pool = pools.tense[split]
    det_pool = pools.det_def[split]

    # t_pool/det_pool/pron_pool are reusable (drawn with replacement)
    if not t_pool.has_capacity() or not det_pool.has_capacity() or not pron_pool.has_capacity():
        return []

    stimuli: list[AdjRelClauseStimulus] = []
    # Upper bound: each stimulus consumes 1 noun + 1 adjective (the pronoun
    # pool is reusable and never depletes).
    max_possible = min(len(noun_pool.remaining), len(adj_pool.remaining))
    if n is not None:
        max_possible = min(max_possible, n)

    with tqdm(total=max_possible, desc=f"{split} adj/relclause", leave=False) as pbar:
        while n is None or len(stimuli) < n:
            if not noun_pool.remaining or not adj_pool.remaining:
                break
            pron_idx = pron_pool.draw_any(rng)
            noun_idx = noun_pool.draw_any(rng)
            adj_idx = adj_pool.draw_any(rng)
            t_idx = t_pool.draw_any(rng)
            det_def_idx = det_pool.draw_any(rng)

            adj_tree, rc_tree = AdjRelClauseTrees(
                pron_idx=pron_idx,
                noun_idx=noun_idx,
                adj_idx=adj_idx,
                det_def_idx=det_def_idx,
                t_idx=t_idx,
            )
            stimuli.append(AdjRelClauseStimulus(
                split=split,
                pron_idx=pron_idx,
                noun_idx=noun_idx,
                adj_idx=adj_idx,
                det_def_idx=det_def_idx,
                t_idx=t_idx,
                adj_tree=adj_tree,
                relclause_tree=rc_tree,
            ))
            pbar.update(1)
    return stimuli


def sample_adj_relclause_stimuli(
    grammar: Grammar,
    train_frac: float = 0.5,
    seed: int = DATASET_SEED,
    n: int | None = None,
) -> dict[Split, list[AdjRelClauseStimulus]]:
    rng = random.Random(seed)
    pools = make_adj_relclause_pools(grammar, rng, train_frac=train_frac)
    return {
        split: sample_adj_relclause(pools, split, rng, n=n)
        for split in ("train", "test")
    }


def sample_adj_relclause_stimuli_to_file(
    grammar: Grammar,
    path: str,
    train_frac: float = 0.5,
    seed: int = DATASET_SEED,
    n: int | None = None,
) -> None:
    """Sample adjective/relative-clause stimuli once (language-pair independent) and cache to `path`."""
    stimuli = sample_adj_relclause_stimuli(grammar, train_frac=train_frac, seed=seed, n=n)
    meta = {"train_frac": train_frac, "seed": seed, "n": n}
    _save_stimuli(stimuli, path, meta)


def load_adj_relclause_stimuli_from_file(path: str) -> dict[Split, list[AdjRelClauseStimulus]]:
    return _load_stimuli(path, AdjRelClauseStimulus)
