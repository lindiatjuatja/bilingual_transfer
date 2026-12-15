"""
Fit mixed-effects models of structural priming effects and summarize them.

Reads priming.py's results
    results/priming/logprobs/<grammar>/<size>/lang_0=<l0>/<run dir>/seed=<seed>/checkpoint-<step>/<prime>.json
as one row per (item, model seed, fine-tuning draw, matched/mismatched condition),
with surprisal (nats) before and after priming, and fits lme4 models via R.

CLI (``fire``, runs `sweep`): fit every cell (optionally filtered by language pair,
prop_shared, ...) and save the fixed effects to
    results/priming/<grammar>/pe_model_stats/lang_0=<l0>/share_singleton_pos=<b>/
        <size>_<prime>_checkpoint-<step>.csv
then, from every prime's CSV there, write the priming effect per structure x direction cell to
    results/priming/<grammar>/pe_summary/lang_0=<l0>/share_singleton_pos=<b>/<size>_checkpoint-<step>.csv
"""

import json
import pathlib
import re
import subprocess
import tempfile
from dataclasses import dataclass

import fire
import numpy as np
import pandas as pd

from src.utils import PROJECT_ROOT, get_langs_and_prop_shared_from_dirname

PRIMING_LOGPROBS_DIR = PROJECT_ROOT / "results/priming/logprobs"
PRIMING_RESULTS_DIR = PROJECT_ROOT / "results/priming"
RUN_R_SH = PROJECT_ROOT / "src/tasks/priming/run_r.sh"

_SEED_RE = re.compile(r"^seed=(\d+)$")

# Paired-difference model. 
# All fixed-effect factors are deviation (sum-to-zero), coded as numeric `*_c` columns (see `_add_contrasts`)
# `(Intercept)` is the overall priming effect 
# `subsample_seed` and `item_id` are crossed random intercepts. 
# `seed` (pretrain, n=3) is fixed
PRIMING_EFFECT_FORMULA = (
    "priming_effect ~ structure_c * target_lang_c + seed_c1 + seed_c2"
    " + (1 | subsample_seed) + (1 | item_id)"
)


def _add_contrasts(df: pd.DataFrame) -> pd.DataFrame:
    """Add deviation (sum-to-zero) numeric contrast columns for the model factors.

    Two-level factors -> one +/-0.5 column: `structure_c` and `target_lang_c`
    put the alphabetically-first level at -0.5 (e.g. active -0.5 / passive +0.5,
    adj -0.5 / relclause +0.5, sov -0.5 / svo +0.5). The 3-level pretrain `seed`
    -> `contr.sum` columns `seed_c1`, `seed_c2`
    (seed0 -> (1, 0), seed1 -> (0, 1), seed2 -> (-1, -1)).
    """
    df = df.copy()
    for col in ("structure", "target_lang"):
        if col not in df.columns:
            continue
        levels = sorted(df[col].unique())
        if len(levels) < 2:
            # e.g. target_lang for a same-language pair -- no contrast to code;
            # _prune_formula drops the corresponding term(s).
            continue
        if len(levels) > 2:
            raise ValueError(f"{col} has more than two levels: {levels}")
        df[f"{col}_c"] = df[col].map({levels[0]: -0.5, levels[1]: 0.5}).astype(float)

    if "seed" in df.columns:
        seeds = sorted(df["seed"].unique())
        if len(seeds) != 3:
            raise ValueError(f"expected 3 pretrain seeds for contr.sum coding, got {seeds}")
        codes = {seeds[0]: (1.0, 0.0), seeds[1]: (0.0, 1.0), seeds[2]: (-1.0, -1.0)}
        df["seed_c1"] = df["seed"].map(lambda s: codes[s][0])
        df["seed_c2"] = df["seed"].map(lambda s: codes[s][1])
    return df


def _run_dir_name(lang_0: str, lang_1: str, prop_shared: float, share_singleton_pos: bool) -> str:
    name = f"lang_0={lang_0}+lang_1={lang_1}+prop_shared={prop_shared}"
    if share_singleton_pos:
        name += "+share_singleton_pos=True"
    return name


def _iter_seed_dirs(base_dir: pathlib.Path, run_prefix: str):
    """Yield (seed:int, run_dir) for every model-seed directory of this run."""
    for d in sorted((base_dir / run_prefix).glob("seed=*")):
        if not d.is_dir():
            continue
        m = _SEED_RE.search(d.name)
        if m is None:
            continue
        yield int(m.group(1)), d


def _pick_checkpoint_dir(run_dir: pathlib.Path, checkpoint: int) -> pathlib.Path:
    ckpts = sorted(
        (p for p in run_dir.glob("checkpoint-*") if p.is_dir()),
        key=lambda p: int(p.name.split("-")[-1]),
    )
    if not ckpts:
        raise FileNotFoundError(f"no checkpoint-* directories under {run_dir}")
    if checkpoint is None or checkpoint == -1:
        return ckpts[-1]
    match = [p for p in ckpts if int(p.name.split("-")[-1]) == checkpoint]
    if not match:
        raise FileNotFoundError(f"checkpoint-{checkpoint} not found under {run_dir}")
    return match[0]


def _rows_from_results(results: dict, prime: str, seed: int, checkpoint_step: int):
    """Unroll one <prime>.json (dict keyed by target language) into row dicts."""
    structures = prime.split("_")
    if len(structures) != 2:
        raise ValueError(f"prime {prime!r} does not split into two structures")

    for target_lang, by_structure in results.items():
        for s_idx, test_structure in enumerate(structures):
            other_structure = structures[1 - s_idx]
            sres = by_structure[test_structure]
            orig = sres["orig_logprobs"]
            n_items = len(orig)
            item_ids = [f"{target_lang}_{test_structure}_{i + 1:03d}" for i in range(n_items)]
            pre = [-lp for lp in orig]

            conditions = (
                ("prime_match", "matched", test_structure, s_idx),
                ("prime_mismatch", "mismatched", other_structure, 1 - s_idx),
            )
            for cond_key, condition, finetune_structure, ft_idx in conditions:
                for ss_str, post_logprobs in sorted(sres[cond_key].items(), key=lambda kv: int(kv[0])):
                    ss = int(ss_str)
                    run_k = ss * len(structures) + ft_idx + 1
                    subsample_id = f"run_{run_k:03d}"
                    for i in range(n_items):
                        yield {
                            "item_id": item_ids[i],
                            "target_lang": target_lang,
                            "structure": test_structure,
                            "seed": f"seed{seed}",
                            "checkpoint": checkpoint_step,
                            "subsample_seed": ss,
                            "subsample_id": subsample_id,
                            "finetune_structure": finetune_structure,
                            "condition": condition,
                            "surprisal_pre": pre[i],
                            "surprisal_post": -post_logprobs[i],
                        }


def build_priming_effect_df(
    grammar_name: str,
    model_size: str,
    lang_0: str,
    lang_1: str,
    prop_shared: float,
    prime: str,
    share_singleton_pos: bool = False,
    checkpoint: int = -1,
    require_all_seeds: bool = True,
    logprobs_dir: str | pathlib.Path = PRIMING_LOGPROBS_DIR,
) -> pd.DataFrame:
    """Paired priming-effect DataFrame for one experimental cell: one row per
    tested item x pretrain seed x subsample draw, with
    ``priming_effect = surprisal_post_mismatched - surprisal_post_matched``.

    Args:
        grammar_name / model_size: first two path components under `logprobs_dir`.
        lang_0 / lang_1 / prop_shared / share_singleton_pos: identify the
            language-pair run directory.
        prime: priming setting / JSON basename (``active_passive`` or
            ``adj_relclause``).
        checkpoint: checkpoint step to read; ``-1`` picks the latest.
        require_all_seeds: if False, seed directories missing the ``<prime>.json``
            (or a checkpoint) are skipped instead of raising.
        logprobs_dir: where logprobs from priming exp are saved.

    Returns:
        DataFrame with columns ``item_id, structure, target_lang, seed, checkpoint,
        subsample_seed, surprisal_pre, surprisal_post_matched,
        surprisal_post_mismatched, priming_effect`` + the `_add_contrasts` columns.
    """
    base_dir = pathlib.Path(logprobs_dir) / grammar_name / model_size / f"lang_0={lang_0}"
    run_prefix = _run_dir_name(lang_0, lang_1, prop_shared, share_singleton_pos)

    seed_dirs = list(_iter_seed_dirs(base_dir, run_prefix))
    if not seed_dirs:
        raise FileNotFoundError(
            f"no seed directories matching {run_prefix}/seed=* under {base_dir}"
        )

    # one row per item x seed x subsample draw x matched/mismatched condition
    rows = []
    for seed, run_dir in seed_dirs:
        try:
            ckpt_dir = _pick_checkpoint_dir(run_dir, checkpoint)
        except FileNotFoundError:
            if require_all_seeds:
                raise
            continue
        json_path = ckpt_dir / f"{prime}.json"
        if not json_path.exists():
            if require_all_seeds:
                raise FileNotFoundError(f"{json_path} not found")
            continue
        with open(json_path) as f:
            results = json.load(f)
        ckpt_step = int(ckpt_dir.name.split("-")[-1])
        rows.extend(_rows_from_results(results, prime, seed, ckpt_step))
    if not rows:
        raise FileNotFoundError(f"no {prime}.json found for {run_prefix} under {base_dir}")

    # pair matched / mismatched runs of the same item, seed and draw
    idx = ["item_id", "structure", "target_lang", "seed", "checkpoint",
           "subsample_seed", "surprisal_pre"]
    wide = (
        pd.DataFrame(rows)
        .pivot_table(index=idx, columns="condition", values="surprisal_post")
        .reset_index()
        .rename_axis(columns=None)
    )
    missing = wide[["matched", "mismatched"]].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"{missing.sum()} item/draw cells miss a matched or mismatched value")
    wide = wide.rename(
        columns={"matched": "surprisal_post_matched", "mismatched": "surprisal_post_mismatched"}
    )
    wide["priming_effect"] = wide["surprisal_post_mismatched"] - wide["surprisal_post_matched"]
    wide["subsample_seed"] = wide["subsample_seed"].astype(str)
    return _add_contrasts(wide)


@dataclass
class FitResult:
    """A fitted mixed model's summary (the fields `_fit_rows` reads)."""

    coefs: pd.DataFrame  # indexed by term; columns Estimate, SE, DF, T-stat, P-val
    ranef_var: pd.DataFrame  # indexed by group name (incl. "Residual"); column Std
    warnings: list[str]


def _run_r_batch(manifest: list[dict], td: pathlib.Path) -> dict[str, "FitResult | str"]:
    """Fit every priming exp data in `manifest` using 
    src/tasks/priming/fit_lmer.R via src/tasks/priming/run_r.sh

    Returns a dict of job id -> FitResult the error message string for that job
    """
    manifest_csv = td / "manifest.csv"
    pd.DataFrame(manifest)[["id", "data_csv", "formula", "reml"]].to_csv(manifest_csv, index=False)
    output_dir = td / "r_out"

    subprocess.run([str(RUN_R_SH), str(manifest_csv), str(output_dir)], check=True)

    status = pd.read_csv(output_dir / "status.csv", dtype=str, keep_default_na=False).set_index("id")
    coefs = pd.read_csv(output_dir / "coefs.csv")
    ranef = pd.read_csv(output_dir / "ranef.csv")

    results: dict[str, FitResult | str] = {}
    for job in manifest:
        job_id = job["id"]
        error = status.loc[job_id, "error"]
        if error:
            results[job_id] = error
            continue
        c = (
            coefs[coefs["id"] == job_id]
            .drop(columns="id")
            .set_index("term")
            .rename(columns={"T.stat": "T-stat", "P.val": "P-val"})
        )
        rv = ranef[ranef["id"] == job_id].drop(columns="id").set_index("grp")
        warnings_raw = status.loc[job_id, "warnings"]
        warnings = warnings_raw.split(" ;; ") if warnings_raw else []
        results[job_id] = FitResult(coefs=c, ranef_var=rv, warnings=warnings)
    return results


def _prune_formula(formula: str, data: pd.DataFrame) -> str:
    """Drop fixed-effect terms that reference a missing contrast column (e.g.
    ``target_lang_c`` for a same-language pair) so the formula still fits.
    Random-effect terms ``( ... | ... )`` are left untouched."""
    def has(name: str) -> bool:
        return not (name.endswith("_c") or re.fullmatch(r"seed_c\d", name)) or name in data.columns

    lhs, rhs = (s.strip() for s in formula.split("~", 1))
    kept = []
    for term in (t.strip() for t in rhs.split("+")):
        if term.startswith("("):
            kept.append(term)
            continue
        # keep the crossings (`*`) / interactions (`:`) whose factors all survive
        factors = [f.strip() for f in re.split(r"[*:]", term)]
        surviving = [f for f in factors if all(has(n) for n in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", f))]
        if not surviving:
            continue
        sep = " * " if "*" in term else " : "
        kept.append(sep.join(surviving))
    # de-dup while preserving order (a dropped interaction can leave a bare main effect twice)
    return f"{lhs} ~ " + " + ".join(dict.fromkeys(kept))


def _build_model_data(formula: str | None, require_all_seeds: bool = True, **cell):
    """Return (data, formula) for one cell, ready to fit."""
    data = build_priming_effect_df(require_all_seeds=require_all_seeds, **cell)
    return data, _prune_formula(formula or PRIMING_EFFECT_FORMULA, data)


def discover_priming_cells(
    grammar_name: str | None = None,
    model_size: str | None = None,
    prime: str | None = None,
    logprobs_dir: str | pathlib.Path = PRIMING_LOGPROBS_DIR,
    lang_0=None,
) -> dict:
    logprobs_dir = pathlib.Path(logprobs_dir)
    lang_0 = _as_filter(lang_0)
    cells: dict[tuple, set[int]] = {}
    for run_dir in sorted(logprobs_dir.glob("*/*/lang_0=*/lang_0=*/seed=*")):
        if not run_dir.is_dir():
            continue
        rel = run_dir.relative_to(logprobs_dir).parts
        if len(rel) != 5:
            continue
        g, sz, l0_dir, run_name, seed_name = rel
        if (grammar_name and g != grammar_name) or (model_size and sz != model_size):
            continue
        if lang_0 is not None and l0_dir.removeprefix("lang_0=") not in lang_0:
            continue
        m = _SEED_RE.search(seed_name)
        if m is None:
            continue
        seed = int(m.group(1))
        info = get_langs_and_prop_shared_from_dirname(run_name)
        primes = {
            j.stem
            for ckpt in run_dir.glob("checkpoint-*") if ckpt.is_dir()
            for j in ckpt.glob("*.json")
        }
        for pr in sorted(primes):
            if prime and pr != prime:
                continue
            key = (
                g, sz, info["lang_0"], info["lang_1"],
                info["prop_shared"], info["share_singleton_pos"], pr,
            )
            cells.setdefault(key, set()).add(seed)
    return cells


_CELL_FIELDS = (
    "grammar_name", "model_size", "lang_0", "lang_1",
    "prop_shared", "share_singleton_pos", "prime",
)


def _as_filter(x, cast=None):
    """Normalise a scalar / list / None filter arg to a set (or None)."""
    if x is None:
        return None
    vals = x if isinstance(x, (list, tuple, set)) else [x]
    return {cast(v) if cast else v for v in vals}


def _fit_rows(fitted, meta: dict) -> pd.DataFrame:
    """One row per fixed-effect term (+ random-effect SDs denormalised onto each)."""
    coefs = (
        fitted.coefs.rename_axis("term").reset_index().rename(columns={
            "Estimate": "estimate", "SE": "se", "DF": "dof", "T-stat": "t", "P-val": "p",
        })
    )
    coefs = coefs[[c for c in ["term", "estimate", "se", "dof", "t", "p"]
                  if c in coefs.columns]]
    sds = {f"sd_{grp.lower()}": row["Std"] for grp, row in fitted.ranef_var.iterrows()}
    warns = list(getattr(fitted, "warnings", []) or [])
    for k, v in {**meta, **sds,
                 "converged": not warns,
                 "lmer_warnings": "; ".join(warns),
                 "error": ""}.items():
        coefs[k] = v
    return coefs


def fit_all_priming_effects(
    grammar_name: str | None = None,
    model_size: str | None = None,
    prime: str | None = None,
    lang_0=None,
    lang_1=None,
    prop_shared=None,
    share_singleton_pos: bool | None = None,
    formula: str | None = None,
    checkpoint: int = -1,
    min_seeds: int = 1,
    logprobs_dir: str | pathlib.Path = PRIMING_LOGPROBS_DIR,
    progress: bool = True,
) -> pd.DataFrame:
    """Fit the mixed model for every (language pair x proportion_shared x prime)

    Returns a long DataFrame: identity columns (`_CELL_FIELDS`) + `n_seeds`,
    `n_obs` + one row per model `term` with `estimate, se, dof,
    t, p` + `sd_item_id, sd_subsample_seed, sd_residual, converged,
    lmer_warnings, error`.
    """
    lang_1 = _as_filter(lang_1)
    prop_shared = _as_filter(prop_shared, cast=float)
    ssp = _as_filter(share_singleton_pos, cast=bool)

    cells = discover_priming_cells(grammar_name, model_size, prime, logprobs_dir,
                                   lang_0=lang_0)
    cells = {
        k: v for k, v in sorted(cells.items())
        if (lang_1 is None or k[4] in lang_1)
        and (prop_shared is None or float(k[5]) in prop_shared)
        and (ssp is None or bool(k[6]) in ssp)
    }
    if not cells:
        raise FileNotFoundError("no priming result cells match the given filters")

    # Phase 1: build every cell's DataFrame
    metas: dict[str, dict] = {}
    prebuild_errors: dict[str, str] = {}
    with tempfile.TemporaryDirectory() as td:
        td = pathlib.Path(td)
        manifest = []
        for i, (key, seeds) in enumerate(cells.items(), start=1):
            job_id = f"cell_{i:04d}"
            meta = dict(zip(_CELL_FIELDS, key))
            meta["n_seeds"] = len(seeds)
            metas[job_id] = meta
            tag = (f"{meta['grammar_name']}/{meta['model_size']} "
                   f"{meta['lang_0']}+{meta['lang_1']} prop_shared={meta['prop_shared']} "
                   f"{meta['prime']}")
            if len(seeds) < min_seeds:
                if progress:
                    print(f"[{i}/{len(cells)}] SKIP {tag}: {len(seeds)} < min_seeds={min_seeds}", flush=True)
                continue
            if progress:
                print(f"[{i}/{len(cells)}] {tag} ({len(seeds)} seeds)", flush=True)
            try:
                cell = dict(
                    grammar_name=meta["grammar_name"], model_size=meta["model_size"], lang_0=meta["lang_0"],
                    lang_1=meta["lang_1"], prop_shared=meta["prop_shared"],
                    prime=meta["prime"], share_singleton_pos=meta["share_singleton_pos"],
                    checkpoint=checkpoint, logprobs_dir=logprobs_dir,
                )
                data, fml = _build_model_data(formula, require_all_seeds=False, **cell)
                meta["n_obs"] = len(data)
                ckpts = sorted(set(data["checkpoint"])) if "checkpoint" in data.columns else []
                meta["checkpoint"] = int(ckpts[0]) if len(ckpts) == 1 else (
                    "+".join(map(str, ckpts)) if ckpts else checkpoint)
                data_csv = td / f"{job_id}.csv"
                data.to_csv(data_csv, index=False)
                del data
                manifest.append({"id": job_id, "data_csv": str(data_csv), "formula": fml, "reml": "TRUE"})
            except Exception as e:  # noqa: BLE001 - record and continue the sweep
                if progress:
                    print(f"    FAILED (build): {e!r}", flush=True)
                prebuild_errors[job_id] = repr(e)

        # Phase 2: fit every buildable cell in one R subprocess call
        if progress and manifest:
            print(f"\nfitting {len(manifest)} cell(s) via R ...", flush=True)
        fit_results = _run_r_batch(manifest, td) if manifest else {}

    # Phase 3: assemble one row per (cell, fixed-effect term)
    out = []
    for job_id, meta in metas.items():
        if job_id in prebuild_errors:
            out.append(pd.DataFrame([{**meta, "term": None, "error": prebuild_errors[job_id]}]))
            continue
        if job_id not in fit_results:
            continue  # skipped above for min_seeds
        result = fit_results[job_id]
        if isinstance(result, str):
            if progress:
                print(f"    FAILED ({job_id}): {result}", flush=True)
            out.append(pd.DataFrame([{**meta, "term": None, "error": result}]))
            continue
        rows = _fit_rows(result, meta)
        if progress:
            b0 = rows.loc[rows["term"] == "(Intercept)"]
            if len(b0):
                r = b0.iloc[0]
                print(f"  {job_id}: (Intercept) {r['estimate']:+.4f}  p={r['p']:.2g}"
                      f"{'  [!] '+r['lmer_warnings'] if not r['converged'] else ''}", flush=True)
        out.append(rows)

    df = pd.concat(out, ignore_index=True)
    lead = [*_CELL_FIELDS, "checkpoint", "n_seeds", "n_obs", "term",
            "estimate", "se", "dof", "t", "p",
            "sd_item_id", "sd_subsample_seed", "sd_residual",
            "converged", "lmer_warnings", "error"]
    return df[[c for c in lead if c in df.columns] + [c for c in df.columns if c not in lead]]


def _default_output_csv(grammar_name, model_size, prime, lang_0, share_singleton_pos,
                        checkpoint_label):
    if share_singleton_pos is None or not all([grammar_name, model_size, prime]):
        return None
    if not isinstance(lang_0, str):
        return None
    return (
        PRIMING_RESULTS_DIR / grammar_name / "pe_model_stats" / f"lang_0={lang_0}"
        / f"share_singleton_pos={bool(share_singleton_pos)}" / f"{model_size}_{prime}_{checkpoint_label}.csv"
    )


def _merge_into_csv(new_df: pd.DataFrame, output_csv: pathlib.Path) -> pd.DataFrame:
    if not output_csv.exists():
        return new_df
    old = pd.read_csv(output_csv)
    keys = [c for c in (*_CELL_FIELDS, "checkpoint") if c in new_df.columns and c in old.columns]
    new_cells = set(new_df[keys].astype(str).itertuples(index=False, name=None))
    stale = old[keys].astype(str).apply(tuple, axis=1).isin(new_cells)
    merged = pd.concat([old[~stale], new_df], ignore_index=True)
    sort_cols = [c for c in _CELL_FIELDS if c in merged.columns]
    return merged.sort_values(sort_cols, kind="stable").reset_index(drop=True)


def sweep(
    grammar_name: str = None,
    model_size: str = None,
    prime: str = None,
    lang_0="svo",
    lang_1=None,
    prop_shared=None,
    share_singleton_pos: bool | None = False,
    checkpoint: int = -1,
    min_seeds: int = 1,
    output_csv: str = None,
    save: bool = True,
    append: bool = False,
):
    """Fit the model for every cell under `PRIMING_LOGPROBS_DIR` (optionally filtered)
    and print the priming-effect estimate per cell.

    `--append` merges this run's rows into the target output CSV instead of overwriting
    it, with recomputed matching rows replaced. Use with a filter (e.g. ``--lang_1=<new L1>``) to
    add a language pair without refitting everything already in the file.

    After saving to the default path, `write_summary` builds the structure x
    direction summary.
    """
    df = fit_all_priming_effects(
        grammar_name=grammar_name, model_size=model_size, prime=prime,
        lang_0=lang_0, lang_1=lang_1, prop_shared=prop_shared,
        share_singleton_pos=share_singleton_pos, checkpoint=checkpoint, min_seeds=min_seeds,
    )
    effects = df[df["term"] == "(Intercept)"][[
        "grammar_name", "model_size", "lang_0", "lang_1", "prop_shared",
        "share_singleton_pos", "prime", "n_seeds", "n_obs", "estimate", "se", "p",
        "converged",
    ]]
    print("\n=== priming effect ((Intercept)) per cell ===")
    print(effects.to_string(index=False) if len(effects) else "(no successful fits)")
    failed = df[df["error"].fillna("") != ""]
    if len(failed):
        print(f"\n{len(failed)} cell(s) failed:")
        print(failed[[*_CELL_FIELDS, "error"]].to_string(index=False))
    summary_step = None
    if output_csv is None and save:
        ck = sorted({str(c) for c in df.get("checkpoint", pd.Series(dtype=object)).dropna()})
        ckpt_label = f"checkpoint-{ck[0]}" if len(ck) == 1 else (
            "checkpoint-" + "+".join(ck) if ck else f"checkpoint-{checkpoint}")
        output_csv = _default_output_csv(
            grammar_name, model_size, prime, lang_0, share_singleton_pos, ckpt_label)
        if output_csv is not None and len(ck) == 1:
            summary_step = int(ck[0])
        if output_csv is None:
            print("\n(not saved: pass --output_csv, or pin --grammar_name/"
                  "--model_size/--prime, a single --lang_0, and --share_singleton_pos "
                  "for the default path)")
    if output_csv:
        output_csv = pathlib.Path(output_csv)
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        to_write = _merge_into_csv(df, output_csv) if append else df
        to_write.to_csv(output_csv, index=False)
        if append:
            print(f"\nmerged table -> {output_csv}  ({len(to_write)} rows, "
                  f"{len(df)} from this sweep)")
        else:
            print(f"\nsaved full table -> {output_csv}  ({len(df)} rows)")
    if summary_step is not None:
        write_summary(grammar_name, lang_0, bool(share_singleton_pos), summary_step, model_size)



TABLE_CELL_KEYS = ["grammar_name", "model_size", "prime", "lang_0", "lang_1",
                   "prop_shared", "share_singleton_pos", "checkpoint"]
STRUCTURE_LABELS = {"active_passive": ("active", "passive"), "adj_relclause": ("adj", "relclause")}


def _add_estimate(out: pd.DataFrame, name: str, est, se) -> None:
    """Columns <name>, <name>_se."""
    out[name] = est
    out[f"{name}_se"] = se


def build_structure_direction_table(csvs) -> pd.DataFrame:
    """Priming effect per structure x direction cell (and direction asymmetries)
    from the diff model's fixed effects in `csvs` (pe_model_stats CSVs)."""
    long = pd.concat([pd.read_csv(p) for p in csvs], ignore_index=True)
    long = long[long["term"].notna()]
    est = long.pivot_table(index=TABLE_CELL_KEYS, columns="term", values="estimate")
    se = long.pivot_table(index=TABLE_CELL_KEYS, columns="term", values="se")
    meta = long[long["term"] == "(Intercept)"].set_index(TABLE_CELL_KEYS)[["converged", "n_obs", "n_seeds"]]
    est, se = est.reset_index(), se.reset_index()

    # sign so that + means "more into L0" (target_lang_c puts the alphabetically
    # second level at +0.5; same-language runs: second level = test1 = into L1)
    sign = np.where(est["lang_1"] < est["lang_0"], 1.0, -1.0)
    sign = np.where(est["lang_1"] == est["lang_0"], -1.0, sign)
    b0, s0 = est["(Intercept)"], se["(Intercept)"]
    sc, s_sc = est["structure_c"], se["structure_c"]
    ta, s_ta = sign * est["target_lang_c"], se["target_lang_c"]
    ic, s_ic = sign * est["structure_c:target_lang_c"], se["structure_c:target_lang_c"]

    out = est[TABLE_CELL_KEYS].copy()
    _add_estimate(out, "(Intercept)", b0, s0)
    cell_se = np.sqrt(s0**2 + s_sc**2 / 4 + s_ta**2 / 4 + s_ic**2 / 16)
    out["struct_first_label"] = out["prime"].map(lambda p: STRUCTURE_LABELS[p][0])
    out["struct_second_label"] = out["prime"].map(lambda p: STRUCTURE_LABELS[p][1])
    # structure_c: first structure at -0.5; direction (sign-corrected) into L0 at +0.5
    for s_name, s_sign in (("struct_first", -1), ("struct_second", 1)):
        for d_name, d_sign in (("into_L0", 1), ("into_L1", -1)):
            _add_estimate(out, f"pe_{s_name}_{d_name}",
                          b0 + s_sign * sc / 2 + d_sign * ta / 2 + s_sign * d_sign * ic / 4, cell_se)
    # per-structure direction asymmetry (into L0 - into L1); their difference = int_dir_asym
    diff_se = np.sqrt(s_ta**2 + s_ic**2 / 4)
    _add_estimate(out, "dir_asym_struct_first", ta - ic / 2, diff_se)
    _add_estimate(out, "dir_asym_struct_second", ta + ic / 2, diff_se)
    _add_estimate(out, "dir_asym", ta, s_ta)
    _add_estimate(out, "int_dir_asym", ic, s_ic)
    out = out.join(meta, on=TABLE_CELL_KEYS)
    return out.sort_values(["prime", "lang_1", "prop_shared"]).reset_index(drop=True)


def write_summary(grammar_name: str, lang_0: str, share_singleton_pos: bool,
                  checkpoint: int, model_size: str):
    """Write the structure x direction priming summary (one row per cell) from
    `sweep`'s pe_model_stats CSVs of every prime at `checkpoint`."""
    grammar_dir = PRIMING_RESULTS_DIR / grammar_name
    stats_dir = grammar_dir / "pe_model_stats" / f"lang_0={lang_0}" / f"share_singleton_pos={share_singleton_pos}"
    csvs = sorted(stats_dir.glob(f"{model_size}_*_checkpoint-{checkpoint}.csv"))
    assert csvs, f"no pe_model_stats CSVs for checkpoint {checkpoint} in {stats_dir}"
    table = build_structure_direction_table(csvs)
    out = (grammar_dir / "pe_summary" / f"lang_0={lang_0}" / f"share_singleton_pos={share_singleton_pos}"
           / f"{model_size}_checkpoint-{checkpoint}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    print(f"wrote {len(table)} rows -> {out.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    fire.Fire(sweep)
