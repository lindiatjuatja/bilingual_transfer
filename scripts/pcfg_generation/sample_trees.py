"""
Build a grammar from a config and sample latent trees into
DATA_DIR/grammars/<grammar>/trees.jsonl (grammar params embedded as the first line).
Jobs with disjoint --rng_seed sets can append to the same file.
Next step: generate_language_samples.py.
"""

import configparser
import fcntl
import json
import logging
import os
import random
import re
from multiprocessing import Pool
from typing import Union

import fire
from tqdm import tqdm

from src.grammar import Grammar, tree_max_optional_depth, tree_to_dict
from src.utils import GRAMMAR_DIR, get_logger, safe_append_jsonl

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)

log = get_logger(__name__)



def _parse_grammar_config(config_file: str) -> Grammar:
    """Parse the [grammar] section of a config file and return a Grammar."""
    config = configparser.ConfigParser()
    config.read(config_file)
    return Grammar.from_config_section(config["grammar"])


def _sample_trees_for_seed(
    seed: int,
    grammar: Grammar,
    min_depth: int,
    max_depth: int,
    n_samples_per_depth: int,
    position: int,
) -> list[dict]:
    rng = random.Random(seed)
    samples = []
    depths = list(range(min_depth, max_depth + 1))
    pbar = tqdm(total=len(depths), desc=f"Seed {seed}", position=position, leave=True)

    for d in depths:
        collected = 0
        while collected < n_samples_per_depth:
            tree = grammar.sample(rng=rng, min_depth=d, max_depth=d)
            if tree is None:
                continue
            if d > 2 and tree_max_optional_depth(tree) < 0:
                continue
            samples.append({
                "tree": tree_to_dict(tree),
                "depth": d,
                "rng_seed": seed,
            })
            collected += 1
        pbar.update(1)

    pbar.close()
    return samples


def _sample_trees(
    grammar: Grammar,
    grammar_dict: dict,
    grammar_name: str,
    rng_seed: Union[int, list[int]] = 42,
    min_depth: int = 0,
    max_depth: int = 10,
    n_samples_per_depth: int = 2,
    output_dir: str = GRAMMAR_DIR,
    n_workers: int = 1,
) -> None:
    """Sample latent trees; write grammar metadata header then tree records to trees.jsonl."""
    seeds = [rng_seed] if isinstance(rng_seed, int) else rng_seed
    n_batches = len(seeds) // n_workers + (1 if len(seeds) % n_workers else 0)
    seed_batches = [seeds[i * n_workers:(i + 1) * n_workers] for i in range(n_batches)]
    log.info(f"Sampling trees: {len(seeds)} seeds, {n_workers} workers.")

    samples_dir = os.path.join(output_dir, grammar_name)
    os.makedirs(samples_dir, exist_ok=True)
    trees_path = os.path.join(samples_dir, "trees.jsonl")

    # Write the metadata header only if the file is empty, under an exclusive
    # lock: several sample_trees jobs (same config, disjoint --rng_seed sets) append to the same trees.jsonl, so truncating here would
    # wipe trees a sibling job already wrote. If a header exists it must match.
    # Delete a stale trees.jsonl by hand before regenerating a grammar.
    header = {"type": "metadata", "name": grammar_name, "grammar": grammar_dict}
    with open(trees_path, "a+") as f:
        fcntl.flock(f.fileno(), fcntl.LOCK_EX)
        try:
            f.seek(0)
            first_line = f.readline()
            if not first_line:
                f.write(json.dumps(header) + "\n")
                f.flush()
                os.fsync(f.fileno())
            else:
                existing = json.loads(first_line)
                if existing != json.loads(json.dumps(header)):
                    raise ValueError(
                        f"{trees_path} already has a different metadata header; "
                        "delete it before regenerating this grammar."
                    )
                log.warning(f"{trees_path} exists with a matching header; appending trees.")
        finally:
            fcntl.flock(f.fileno(), fcntl.LOCK_UN)

    def _write_seed_samples(samples: list[dict]) -> None:
        # Runs in the main process, one callback at a time (Pool serializes
        # callbacks internally), so this is safe without an explicit lock.
        safe_append_jsonl(trees_path, samples)
        log.info(f"Saved {len(samples)} trees to {trees_path}")

    def _log_seed_error(exc: BaseException) -> None:
        log.error(f"Worker failed while sampling trees: {exc}")
        raise exc

    for seed_batch in seed_batches:
        with Pool(processes=n_workers) as pool:
            for i, seed in enumerate(seed_batch):
                pool.apply_async(
                    _sample_trees_for_seed,
                    args=(seed, grammar, min_depth, max_depth, n_samples_per_depth, i % n_workers),
                    callback=_write_seed_samples,
                    error_callback=_log_seed_error,
                )
            pool.close()
            pool.join()


def _parse_seeds(rng_seed: Union[int, list[int], tuple[int, ...], str]) -> list[int]:
    """Normalize --rng_seed (int, list/tuple, "a,b,c" or "start-end" inclusive) to a list of ints."""
    if isinstance(rng_seed, int):
        return [rng_seed]
    if isinstance(rng_seed, (list, tuple)):
        return [int(s) for s in rng_seed]
    rng_seed = rng_seed.strip()
    m = re.fullmatch(r"(\d+)-(\d+)", rng_seed)
    if m:
        return list(range(int(m.group(1)), int(m.group(2)) + 1))
    return [int(s) for s in rng_seed.strip("[]").split(",") if s.strip()]


def sample_trees(
    config_file: str,
    rng_seed: Union[int, list[int], tuple[int, ...], str] = "0-47",
    min_depth: int = 2,
    max_depth: int = 8,
    n_samples_per_depth: int = 50000,
    output_dir: str = str(GRAMMAR_DIR),
    n_workers: int = 1,
) -> None:
    """Build a grammar from config and sample latent trees; embed grammar params in trees.jsonl.

    rng_seed: one seed, a list (--rng_seed=[0,1,2] or 0,1,2), or a range "start-end" (inclusive);
        default "0-47", the 48 seeds of the paper's corpus.
    """
    config = configparser.ConfigParser()
    config.read(config_file)
    if config.has_section("samples"):
        raise ValueError(f"{config_file}: sampling params are now CLI args; remove the [samples] section.")

    grammar = _parse_grammar_config(config_file)
    name = config.get("grammar", "grammar_name", fallback=None)
    if name is None:
        raise ValueError("grammar_name must be set in the [grammar] section of the config.")

    _sample_trees(
        grammar=grammar,
        grammar_dict=grammar.to_dict(),
        grammar_name=name,
        rng_seed=_parse_seeds(rng_seed),
        min_depth=min_depth,
        max_depth=max_depth,
        n_samples_per_depth=n_samples_per_depth,
        output_dir=output_dir,
        n_workers=n_workers,
    )


if __name__ == "__main__":
    fire.Fire(sample_trees)
