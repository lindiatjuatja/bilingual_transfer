# Language modeling

Scripts to compare per-token losses of bilingual models with monolingual (`mono-1`) baselines on held-out data:
1) `packed_eval_losses.py`: record per-token losses on the packed eval sets
2) `aggregate_losses.py`: summarize the losses over token subsets, bilingual vs. monolingual

For a bilingual model on `lang_0=A+lang_1=B+prop_shared=p`, the baselines are the **`mono-1`** models (same seed) trained on datasets:
- `lang_0=A+lang_1=B+prop_shared=0.0` (baseline for L1)
- `lang_0=A+lang_1=A+prop_shared=0.0` (baseline for L0)

## Recording per-token losses
```
uv run --env-file .env scripts/evaluate_transfer/language_modeling/packed_eval_losses.py \
    --model_dir MODELS_DIR/<grammar_name>/lang_0=svo+lang_1=vos+prop_shared=0.1
```
`--model_dir` here is the directory holding *all* models trained on one dataset (not a single run): every model size, mode and seed under it is evaluated (which subset of models to evaluate can be filtered, see args below). 

Each model is evaluated on the first 1000 sequences of the eval set of each language it was trained on, packed exactly as in training.

Saves `results/language_modeling/packed_eval_losses/<grammar_name>/<mode>/<model_size>/lang_0=<lang_0>/<dataset_dir_name>/seed=<seed>/checkpoint-<step>/eval_<lang>_token_nll.npz`, with the token ids, losses, original sample index and position within the sample of every token.

Optional args:
- `--model_size`, `--setting` (`bilingual`, `mono-0`, `mono-1`), `--seed`: only evaluate matching runs
- `--final_only`: only evaluate the final checkpoint of completed runs (default True; set to False for every checkpoint)
- `--override`: re-evaluate checkpoints that already have results
- `--max_sequences` (default 1000), `--batch_size` (default 32)

## Aggregating losses
```
uv run --env-file .env scripts/evaluate_transfer/language_modeling/aggregate_losses.py \
    --grammar_name base \
    --model_size xsmall \
    --lang_0 svo
```
Pairs every bilingual run with its same-seed `mono-1` baselines (same checkpoint) and reports, per seed, checkpoint and target (L0 or L1), the token count `n`, the mean per-token loss of each model (`bi_nll`, `mono_nll`) and `delta` = monolingual − bilingual loss (> 0 means the bilingual model is better) over each token subset:
- `all`: every scored token
- `pos=<POS>`: each POS category (N, V, ADJ, ..., punct)
- `sel_class=<class>`: verbs by restricted role (`V[subj+obj]`, `V[subj]`, `V[obj]`, `V[-]`) and nouns with / without a lexical feature (`N[+feat]`, `N[-feat]`)

each split by `vocab_status` = `shared` / `unshared` / `punct`, plus `all` (pooled).

Writes one CSV per L0 / L1 / prop_shared combination, one directory per token filter: `results/language_modeling/<grammar_name>/packed_eval_losses/lang_0=<lang_0>/subset_losses/<token_filter>/lang_0=<l0>+lang_1=<l1>+prop_shared=<p>[+share_singleton_pos=True]_checkpoint-<step>.csv` (override the root with `--output_dir`).

Optional args:
- `--token_filters`: comma-separated subset of `all` and `no_first_no_first_singleton` (drop the first sentence of each packed sequence and the first token from a POS category with a single item). Default: both.
- `--lang_1`, `--prop_shared`: only include these L1s / proportions of shared vocab
- `--share_singleton_pos` (default False), `--checkpoint` (default `-1`, each run's latest)
