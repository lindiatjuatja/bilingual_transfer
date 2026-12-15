# Pretraining

Scripts to build language modeling datasets from two languages and train LMs on them:
1) `build_dataset.py`: assign vocabularies to two languages, then pack their samples into train/eval sequences
2) `train.py`: train a GPT-2 style LM on the dataset, either bilingually or monolingually (baseline)

Requires the `samples_<label>.jsonl` files for both languages from `scripts/pcfg_generation/`.

## Building a dataset
```
uv run --env-file .env scripts/pretrain/build_dataset.py \
    --grammar_name base \
    --language_0 svo \
    --language_1 vos \
    --proportion_shared 0.1
```
Saves to `DATA_DIR/datasets/<grammar_name>/lang_0=<language_0>+lang_1=<language_1>+prop_shared=<proportion_shared>/`:
- `vocab.json`: the token-to-id vocab (`vocab`), plus the mapping from concept tokens to each language's surface tokens (`map_0`, `map_1`)
- `train.jsonl`: packed training sequences (all L0 sequences, then all L1 sequences; shuffled during training)
- `eval_0.jsonl`, `eval_1.jsonl`: packed held-out sequences for each language (parallel across languages)
- `train_indices.csv`, `eval_0_indices.csv`, `eval_1_indices.csv`: the original sample indices packed into each row (and the language id of each training row)

Vocab assignment: a random `proportion_shared` fraction of tokens is shared between languages (prefixed with `?`, e.g. `?N1`); all other tokens are language-specific (no prefix for L0, e.g. `N1`; `!` prefix for L1, e.g. `!N1`). The shared subset is set by `DATASET_CONSTRUCTION_SEED` in `.env`.

Optional args:
- `--context_length`: max tokens per packed sequence (default 512)
- `--train_eval_split`: fraction of samples used for training (default 0.9)
- `--share_singleton_pos`: by default, POS categories with only one item (e.g. a single copula) are never shared, since sharing them would trivially reveal the mapping between vocabularies. Set to `True` to allow sharing them as well (so that `--proportion_shared 1.0` shares every token). Adds a `+share_singleton_pos=True` suffix to the dataset dir name.

## Training
Train a bilingual model:
```
uv run --env-file .env scripts/pretrain/train.py \
    --seed 0 \
    --dataset_dir DATA_DIR/datasets/<grammar_name>/lang_0=svo+lang_1=vos+prop_shared=0.1
```
Train monolingual baselines on the same dataset (filtered by language) with `--mode`:
```
# "mono-0" trains only on L0, "mono-1" trains only on L1
uv run --env-file .env scripts/pretrain/train.py \
    --seed 0 \
    --dataset_dir DATA_DIR/datasets/<grammar_name>/lang_0=svo+lang_1=vos+prop_shared=0.1 \
    --mode mono-1
```
Checkpoints are saved to `MODELS_DIR/<grammar_name>/<dataset_dir_name>/<model_size>/<mode>_<seed>/checkpoint-<step>/` at steps 100, 500 and then every 1000 steps, plus the final step. A `complete.txt` file is written to the run dir once training finishes (later scripts check for it). Losses on each language's eval set are logged to wandb during training (`WANDB_API_KEY` and `WANDB_PROJECT` in `.env`).

Optional args:
- `--model_size`: one of `xxsmall`, `xsmall` (default), `small`, `medium` (see `src/train/model_configs.py`)
- `--batch_size`: default 48 for bilingual and 24 for monolingual, so both modes take the same number of optimizer steps
- `--num_epochs` (default 1), `--max_steps`, `--gradient_accumulation_steps`
- `--continue_from_checkpoint`: resume from the latest checkpoint in the run dir
- `--log_to_wandb` (default True), `--tag`: extra wandb tag
- `--run_eval` (default True), `--save_checkpoints` (default True)
- `--keep_optimizer_states`: by default `optimizer.pt` is deleted from every checkpoint after training completes to save disk space

**Note:** `scripts/evaluate_transfer/language_modeling/` compares bilingual models against `mono-1` baselines. For a bilingual model on `lang_0=A+lang_1=B+prop_shared=p`, it expects `mono-1` models (same seed) trained on `lang_0=A+lang_1=B+prop_shared=0.0` (baseline for L1) and `lang_0=A+lang_1=A+prop_shared=0.0` (baseline for L0).
