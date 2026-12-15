# Fact recall

Scripts to test whether facts learned in one language can be recalled in the other:
1) `construct_facts.py`: construct fact datasets for a language pair
2) `finetune.py`: finetune a bilingual model on the facts and track recall
3) `collect_fact_recall_results.py`: collect recall accuracy across runs, split by whether the query and target are shared
4) `pretrain_concept_freq.py` (optional): count how often each fact concept appears in pretraining data

## Constructing facts
```
uv run --env-file .env scripts/evaluate_transfer/fact_recall/construct_facts.py \
    --grammar_type_config pcfg_configs/grammars/base.cfg \
    --lang_0_config pcfg_configs/languages/svo.cfg \
    --lang_1_config pcfg_configs/languages/vos.cfg \
    --prop_shared [0.0,0.1,0.5,0.8,1.0]
```
Requires the LM dataset for each `prop_shared` (for its `vocab.json`). Facts are simple copular sentences ("PROPN is ADJ") linearized into both languages. They are split into:
- `parallel`: seen in both languages
- `train_0_only`, `train_1_only`: seen in only one language
- `train_1_test_0`, `train_0_test_1`: seen in one language and tested in the other

Each fact also has a prompt and target per language. The target is whichever of PROPN/ADJ comes second: the ADJ in languages with subject-before-verb order (`sv_order = True`) and the PROPN otherwise. Facts are assigned to splits so that each tested target is also seen as a target (with a different context) in the `parallel` facts. Saves `DATA_DIR/fact_exp/<grammar_name>/<dataset_dir_name>/facts.csv`.

Each call also builds a swapped version, where the concepts assigned to each split are swapped (e.g. `train_0_only` ↔ `train_1_only`), so that the L0 → L1 and L1 → L0 directions can be compared fairly. It is saved to `DATA_DIR/fact_exp/<grammar_name>/<dataset_dir_name>+swap_fact_splits=True/facts.csv`.

Optional args:
- `--n_per_group`: number of PROPN/ADJ concepts per group (default 100; the grammar needs at least 4× this many of each)
- `--share_singleton_pos`: use datasets built with `share_singleton_pos=True`

## Finetuning
```
uv run --env-file .env scripts/evaluate_transfer/fact_recall/finetune.py \
    --model_dir MODELS_DIR/<grammar_name>/<dataset_dir_name>/<model_size>/bilingual_<seed>
```
Only bilingual models whose training is complete (model dirs contain a `complete.txt`) are supported. Finetunes the run's final checkpoint twice, one after the other: on the facts, then on the swapped facts (`swap_fact_splits=True`; `construct_facts.py` builds both). Each starts from the same pretrained checkpoint and evaluates recall every `--fact_eval_steps` (default 50) steps, logging accuracy and target log-prob per split and language to wandb.

The model's greedy prediction for every eval prompt at the end of finetuning is saved to `results/fact_recall/eval_logs/<grammar_name>/<model_size>/lang_0=<lang_0>/<dataset_dir_name>/seed=<seed>/fact_eval_final_generations.jsonl` (`fact_eval_final_generations_swap_fact_splits.jsonl` for the swapped facts), and the finetuned models to `MODELS_DIR/finetune_fact/<grammar_name>/<dataset_dir_name>[+swap_fact_splits=True]/<model_size>/bilingual_<seed>/`. Each variant is logged to wandb as its own run by default (`--log_to_wandb`).

Optional args:
- `--num_steps` (default 10000) or `--num_epochs`
- `--batch_size` (default 64), `--learning_rate` (default 5e-5), `--gradient_accumulation_steps`
- `--finetune_seed` (default 0), `--tag`: extra wandb tag

## Collecting results
```
uv run --env-file .env scripts/evaluate_transfer/fact_recall/collect_fact_recall_results.py \
    --grammar_name base
```
Reads every run's `fact_eval_final_generations.jsonl` (the greedy prediction for each eval prompt at the end of finetuning) under `results/fact_recall/eval_logs/` and writes, per grammar and L0, `results/fact_recall/<grammar_name>/lang_0=<lang_0>/fact_recall_results.csv`, with one row per seed.

Each eval prompt has one query token (the PROPN or ADJ in the prompt) and one target token, and either can be shared vocab (`?` prefix) or exclusive to its language. Rows are split by fact `split` × `eval_lang`, `query_shared` and `target_shared` (`True` / `False`, plus `all` for pooled rows). `eval_type` gives the kind of recall: `in_language` (the fact was trained in the eval language), `cross_lingual` (`train_0_test_1` evaluated in L1, `train_1_test_0` in L0) or `untrained` (`train_<i>_only` evaluated in the other language). Columns: `n` (eval prompts), `n_correct`, `gen_acc` (greedy prediction is an accepted target). Runs with `swap_fact_splits=True` are kept separate (`swap_fact_splits` column).

If `results/fact_recall/<grammar_name>/pretrain_concept_freq.csv` exists (see below), it also writes `fact_recall_anchor_query_freq.csv` to the same folder: one row per cross-lingual test prompt per seed, with its query, anchor and target concepts, whether each is shared, whether the target POS differs between L0 and L1, `gen_correct`, and the pretraining counts of the query and anchor (`query_freq`, `anchor_freq`). The anchor is the query of the `parallel` fact (trained in both languages) with the same target, in the eval language.

Optional args:
- `--grammar_name`, `--model_size`: only collect these runs (default: all)
- `--logs_root`, `--output_dir`

## Concept frequency in pretraining data
```
uv run --env-file .env scripts/evaluate_transfer/fact_recall/pretrain_concept_freq.py \
    --grammar_name base \
    --dataset_name lang_0=svo+lang_1=svo+prop_shared=0.0
```
Counts each PROPN and ADJ concept in each language of the dataset's `train.jsonl`. Saves `results/fact_recall/<grammar_name>/pretrain_concept_freq.csv`.
