# POS probing

Scripts to train linear POS probes on one language and test them on both (within- and cross-lingual):
1) `create_probing_dataset.py`: extract representations and POS labels from both languages' eval sets
2) `probe.py`: train and test the probes
3) `collect_pos_probe_results.py`: collect results from all runs into CSVs

Requires `PROBING_DIR` to be set in `.env` (or pass `--output_dir`). In the commands below, `<run_dir>` is a trained model (`MODELS_DIR/<grammar_name>/<dataset_dir_name>/<model_size>/<mode>_<seed>`) and `<dataset_dir>` is the dataset it was trained on (`DATA_DIR/datasets/<grammar_name>/<dataset_dir_name>`).

## Creating probing datasets
```
uv run --env-file .env scripts/evaluate_transfer/probing/create_probing_dataset.py \
    --model_dir <run_dir> \
    --data_dir <dataset_dir>
```
Saves to `PROBING_DIR/<grammar_name>/<dataset_dir_name>/<model_size>/<mode>_<seed>/checkpoint-<step>/`. The two languages' splits are parallel (the same underlying sentences in train and in test).

Optional args:
- `--checkpoint`: checkpoint step to use (default `-1`, the latest; `None` processes all checkpoints)
- `--input_types`: representations to store, any of `hidden` (hidden states), `query`, `key`, `value` (attention vectors). Default `hidden,value`.
- `--num_test_seq`: test lines per language (default 200, ~25k tokens). Use a separate output dir if you change this.
- `--seed`: seed for splitting lines into train/test (default 42)

## Training probes
```
uv run --env-file .env scripts/evaluate_transfer/probing/probe.py \
    --model_dir <run_dir> \
    --data_dir <dataset_dir>
```
For every layer, trains a logistic regression probe on each language and tests it on both. Saves results to `logistic_regression/seed=<seed>/` within the probing dataset dir: a `pos_n=<n>..._probe_results.json` with accuracies per layer, and per-token predictions in `preds/`.

Optional args:
- `--input_types`: probe inputs, any of `hidden`, `query`, `key`, `value` (must have been stored by `create_probing_dataset.py`) and `token_emb`. Default `hidden,value,token_emb`.
- `--num_train_samples`: number of training tokens (default 5000; `None` uses all)
- `--layers`: layers to probe (default: all)
- `--random_control`: probe randomly assigned control labels (each token type gets a fixed random POS) instead of real POS, within language only
- `--exclude_first_sentence`: leave the first sentence of each packed line out of the test sets (default True). Results get a `_nofirst` suffix.
- `--checkpoint` (default `-1`), `--seed` (default 42), `--overwrite`

## Collecting results
```
uv run --env-file .env scripts/evaluate_transfer/probing/collect_pos_probe_results.py \
    --grammar_name base \
    --lang_0 svo
```
Saves `results/probing/<grammar_name>/lang_0=<lang_0>/pos_probe_results_nofirst.csv`, with one row per (run, checkpoint, layer, input type, train language, test language) and columns for accuracy, chance accuracy, macro F1 and per-class accuracy/F1. Classes that behave identically in the grammar are merged before scoring (PROPN + PRON, definite + indefinite DET).

For grammars with lexical subclasses (noun features, verb selectional restrictions or verb transitivity), noun and verb accuracies split by subclass are also saved to `pos_probe_subclass_results_nofirst.csv`.

Optional args:
- `--num_train_samples`: only collect runs with this many training tokens (default 5000; `all` collects every value)
- `--exclude_first_sentence`: collect the `_nofirst` runs (default True)
- `--probe_root` (default `PROBING_DIR`), `--probe_seed` (default 42), `--output_dir` (default `results/probing`)
