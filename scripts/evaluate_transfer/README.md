# Evaluating transfer

Scripts to run experiments and analysis on trained LMs, split into four subdirs:
```
├── evaluate_transfer/
│   ├── probing/
│   ├── priming/
│   ├── fact_recall/
│   ├── language_modeling/
```
- `probing/`: linear POS probes, trained on one language and tested on both
- `priming/`: cross-lingual structural priming (active/passive and adjective/relative clause)
- `fact_recall/`: finetune on facts in one language and test recall in the other
- `language_modeling/`: compare bilingual and monolingual LM losses on held-out data

All experiments expect models trained with `scripts/pretrain/train.py`, saved to `MODELS_DIR/<grammar_name>/<dataset_dir_name>/<model_size>/<mode>_<seed>/`. Results are saved under `results/` in the project root.

Each subdir contains a README with additional instructions.
