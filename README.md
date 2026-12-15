# Tracing cross-lingual transfer in LMs with artificial languages

This repository contains code to reproduce experiments from "Cross-lingual transfer grows from the overlapping leaves of flattened syntax trees" by Tjuatja et al. (2026).
___

## Setup
First create a `.env` file in the project root. A template is provided in `.env.template`. 

This project uses [uv](https://docs.astral.sh/uv/) for dependency management. To create an environment with the necessary dependencies, first install uv and then run `uv sync`.
___

## Organization
### Running experiments
The two relevant directories for running experiments are:
1) `pcfg_configs/`: Config files to specify artificial language parameters. This is further divided into `languages` (which parameters specific to word order) and `grammars` (all other parameters, e.g. lexicon). Config files should follow `.ini` format. 
2) `scripts/`: Scripts to run experiments are further divided into four subdirs (numbered by dependency):
```
├── scripts/
│   ├── (3) evaluate_transfer/
│   ├── (1) pcfg_generation/ 
│   ├── (2a) pretrain/
│   ├── (2b) similarity_metrics/
```
- (1) `pcfg_generation/` contains code to generate a) unordered trees based on a grammar config and b) linearize unordered trees into sentences based on a language config
- (2a) `pretrain/` contains code to build datasets and train LMs (bilingual and monolingual baselines) 
- (2b) `similarity_metrics/` contains code to calculate syntactic similarity metrics between languages
- (3) `evaluate_transfer/` contains code to run experiments and analysis for POS probing, structural priming, factual recall, and language modeling

Each subdir contains a README with additional instructions.

### Outputs and visualizations
Exeperimental results and summaries are saved to `results/`. To create visualizations from the paper, see `visualization/` (figures are saved to `figures/`).
___

## Example pipeline for training LMs on languages A and B
### PCFG Generation
```
# First generate unordered trees
uv run --env-file .env scripts/pcfg_generation/sample_trees.py --config_file <grammar_config>

# Then linearize trees into parallel sentences in languages A and B
# grammar_name is specified in the grammar config
uv run --env-file .env scripts/pcfg_generation/generate_language_samples.py --grammar_name <name> --language_config <config_A> 
uv run --env-file .env scripts/pcfg_generation/generate_language_samples.py --grammar_name <name> --language_config <config_B> 
```
### Model training
Create the language modeling dataset 
```
# Set the proportion of shared vocab items with "proportion_shared" arg
uv run --env-file .env scripts/pretrain/build_dataset.py \
    --grammar_name <name> \
    --language_0 A \
    --language_1 B \
    --proportion_shared 0.1
# Dataset should be saved to DATA_DIR/datasets/<grammar_name>/lang_0=A+lang_1=B+prop_shared=0.1
```

Train a bilingual model on this dataset
```
uv run --env-file .env scripts/pretrain/train.py \
    --seed 0 \
    --dataset_dir DATA_DIR/datasets/<grammar_name>/lang_0=A+lang_1=B+prop_shared=0.1
```
To train a monolingual baseline using the same data (filtered by lang)
```
# Set the "mode" parameter to "mono-0" (monolingual on L0) or "mono-1" (L1)
uv run --env-file .env scripts/pretrain/train.py \
    --seed 0 \
    --dataset_dir DATA_DIR/datasets/<grammar_name>/lang_0=A+lang_1=B+prop_shared=0.1 \
    --mode mono-0

uv run --env-file .env scripts/pretrain/train.py \
    --seed 0 \
    --dataset_dir DATA_DIR/datasets/<grammar_name>/lang_0=A+lang_1=B+prop_shared=0.1 \
    --mode mono-1
```