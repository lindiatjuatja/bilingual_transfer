import json
import os
import pandas as pd
import torch

from datasets import Dataset, DatasetDict, load_dataset
from transformers import (
    DataCollatorForLanguageModeling,
)

from src.tokenizer import CustomTokenizer


class LanguageAwareDataCollator(DataCollatorForLanguageModeling):
    """Data collator that extracts lang_id before padding and reattaches it."""

    def __call__(self, features):
        lang_ids = [f.pop("lang_id", None) for f in features]
        batch = super().__call__(features)
        if any(l is not None for l in lang_ids):
            batch["lang_id"] = torch.tensor(
                [l if l is not None else -1 for l in lang_ids],
                dtype=torch.long,
            )
        return batch


def tokenize_function(examples, tokenizer, max_length=1024):
    """Tokenize the text and prepare for language modeling."""
    # Tokenize the text
    tokenized = tokenizer(
        examples["text"],
        truncation=True,
        padding=False,  # No padding here; handled in data collator
        max_length=max_length,
        return_tensors=None,
    )
    # Preserve lang_id if present (used for per-language loss tracking)
    if "lang_id" in examples:
        tokenized["lang_id"] = examples["lang_id"]
    return tokenized


def get_tokenized_dataset(
    mode: str,
    tokenizer: CustomTokenizer,
    dataset_dir: str,
    max_length: int = 1024,
    translate: bool = True,
) -> Dataset:
    """
    Loads and tokenizes the train and eval datasets in dataset_dir for one training
    mode (bilingual, mono-0 or mono-1): train.jsonl (+ train_indices.csv for lang_id)
    and eval_{0,1}.jsonl.
    """
    def _get_mono_dataset(
        dataset_dir: str,
        lang_id: int,
    ) -> DatasetDict:
        # load the train indices to filter the dataset
        train_path = os.path.join(dataset_dir, 'train.jsonl')
        train_indices_path = os.path.join(dataset_dir, 'train_indices.csv')
        train_indices_df = pd.read_csv(train_indices_path)
        train_indices = train_indices_df[train_indices_df['lang_id'] == lang_id]['row'].tolist()
        with open(train_path, 'r') as f:
            all_train_samples = [json.loads(line) for line in f]
        train_samples = [all_train_samples[i] for i in train_indices]
        train_dataset = Dataset.from_dict({
            "text": [sample['text'] for sample in train_samples],
            "lang_id": [lang_id] * len(train_samples),
        })
        dataset = DatasetDict({"train": train_dataset})
        eval_path = os.path.join(dataset_dir, f'eval_{lang_id}.jsonl')
        assert os.path.exists(eval_path), f"Eval dataset file {eval_path} does not exist."
        eval_dataset = load_dataset('json', data_files={f'eval_{lang_id}': eval_path})[f'eval_{lang_id}']
        dataset[f'eval_{lang_id}'] = eval_dataset
        return dataset
        
    def _add_lang_id_from_indices(dataset: DatasetDict, dataset_dir: str) -> DatasetDict:
        """Add lang_id column to the train split using train_indices.csv if available."""
        train_indices_path = os.path.join(dataset_dir, 'train_indices.csv')
        if not os.path.exists(train_indices_path):
            return dataset
        train_indices_df = pd.read_csv(train_indices_path)
        num_train = len(dataset['train'])
        lang_ids = [-1] * num_train
        for _, row_data in train_indices_df.iterrows():
            row_idx = int(row_data['row'])
            if row_idx < num_train:
                lang_ids[row_idx] = int(row_data['lang_id'])
        dataset['train'] = dataset['train'].add_column('lang_id', lang_ids)
        return dataset

    if mode == "bilingual":
        train_path = os.path.join(dataset_dir, 'train.jsonl')
        eval_0_translate_path = os.path.join(dataset_dir, 'eval_0_translate.jsonl')
        eval_1_translate_path = os.path.join(dataset_dir, 'eval_1_translate.jsonl')
        eval_0_path = os.path.join(dataset_dir, 'eval_0.jsonl')
        eval_1_path = os.path.join(dataset_dir, 'eval_1.jsonl')
        assert os.path.exists(train_path), f"Train dataset file {train_path} does not exist."
        if translate:
            assert os.path.exists(eval_0_translate_path), f"Eval 0 translate dataset file {eval_0_translate_path} does not exist."
            assert os.path.exists(eval_1_translate_path), f"Eval 1 translate dataset file {eval_1_translate_path} does not exist."
        assert os.path.exists(eval_0_path), f"Eval 0 dataset file {eval_0_path} does not exist."
        assert os.path.exists(eval_1_path), f"Eval 1 dataset file {eval_1_path} does not exist."
        if translate:
            datafiles = {
                "train": train_path,
                "eval_translate_0": eval_0_translate_path,
                "eval_translate_1": eval_1_translate_path,
                "eval_0": eval_0_path,
                "eval_1": eval_1_path,
            }
        else:
            datafiles = {
                "train": train_path,
                "eval_0": eval_0_path,
                "eval_1": eval_1_path,
            }
        dataset = load_dataset('json', data_files=datafiles)
        dataset = _add_lang_id_from_indices(dataset, dataset_dir)
    
    elif mode == "mono-0":
        dataset = _get_mono_dataset(dataset_dir, lang_id=0)
    
    elif mode == "mono-1":
        dataset = _get_mono_dataset(dataset_dir, lang_id=1)
    
    else:
        raise ValueError(f"Unsupported mode: {mode!r} (expected bilingual, mono-0 or mono-1)")

    # Tokenize the datasets; keep lang_id if present (used for per-language loss tracking)
    columns_to_remove = [c for c in dataset["train"].column_names if c != "lang_id"]
    tokenized_dataset = dataset.map(
        lambda examples: tokenize_function(examples, tokenizer, max_length),
        batched=True,
        num_proc=4,
        remove_columns=columns_to_remove,
        desc="Tokenizing dataset",
    )
    
    return tokenized_dataset