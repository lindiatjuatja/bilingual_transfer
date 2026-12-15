# Trains a GPT-2 model with a custom tokenizer on interleaved data from two languages.
import fire
import json
import logging
import os
import pathlib
import torch
import wandb

from datasets import disable_caching
from torch.optim import AdamW
from transformers import (
    GPT2LMHeadModel,
    TrainingArguments,
    get_cosine_with_min_lr_schedule_with_warmup,
)

from src.tokenizer import CustomTokenizer
from src.utils import (
    MODELS_DIR,
    get_logger,
    set_all_seeds,
    get_model_checkpoint_steps,
)
from src.train.constants import \
    CHECKPOINTS, CHECKPOINT_STEPS
from src.train.model_configs import get_model_config
from src.train.preprocess import get_tokenized_dataset, LanguageAwareDataCollator
from src.train.trainer import PerLanguageTrainer, SaveAndEvalAtStepsCallback

logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)

log = get_logger(__name__)

# Do not cache datasets to avoid disk space issues
disable_caching()

SUPPORTED_MODES = ["bilingual", "mono-0", "mono-1"]
# Modes:
# "bilingual" : LM on interleaved data, with both parallel and non-parallel samples
# "mono-0" : LM on ONLY data from language 0
# "mono-1" : LM on ONLY data from language 1
MAX_EVAL_SEQUENCES = 1000

def get_model_dir(
    output_dir: str,
    dataset_dir: str,
    model_size: str,
    mode: str,
    seed: int,
):
    dataset_dir = dataset_dir.rstrip('/')
    dataset_dir_name_strings = dataset_dir.split("/")[-2:]
    dataset_dir_name_strings.append(model_size)
    dataset_dir_name_strings.append(f"{mode}_{seed}")
    model_subdir = "/".join(dataset_dir_name_strings)
    return os.path.join(output_dir, model_subdir)


def get_dataset_tags(
    dataset_dir: str
):
    dataset_dir = dataset_dir.rstrip('/')
    data_type = dataset_dir.split("/")[-2]
    dataset_name = os.path.basename(dataset_dir)
    return dataset_name.split("+") + [data_type]


def train(
    seed: int,
    dataset_dir: str,
    mode: str = "bilingual", # one of SUPPORTED_MODES
    output_dir: str = MODELS_DIR,
    num_epochs: int = 1,
    batch_size: int = None, # default: 48 for bilingual, 24 for mono-0 / mono-1 (matches optimizer steps)
    max_length: int = 512,
    log_to_wandb: bool = True,
    continue_from_checkpoint: bool = False,
    save_checkpoints: bool = True,
    max_steps: int = -1, # if > 0, stop training after this many optimizer steps
    run_eval: bool = True, # if False, never evaluate during training (checkpoint saving is unaffected)
    keep_optimizer_states: bool = False, # if False, delete each checkpoint's optimizer.pt once training completes
    model_size: str = "xsmall",
    gradient_accumulation_steps: int = 1,
    tag: str = None,
):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log.info(f"Using device: {device}")

    assert mode in SUPPORTED_MODES, f"Invalid mode: {mode}"
    if batch_size is None:
        batch_size = 48 if mode == "bilingual" else 24
    model_dir = get_model_dir(output_dir, dataset_dir, model_size, mode, seed)
    os.makedirs(model_dir, exist_ok=True)
    log.info(f"Model checkpoints and logs will be saved to {model_dir}")

    # automatically continues training from latest checkpoint
    initial_token_counts = {}
    if continue_from_checkpoint:
        checkpoint_steps = get_model_checkpoint_steps(model_dir)
        if len(checkpoint_steps) == 0:
            continue_from_checkpoint = False
            log.info("No checkpoint found, training from scratch")
        else:
            sorted_steps = sorted(checkpoint_steps)
            max_step = sorted_steps[-1]
            checkpoint_dir = os.path.join(model_dir, f"checkpoint-{max_step}")
            log.info(f"Continuing training from checkpoint: {checkpoint_dir}")
            # Read the last logged token counts (saved in the checkpoint's trainer_state.json)
            # so the resumed run continues from where it left off
            state_path = os.path.join(checkpoint_dir, "trainer_state.json")
            if os.path.exists(state_path):
                with open(state_path) as f:
                    log_history = json.load(f)["log_history"]
                for lang_id in [0, 1]:
                    key = f"num_tokens_lang_{lang_id}"
                    counts = [entry[key] for entry in log_history if entry.get(key) is not None]
                    if counts:
                        initial_token_counts[lang_id] = int(counts[-1])
                log.info(f"Resuming with initial token counts: {initial_token_counts}")
    
    with open(os.path.join(dataset_dir, 'vocab.json'), 'r') as f:
        vocab = json.load(f)["vocab"]

    tokenizer = CustomTokenizer(vocab)
    config = get_model_config(model_size, vocab_size=len(vocab), tokenizer=tokenizer)
    set_all_seeds(seed)
    model = GPT2LMHeadModel(config)

    dataset = get_tokenized_dataset(mode, tokenizer, dataset_dir, max_length, translate=False)
    if mode == "bilingual":
        train_dataset = dataset['train']
        eval_0_dataset = dataset['eval_0'].select(range(min(MAX_EVAL_SEQUENCES, len(dataset['eval_0']))))
        eval_1_dataset = dataset['eval_1'].select(range(min(MAX_EVAL_SEQUENCES, len(dataset['eval_1']))))
        eval_dataset = {
            "lang_0": eval_0_dataset,
            "lang_1": eval_1_dataset,
        }

    elif mode == "mono-0":
        train_dataset = dataset['train']
        eval_dataset = {
            "lang_0": dataset['eval_0'].select(range(min(MAX_EVAL_SEQUENCES, len(dataset['eval_0']))))
        }
    elif mode == "mono-1":
        train_dataset = dataset['train']
        eval_dataset = {
            "lang_1": dataset['eval_1'].select(range(min(MAX_EVAL_SEQUENCES, len(dataset['eval_1']))))
        }

    num_steps = (len(train_dataset) // batch_size) * num_epochs // gradient_accumulation_steps
    log.info(f"Training dataset size: {len(train_dataset)}")
    log.info(f"Total number of training steps: {num_steps}")

    extend_checkpoints = list(range(1000, num_steps + 1, CHECKPOINT_STEPS))
    all_checkpoints = CHECKPOINTS + extend_checkpoints
    if not save_checkpoints:
        all_checkpoints = []
    log.info(f"Checkpoints will be saved at steps: {all_checkpoints}")

    data_collator = LanguageAwareDataCollator(
        tokenizer=tokenizer,
        mlm=False,
    )

    eval_batch_size = max(batch_size // 2, 24)
    if model_size == "medium":
        eval_batch_size = max(batch_size // 2, 16)
    logging.info(f"Evaluation batch size: {eval_batch_size}")

    if log_to_wandb:
        dataset_tags = get_dataset_tags(dataset_dir)
        tags = [mode, model_size] + dataset_tags
        if tag is not None:
            tags.append(tag)
        wandb.init(
            name=f"{mode}_{model_size}_{"+".join(dataset_tags)}_{seed}",
            tags=tags
        )

    training_args = TrainingArguments(
        output_dir=model_dir,
        logging_steps=10,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=eval_batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        seed=seed,

        include_num_input_tokens_seen="non_padding",
        dataloader_num_workers=4,
        dataloader_persistent_workers=True,
        report_to="wandb" if log_to_wandb else "none",
        remove_unused_columns=False,
        save_strategy="no",
        max_steps=max_steps,
    )


    optimizer = AdamW(
        model.parameters(),
        lr=6e-4,
        weight_decay=0.1,
        betas=(0.9, 0.95),
    )

    schedule_steps = min(num_steps, max_steps) if max_steps > 0 else num_steps
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        optimizer,
        num_warmup_steps=500,
        num_training_steps=schedule_steps,
        min_lr=6e-6,
    )

    safety_interval = 1000 if not all_checkpoints else 0
    trainer = PerLanguageTrainer(
        model=model,
        args=training_args,
        optimizers=(optimizer, scheduler),
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=[SaveAndEvalAtStepsCallback(all_checkpoints, tokenizer, model_dir, safety_checkpoint_interval=safety_interval, run_eval=run_eval)],
        initial_token_counts=initial_token_counts,
    )

    log.info("Starting training...")
    trainer.train(resume_from_checkpoint=checkpoint_dir if continue_from_checkpoint else None)

    final_dir = os.path.join(model_dir, f"checkpoint-{trainer.state.global_step}")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)
    log.info(f"Saved final model to {final_dir}")

    with open(os.path.join(model_dir, "complete.txt"), "w") as f:
        pass
    log.info(f"Training complete. Wrote complete.txt to {model_dir}")

    # optimizer.pt (~2/3 of each checkpoint) is only needed to resume training,
    # so drop it once the run is complete; an interrupted run keeps it.
    if not keep_optimizer_states:
        removed = 0
        for optimizer_path in pathlib.Path(model_dir).glob("checkpoint-*/optimizer.pt"):
            optimizer_path.unlink()
            removed += 1
        log.info(f"Removed optimizer.pt from {removed} checkpoint(s) in {model_dir}")


if __name__ == "__main__":
    fire.Fire(train)