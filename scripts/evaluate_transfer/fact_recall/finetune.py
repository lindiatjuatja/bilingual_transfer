# Finetunes a pretrained bilingual GPT-2 checkpoint on synthetic fact-recall data.
import fire
import gc
import logging
import math
import os
import torch
import wandb

from transformers import (
    DataCollatorForLanguageModeling,
    GPT2LMHeadModel,
    TrainingArguments,
    get_cosine_with_min_lr_schedule_with_warmup,
)
from torch.optim import AdamW

from src.tasks.fact_recall.dataset import FactBufferDataset, N_FACTS_PER_EXAMPLE, get_exp_name
from src.tasks.fact_recall.trainer import FactEvalCallback, FactRecallTrainer
from src.tokenizer import CustomTokenizer
from src.utils import (
    PROJECT_ROOT,
    FACT_DIR,
    MODELS_DIR,
    get_logger,
    set_all_seeds,
    get_langs_and_prop_shared_from_dirname,
    parse_setting_and_seed,
    get_model_checkpoint_steps,
)


logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%d-%m %H:%M:%S",
    level=logging.INFO,
)

log = get_logger(__name__)

FINETUNED_MODELS_DIR = os.path.join(MODELS_DIR, "finetune_fact")
# per-run fact-recall eval logs, laid out like the priming logprobs (results/priming/logprobs)
FACT_EVAL_LOGS_DIR = PROJECT_ROOT / "results/fact_recall/eval_logs"
# swap_fact_splits -> final generations file in the run's eval log dir
GENERATIONS_FILES = {
    False: "fact_eval_final_generations.jsonl",
    True: "fact_eval_final_generations_swap_fact_splits.jsonl",
}

def _resolve_latest_checkpoint(model_dir: str) -> str:
    """Finds the highest-step checkpoint-N subdir in model_dir, requiring that
    training completed (complete.txt present) so we don't finetune from a
    partial/in-progress checkpoint."""
    complete_path = os.path.join(model_dir, "complete.txt")
    assert os.path.exists(complete_path), (
        f"{model_dir} has no complete.txt"
    )
    checkpoint_steps = get_model_checkpoint_steps(model_dir)
    assert checkpoint_steps, f"No checkpoint-N subdirs found in {model_dir}"
    max_step = max(checkpoint_steps)
    checkpoint_dir = os.path.join(model_dir, f"checkpoint-{max_step}")
    log.info(f"Resolved latest checkpoint in {model_dir}: {checkpoint_dir}")
    return checkpoint_dir


def finetune(
    model_dir: str,
    num_steps: int = 10000,  # paper setting; ignored when num_epochs is given
    num_epochs: float = None,
    output_dir: str = FINETUNED_MODELS_DIR,
    batch_size: int = 64,
    buffer_size: int = 512,
    fact_eval_steps: int = 50,
    eval_prepend_train_prefix: bool = True,
    eval_prefix_seed: int = 0,
    max_length: int = 1024,
    gradient_accumulation_steps: int = 1,
    learning_rate: float = 5e-5,
    finetune_seed: int = 0,
    log_to_wandb: bool = True,
    tag: str = None,
):
    """Finetune the pretrained model twice, one after the other, each from the same
    pretrained checkpoint: on the original fact splits, then on the swapped ones
    (swap_fact_splits=True)."""
    if num_epochs is not None:
        num_steps = None  # derived from num_epochs below
    assert num_steps is not None or num_epochs is not None, (
        "Specify --num_steps or --num_epochs"
    )

    model_dir = model_dir.rstrip("/")
    model_subdir_parts = model_dir.split("/")[-4:]
    grammar_name = model_subdir_parts[0]
    model_info = get_langs_and_prop_shared_from_dirname(model_subdir_parts[1])
    lang_0 = model_info["lang_0"]
    lang_1 = model_info["lang_1"]
    prop_shared = model_info["prop_shared"]
    share_singleton_pos = model_info["share_singleton_pos"]
    size = model_subdir_parts[2]
    setting_and_seed = parse_setting_and_seed(model_subdir_parts[3])
    # eval logs are saved without the training setting, so only bilingual models are finetuned
    if setting_and_seed["setting"] != "bilingual":
        raise ValueError(f"fact recall expects a bilingual model, got setting {setting_and_seed['setting']!r}")
    seed = setting_and_seed["seed"]
    checkpoint_dir = _resolve_latest_checkpoint(model_dir)
    # fail before finetuning if either variant's facts (construct_facts.py) are missing
    for swap_fact_splits in (False, True):
        facts_path = os.path.join(FACT_DIR, grammar_name, get_exp_name(
            lang_0, lang_1, prop_shared, share_singleton_pos, swap_fact_splits), "facts.csv")
        assert os.path.exists(facts_path), f"{facts_path} not found: run construct_facts.py first"

    # Per-run eval log dir, shared by both variants:
    #   results/fact_recall/eval_logs/<grammar>/<size>/lang_0=<l0>/<lang_0=..+lang_1=..+prop_shared=..[+share_singleton_pos=True]>/seed=N/
    # holding fact_eval_final_generations.jsonl and fact_eval_final_generations_swap_fact_splits.jsonl,
    # so collect_fact_recall_results.py can collect straight out of results/.
    share_singleton_pos_suffix = "+share_singleton_pos=True" if share_singleton_pos else ""
    fact_eval_run_dir = FACT_EVAL_LOGS_DIR / grammar_name / size / f"lang_0={lang_0}" / (
        f"lang_0={lang_0}"
        f"+lang_1={lang_1}"
        f"+prop_shared={prop_shared}"
        f"{share_singleton_pos_suffix}"
    ) / f"seed={seed}"
    fact_eval_run_dir.mkdir(parents=True, exist_ok=True)

    for swap_fact_splits in (False, True):
        # finetuned models of the two variants are kept apart
        swap_suffix = "+swap_fact_splits=True" if swap_fact_splits else ""
        finetune_subdir_parts = list(model_subdir_parts)
        finetune_subdir_parts[1] += swap_suffix
        variant_output_dir = os.path.join(output_dir, "/".join(finetune_subdir_parts))
        os.makedirs(variant_output_dir, exist_ok=True)
        log.info(f"Finetuning checkpoint {checkpoint_dir} for fact recall "
                 f"(swap_fact_splits={swap_fact_splits}); saving to {variant_output_dir}")

        set_all_seeds(finetune_seed)
        tokenizer = CustomTokenizer.from_pretrained(checkpoint_dir)
        model = GPT2LMHeadModel.from_pretrained(checkpoint_dir)

        train_dataset = FactBufferDataset(
            grammar_name=grammar_name,
            lang_0=lang_0,
            lang_1=lang_1,
            prop_shared=prop_shared,
            tokenizer=tokenizer,
            buffer_size=buffer_size,
            seed=finetune_seed,
            max_length=max_length,
            share_singleton_pos=share_singleton_pos,
            swap_fact_splits=swap_fact_splits,
        )
        data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

        variant_num_steps = num_steps
        if num_epochs is not None:
            effective_batch_size = batch_size * gradient_accumulation_steps
            facts_per_step = effective_batch_size * N_FACTS_PER_EXAMPLE
            steps_per_epoch = math.ceil(len(train_dataset.facts_df) / facts_per_step)
            variant_num_steps = math.ceil(num_epochs * steps_per_epoch)
            log.info(
                f"num_epochs={num_epochs} -> steps_per_epoch={steps_per_epoch}, num_steps={variant_num_steps}"
            )

        if log_to_wandb:
            tags = ["fact_recall", grammar_name, f"lang_0={lang_0}", f"lang_1={lang_1}", f"prop_shared={prop_shared}", "bilingual", size]
            if share_singleton_pos:
                tags.append("share_singleton_pos=True")
            if swap_fact_splits:
                tags.append("swap_fact_splits=True")
            if tag is not None:
                tags.append(tag)
            wandb.init(name=f"fact_recall_{lang_0}+{lang_1}+{prop_shared}{swap_suffix}_{seed}", tags=tags)

        training_args = TrainingArguments(
            output_dir=variant_output_dir,
            logging_steps=10,
            max_steps=variant_num_steps,
            per_device_train_batch_size=batch_size,
            gradient_accumulation_steps=gradient_accumulation_steps,
            seed=seed,
            dataloader_num_workers=0,  # a single background producer thread already fills the buffer
            remove_unused_columns=False,
            report_to="wandb" if log_to_wandb else "none",
            save_strategy="no",
        )

        optimizer = AdamW(model.parameters(), lr=learning_rate, weight_decay=0.1, betas=(0.9, 0.95))
        scheduler = get_cosine_with_min_lr_schedule_with_warmup(
            optimizer,
            num_warmup_steps=min(100, variant_num_steps // 10),
            num_training_steps=variant_num_steps,
            min_lr=learning_rate / 100,
        )

        trainer = FactRecallTrainer(
            model=model,
            args=training_args,
            optimizers=(optimizer, scheduler),
            train_dataset=train_dataset,
            processing_class=tokenizer,
            data_collator=data_collator,
            callbacks=[FactEvalCallback(
                train_dataset.facts_df,
                tokenizer,
                fact_eval_steps,
                str(fact_eval_run_dir),
                generations_filename=GENERATIONS_FILES[swap_fact_splits],
                prepend_train_prefix=eval_prepend_train_prefix,
                prefix_seed=eval_prefix_seed,
            )],
        )

        log.info("Starting fact-recall finetuning...")
        trainer.train()

        final_dir = os.path.join(variant_output_dir, f"checkpoint-{trainer.state.global_step}")
        trainer.save_model(final_dir)
        tokenizer.save_pretrained(final_dir)
        log.info(f"Saved final model to {final_dir}")

        with open(os.path.join(variant_output_dir, "complete.txt"), "w") as f:
            pass
        log.info(f"Finetuning complete. Wrote complete.txt to {variant_output_dir}")

        if log_to_wandb:
            wandb.finish()
        # free the first variant's model / optimizer before loading the next
        del trainer, model, optimizer, scheduler, train_dataset
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    fire.Fire(finetune)
