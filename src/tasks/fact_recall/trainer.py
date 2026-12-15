import os

from collections import defaultdict

import numpy as np
import pandas as pd
import torch
import wandb

from transformers import Trainer, TrainerCallback

from src.tasks.fact_recall.dataset import ELIGIBLE_SPLITS
from src.utils import get_logger, safe_append_jsonl

log = get_logger(__name__)


class FactRecallTrainer(Trainer):
    """
    Trainer for fact-recall finetuning using a FactBufferDataset.
    """

    def get_train_dataloader(self) -> torch.utils.data.DataLoader:
        return torch.utils.data.DataLoader(
            self.train_dataset,
            batch_size=self.args.per_device_train_batch_size,
            collate_fn=self.data_collator,
            num_workers=self.args.dataloader_num_workers,
            pin_memory=self.args.dataloader_pin_memory,
        )


class FactEvalCallback(TrainerCallback):
    def __init__(
        self,
        facts_df: pd.DataFrame,
        tokenizer,
        eval_steps: int,
        log_dir: str,
        generations_filename: str = "fact_eval_final_generations.jsonl",
        prepend_train_prefix: bool = True,
        prefix_seed: int = 0,
    ):
        self.eval_steps = eval_steps
        self.tokenizer = tokenizer
        os.makedirs(log_dir, exist_ok=True)
        self.generations_path = os.path.join(log_dir, generations_filename)
        if os.path.exists(self.generations_path):
            os.remove(self.generations_path)
        self._last_eval_step = None

        valid_targets = {0: {}, 1: {}}
        for _, row in facts_df.iterrows():
            for lang_id in (0, 1):
                if row["split"] not in ELIGIBLE_SPLITS[lang_id]:
                    continue
                target_id = self._target_token_id(row[f"target_surface_{lang_id}"])
                valid_targets[lang_id].setdefault(row[f"prompt_{lang_id}"], set()).add(target_id)

        prefix_rows = self._pick_prefix_rows(facts_df, prefix_seed) if prepend_train_prefix else None

        self._examples = []
        for fact_idx, (_, row) in enumerate(facts_df.iterrows()):
            prefix_row = prefix_rows[fact_idx] if prefix_rows is not None else None
            for lang_id in (0, 1):
                prefix_text = "" if prefix_row is None else str(prefix_row[f"text_{lang_id}"]).strip()
                prompt_text = row[f"prompt_{lang_id}"]
                model_input = f"{prefix_text} {prompt_text}".strip() if prefix_text else prompt_text
                prompt_ids = self._tokenize_ids(model_input)
                target_id = self._target_token_id(row[f"target_surface_{lang_id}"])
                accept_ids = set(valid_targets[lang_id].get(row[f"prompt_{lang_id}"], set()))
                accept_ids.add(target_id)
                self._examples.append({
                    "fact_idx": fact_idx,
                    "split": row["split"],
                    "lang_id": lang_id,
                    "target_type": row[f"target_type_{lang_id}"],
                    "prompt_ids": prompt_ids,
                    "target_id": target_id,
                    "accept_ids": accept_ids,
                    "prefix_text": prefix_text,
                    "prompt_text": prompt_text,
                    "model_input": model_input,
                    "target_surface": row[f"target_surface_{lang_id}"],
                    "accept_surfaces": sorted(self.tokenizer.decode([i]) for i in accept_ids),
                })

    @staticmethod
    def _pick_prefix_rows(facts_df: pd.DataFrame, seed: int) -> list:
        """One fixed prefix fact per eval fact, sampled (seeded) from the
        `parallel` split -- the only split both languages train on -- never the
        eval fact itself. Returns a list aligned with facts_df row order."""
        parallel = facts_df[facts_df["split"] == "parallel"].reset_index(drop=True)
        assert len(parallel) > 0, (
            "prepend_train_prefix needs at least one `parallel`-split fact to draw "
            "prefixes from"
        )
        rng = np.random.default_rng(seed)
        rows = []
        for _, row in facts_df.iterrows():
            while True:
                j = int(rng.integers(0, len(parallel)))
                cand = parallel.iloc[j]
                same_fact = cand["text_0"] == row["text_0"] and cand["text_1"] == row["text_1"]
                if not same_fact or len(parallel) == 1:
                    break
            rows.append(cand)
        return rows

    def _tokenize_ids(self, text: str) -> torch.Tensor:
        ids = self.tokenizer(text, return_tensors=None)["input_ids"]
        if not ids:
            ids = [self.tokenizer.eos_token_id]
        return torch.tensor([ids], dtype=torch.long)

    def _target_token_id(self, text: str) -> int:
        ids = self.tokenizer(text, return_tensors=None)["input_ids"]
        assert len(ids) == 1, f"target surface {text!r} is not a single token: {ids}"
        return ids[0]

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if self.eval_steps <= 0 or state.global_step % self.eval_steps != 0:
            return control
        self._run_eval(model, state.global_step)
        return control

    def on_train_end(self, args, state, control, model=None, **kwargs):
        # final eval, dumping the model's greedy prediction per eval prompt
        self._run_eval(model or kwargs.get("model"), state.global_step, save_generations=True)
        return control

    def _run_eval(self, model, step: int, save_generations: bool = False):
        device = next(model.parameters()).device
        was_training = model.training
        model.eval()

        # (split, lang_id) -> running [n, n_correct, sum_target_logprob]
        agg = defaultdict(lambda: [0, 0, 0.0])
        gen_rows = []
        with torch.no_grad():
            for ex in self._examples:
                prompt_ids = ex["prompt_ids"].to(device)
                next_logits = model(prompt_ids).logits[0, -1, :]
                next_log_probs = torch.log_softmax(next_logits, dim=-1)
                target_logprob = next_log_probs[ex["target_id"]].item()
                greedy_id = int(next_logits.argmax().item())
                gen_correct = greedy_id in ex["accept_ids"]

                bucket = agg[(ex["split"], ex["lang_id"])]
                bucket[0] += 1
                bucket[1] += int(gen_correct)
                bucket[2] += target_logprob

                if save_generations:
                    gen_rows.append({
                        "step": step,
                        "fact_idx": ex["fact_idx"],
                        "split": ex["split"],
                        "lang_id": ex["lang_id"],
                        "target_type": ex["target_type"],
                        "prefix": ex["prefix_text"],
                        "prompt": ex["prompt_text"],
                        "model_input": ex["model_input"],
                        "target_surface": ex["target_surface"],
                        "accept_surfaces": ex["accept_surfaces"],
                        "generation": self.tokenizer.decode([greedy_id]),
                        "gen_correct": int(gen_correct),
                    })

        if was_training:
            model.train()

        if save_generations:
            safe_append_jsonl(self.generations_path, gen_rows)

        # the final eval (on_train_end) may land on a step on_step_end already
        # evaluated; don't re-log it to wandb
        new_step = step != self._last_eval_step
        self._last_eval_step = step
        if not new_step or wandb.run is None:
            return
        metrics = {}
        for (split, lang_id), (n, n_correct, sum_target_logprob) in agg.items():
            key = f"{split}/lang{lang_id}"
            metrics[f"fact_recall/gen_acc/{key}"] = n_correct / n
            metrics[f"fact_recall/adj_logprob/{key}"] = sum_target_logprob / n
        wandb.log(metrics, step=step)
