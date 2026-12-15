import os
import subprocess
import torch

from transformers import (
    Trainer,
    TrainerCallback,
)

from src.tokenizer import CustomTokenizer
from src.utils import get_logger
from src.train.constants import MAX_TOKENS_SEEN, EVAL_STEPS

log = get_logger(__name__)



class SaveAndEvalAtStepsCallback(TrainerCallback):
    """Custom callback to save and evaluate model at specific training steps."""

    def __init__(
        self,
        save_steps: list[int],
        tokenizer: CustomTokenizer,
        output_dir: str,
        safety_checkpoint_interval: int = 0,
        run_eval: bool = True,
    ):
        """
        Args:
            save_steps: List of steps at which to save the model
            tokenizer: Tokenizer to save alongside the model
            output_dir: Base directory for saving checkpoints
            safety_checkpoint_interval: If > 0, save a rolling checkpoint every N steps
                (only the most recent is kept). Used when save_steps is empty.
            run_eval: If False, never trigger evaluation (checkpoint saving is unaffected).
        """
        self.save_steps = sorted(save_steps)  # Sort steps in ascending order
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.safety_checkpoint_interval = safety_checkpoint_interval
        self.run_eval = run_eval
        self._last_safety_checkpoint_step: int | None = None

    def on_train_begin(self, args, state, control, **kwargs):
        """Called at the beginning of training to save initial model (step 0)."""
        if state.global_step == 0:
            if 0 in self.save_steps:
                control.should_save = True
                log.info(f"Saved initial model at step 0")
                if self.run_eval:
                    control.should_evaluate = True

    def on_step_end(self, args, state, control, **kwargs):
        """Called at the end of each step."""
        if state.global_step in self.save_steps:
            control.should_save = True
            log.info(f"Saved model at step {state.global_step}")
        elif (
            self.safety_checkpoint_interval > 0
            and state.global_step > 0
            and state.global_step % self.safety_checkpoint_interval == 0
        ):
            control.should_save = True
            log.info(f"Saving safety checkpoint at step {state.global_step}")
        # evaluate every 10 steps before global step 100, then every EVAL_STEPS
        if self.run_eval:
            if state.global_step < 100:
                if state.global_step % 10 == 0:
                    control.should_evaluate = True
                    log.info(f"Evaluating model at step {state.global_step}")
            else:
                if state.global_step % EVAL_STEPS == 0:
                    control.should_evaluate = True
                    log.info(f"Evaluating model at step {state.global_step}")
        if state.num_input_tokens_seen >= MAX_TOKENS_SEEN:
            log.info(f"Reached maximum tokens seen: {MAX_TOKENS_SEEN}. Stopping training.")
            control.should_training_stop = True

    def on_save(self, args, state, control, **kwargs):
        """Called after the model is saved. Manages safety checkpoints."""
        if self.safety_checkpoint_interval <= 0:
            return
        if (
            state.global_step > 0
            and state.global_step % self.safety_checkpoint_interval == 0
        ):
            if self._last_safety_checkpoint_step is not None and self._last_safety_checkpoint_step not in self.save_steps:
                prev_dir = os.path.join(
                    self.output_dir,
                    f"checkpoint-{self._last_safety_checkpoint_step}",
                )
                try:
                    if os.path.isdir(prev_dir):
                        subprocess.call(["rm", "-rf", prev_dir])
                        log.info(f"Deleted previous safety checkpoint: {prev_dir}")
                except:
                    log.info(f"Unable to delete previous safety checkpoint: {prev_dir}")
            self._last_safety_checkpoint_step = state.global_step


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------

class PerLanguageTrainer(Trainer):
    """
    Trainer that logs per-language training loss and cumulative token counts.

    Expects batches to contain a "lang_id" field (int tensor, shape [batch]).
    lang_id == -1 is treated as unknown and skipped.
    """

    def __init__(
        self,
        *args,
        initial_token_counts: dict = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._lang_loss_accum: dict = {}    # lang_id -> [per-step mean losses]
        self._lang_tokens_total: dict = dict(initial_token_counts) if initial_token_counts else {}  # lang_id -> cumulative token count

    # ------------------------------------------------------------------
    # Loss computation
    # ------------------------------------------------------------------

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        lang_ids = inputs.pop("lang_id", None)

        outputs = model(**inputs)
        logits = outputs.logits
        labels = inputs.get("labels")

        # Per-sample cross-entropy loss
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none")
        per_token_loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        ).view(shift_labels.size())

        mask = (shift_labels != -100).float()
        per_sample_loss = (
            (per_token_loss * mask).sum(dim=-1)
            / mask.sum(dim=-1).clamp(min=1)
        )
        loss = per_sample_loss.mean()

        # Per-language loss and token accumulation
        if lang_ids is not None:
            tokens_per_sample = mask.sum(dim=-1)
            for lang_id_val in lang_ids.unique().tolist():
                if lang_id_val < 0:
                    continue
                key = int(lang_id_val)
                lang_mask = lang_ids == lang_id_val
                self._lang_loss_accum.setdefault(key, []).append(
                    per_sample_loss[lang_mask].mean().item()
                )
                self._lang_tokens_total[key] = (
                    self._lang_tokens_total.get(key, 0)
                    + int(tokens_per_sample[lang_mask].sum().item())
                )

        return (loss, outputs) if return_outputs else loss

    def log(self, logs: dict, *args, **kwargs):
        """
        Called by HuggingFace Trainer at every logging_steps interval.

        Logs:
          - per-language training loss
          - cumulative per-language token counts
        """
        if "loss" in logs:
            # Per-language loss averaged over the logging window
            for lang_id, losses in self._lang_loss_accum.items():
                if losses:
                    logs[f"loss_lang_{lang_id}"] = sum(losses) / len(losses)
            self._lang_loss_accum.clear()

            # Cumulative token counts
            for lang_id, total in self._lang_tokens_total.items():
                logs[f"num_tokens_lang_{lang_id}"] = total

        super().log(logs, *args, **kwargs)