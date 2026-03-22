"""
Engine for finetuning S4D on BlEmoRe.

Loss strategy
─────────────
BlEmoreLoss = λ_kl  * KL(log_softmax(logits) ‖ soft_labels)
            + λ_skl * KL(log_softmax(logits) ‖ smoothed_soft_labels)

  • Standard KL  – preserves exact blend distribution (e.g. 70/30 vs 30/70).
  • Smoothed KL  – spreads ε probability across all 6 classes so the model
                   never becomes infinitely confident on single-emotion samples.

Training schedule
─────────────────
Full unfreeze from epoch 0 with differential LRs:
  backbone params  → lr * lr_backbone_scale  (e.g. 1e-5 * 0.1 = 1e-6)
  MoE + head       → lr                      (e.g. 1e-4)
"""

import math
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Iterable, Optional, Dict
from timm.utils import ModelEma

from blemore_accuracy import compute_blemore_metrics
from blemore_postprocessing import grid_search_thresholds, BLEMORE_EMOTIONS


# ─── Loss ─────────────────────────────────────────────────────────────────────

class BlEmoreLoss(nn.Module):
    """
    Combined loss for BlEmoRe soft-label training.

    L = lambda_kl  * KL(pred || target)
      + lambda_skl * KL(pred || smoothed_target)

    Standard KL preserves the exact blend ratio signal (70/30 vs 30/70).
    Smoothed KL adds a small uniform floor to every class so the model
    cannot become infinitely confident on single-emotion samples.

    Args:
        lambda_kl   : weight for standard KL term
        lambda_skl  : weight for label-smoothed KL term
        smoothing   : epsilon for label smoothing (spread across C classes)
        num_classes : C = 6 for BlEmoRe
    """
    def __init__(
        self,
        lambda_kl:   float = 1.0,
        lambda_skl:  float = 0.5,
        smoothing:   float = 0.1,
        num_classes: int   = 6,
    ):
        super().__init__()
        self.lambda_kl   = lambda_kl
        self.lambda_skl  = lambda_skl
        self.smoothing   = smoothing
        self.num_classes = num_classes
        self._uniform    = 1.0 / num_classes

    def _smooth(self, target: torch.Tensor) -> torch.Tensor:
        """
        Mix soft labels with a uniform distribution:
            smoothed = (1 - eps) * target + eps * (1/C)
        Result still sums to 1 per sample.
        """
        return (1.0 - self.smoothing) * target + self.smoothing * self._uniform

    def forward(self, output: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if output.shape != target.shape:
            raise RuntimeError(
                f"[BlEmoreLoss] shape mismatch: "
                f"output={tuple(output.shape)}, target={tuple(target.shape)}. "
                f"nb_classes={self.num_classes} vs label dim={target.shape[-1]}"
            )

        log_probs = F.log_softmax(output, dim=-1)
        loss = torch.tensor(0.0, device=output.device, dtype=output.dtype)

        if self.lambda_kl > 0:
            loss = loss + self.lambda_kl * F.kl_div(
                log_probs, target, reduction='batchmean'
            )

        if self.lambda_skl > 0:
            loss = loss + self.lambda_skl * F.kl_div(
                log_probs, self._smooth(target), reduction='batchmean'
            )

        return loss

    def extra_repr(self) -> str:
        return (f"lambda_kl={self.lambda_kl}, lambda_skl={self.lambda_skl}, "
                f"smoothing={self.smoothing}, C={self.num_classes}")


# ─── Model forward helper ─────────────────────────────────────────────────────

def _forward(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """
    Unified forward for S4D vitmoe.
    Always returns logits (B, C), handling both plain tensor
    and (logits, features) tuple return signatures.
    """
    result = model(x)
    if isinstance(result, (tuple, list)):
        return result[0]
    return result


# ─── Training ─────────────────────────────────────────────────────────────────

def train_one_epoch_blemore(
    model:       nn.Module,
    model2,                          # API compat – not used
    criterion:   nn.Module,          # BlEmoreLoss instance
    data_loader: Iterable,
    optimizer:   torch.optim.Optimizer,
    device:      torch.device,
    epoch:       int,
    loss_scaler,
    max_norm:    float = 1.0,
    model_ema:   Optional[ModelEma] = None,
    log_writer   = None,
    start_steps: int   = 0,
    lr_schedule_values  = None,
    wd_schedule_values  = None,
    num_training_steps_per_epoch: Optional[int] = None,
    update_freq: int   = 1,
):
    model.train(True)
    total_loss  = 0.0
    num_batches = 0

    for data_iter_step, batch in enumerate(data_loader):
        samples, targets = batch[0], batch[1]

        step = data_iter_step // update_freq
        if num_training_steps_per_epoch and step >= num_training_steps_per_epoch:
            continue
        it = start_steps + step

        # ── Per-step LR / WD update ─────────────────────────────────────────
        if data_iter_step % update_freq == 0:
            if lr_schedule_values is not None:
                for pg in optimizer.param_groups:
                    # lr_scale < 1 for backbone groups → lower absolute LR
                    pg["lr"] = lr_schedule_values[it] * pg.get("lr_scale", 1.0)
            if wd_schedule_values is not None:
                for pg in optimizer.param_groups:
                    if pg.get("weight_decay", 0) > 0:
                        pg["weight_decay"] = wd_schedule_values[it]

        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)   # (B, 6) soft labels

        # ── Forward ─────────────────────────────────────────────────────────
        with torch.cuda.amp.autocast():
            outputs = _forward(model, samples)             # (B, 6)
            loss    = criterion(outputs, targets)

        loss_value = loss.item()
        if not math.isfinite(loss_value):
            print(f"Loss is {loss_value}, stopping training")
            sys.exit(1)

        # ── Backward ────────────────────────────────────────────────────────
        loss = loss / update_freq

        if loss_scaler is not None:
            loss_scaler.scale(loss).backward()
            if (data_iter_step + 1) % update_freq == 0:
                if max_norm > 0:
                    loss_scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                loss_scaler.step(optimizer)
                loss_scaler.update()
                optimizer.zero_grad()
                if model_ema is not None:
                    model_ema.update(model)
        else:
            loss.backward()
            if (data_iter_step + 1) % update_freq == 0:
                if max_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                optimizer.step()
                optimizer.zero_grad()
                if model_ema is not None:
                    model_ema.update(model)

        torch.cuda.synchronize()
        total_loss  += loss_value
        num_batches += 1

        if data_iter_step % 10 == 0:
            lr_str = " | ".join(
                f"{pg.get('name', f'grp{i}')}={pg['lr']:.2e}"
                for i, pg in enumerate(optimizer.param_groups)
            )
            print(f"  Step [{data_iter_step:4d}/{len(data_loader)}]  "
                  f"Loss: {loss_value:.4f}  LR: [{lr_str}]")

    avg_loss = total_loss / max(num_batches, 1)
    print(f"  Epoch {epoch} avg train loss: {avg_loss:.4f}")
    return {'loss': avg_loss}


# ─── Validation ───────────────────────────────────────────────────────────────

@torch.no_grad()
def validate_blemore(
    data_loader,
    model:       nn.Module,
    model2,
    device:      torch.device,
    val_samples,
    criterion:   Optional[nn.Module] = None,
) -> Dict:
    """
    Validate on BlEmoRe: accumulate multi-clip probs per filename,
    grid-search decision thresholds, compute ACC_presence + ACC_salience.

    Follows the official BlEmoRe trainer exactly:
      1. Collect per-filename softmax probabilities (average across clips).
      2. Call grid_search_thresholds() which internally:
           a. Masks to top-2 per row (get_top_2_predictions)
           b. Sweeps alpha in linspace(0.05, 0.95, 20)
                      beta  in linspace(0.05, 0.95, 20)
           c. Selects (alpha, beta) maximising 0.5*presence + 0.5*salience
      3. Returns val_score = 0.5*presence + 0.5*salience for model selection.

    Val loader yields: (video, soft_label, filename, segment_idx, crop_idx)
    """
    model.eval()

    # Val loss uses pure KL (no smoothing) for comparability across epochs
    _val_crit = BlEmoreLoss(lambda_kl=1.0, lambda_skl=0.0,
                            smoothing=0.0, num_classes=6)

    all_probs: Dict[str, list] = {}
    total_loss  = 0.0
    num_batches = 0

    for batch in data_loader:
        if len(batch) == 5:
            videos, targets, filenames, seg_nb, crop_nb = batch
        else:
            videos, targets = batch[0], batch[1]
            filenames = None

        videos      = videos.to(device, non_blocking=True)
        targets_dev = targets.to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            outputs = _forward(model, videos)
            loss    = _val_crit(outputs, targets_dev)

        total_loss  += loss.item()
        num_batches += 1

        probs = F.softmax(outputs, dim=-1).cpu().numpy()   # (B, 6)

        if filenames is not None:
            for i, fname in enumerate(filenames):
                all_probs.setdefault(fname, []).append(probs[i])
        else:
            # fallback: match by order
            batch_start = (num_batches - 1) * videos.shape[0]
            for i in range(videos.shape[0]):
                si = batch_start + i
                if si < len(val_samples):
                    fname = val_samples[si]['filename']
                    all_probs.setdefault(fname, []).append(probs[i])

    # ── Average multi-clip probs → (N, 6) array ──────────────────────────────
    filenames_ordered = list(all_probs.keys())
    avg_probs_arr = np.stack(
        [np.mean(all_probs[f], axis=0) for f in filenames_ordered], axis=0
    )  # (N, 6)

    labels_dict = {s['filename']: s['blemore_label'] for s in val_samples}

    # ── Official grid search (top-2 mask + alpha/beta sweep) ─────────────────
    stats = grid_search_thresholds(
        avg_probs   = avg_probs_arr,
        filenames   = filenames_ordered,
        labels_dict = labels_dict,
        presence_weight = 0.5,          # official: 0.5*presence + 0.5*salience
    )

    avg_loss = total_loss / max(num_batches, 1)

    print(f"  Val loss       : {avg_loss:.4f}")
    print(f"  Best α={stats['alpha']:.2f}  β={stats['beta']:.2f}")
    print(f"  ACC_presence   : {stats['acc_presence']:.4f}  "
          f"(best-presence-only: {stats['presence_only']:.4f})")
    print(f"  ACC_salience   : {stats['acc_salience']:.4f}  "
          f"(best-salience-only: {stats['salience_only']:.4f})")
    print(f"  Val score      : {stats['val_score']:.4f}  "
          f"[= 0.5×presence + 0.5×salience]")

    return {
        'loss':           avg_loss,
        'acc_presence':   stats['acc_presence'],
        'acc_salience':   stats['acc_salience'],
        'val_score':      stats['val_score'],     # ← official model-selection metric
        'combined':       stats['val_score'],     # alias so downstream code still works
        'alpha':          stats['alpha'],
        'beta':           stats['beta'],
        'presence_only':  stats['presence_only'],
        'salience_only':  stats['salience_only'],
    }