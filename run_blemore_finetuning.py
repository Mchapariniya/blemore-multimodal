#!/usr/bin/env python3
"""
Finetune S4D (vitmoe_base_patch16_160) on BlEmoRe with 5-fold CV.

Key design decisions
────────────────────
1. Head replacement: model.head is a ModuleDict → we replace each
   Linear entry in-place (keep the dict, change out_features 7 → 6).

2. Selective unfreeze: backbone (blocks 0–5) FROZEN, MoE layers (blocks 6–11,
   routers + experts) and head TRAINABLE. The 222 missing keys are all in the
   MoE layers and are randomly initialised — they need gradient flow to learn.
   Backbone pretrained weights are stable and don't need updating.

3. Loss: BlEmoreLoss = λ_kl * KL + λ_skl * smoothed-KL
   Standard KL preserves 70/30 vs 30/70 signal.
   Smoothed KL prevents infinite confidence on single-emotion samples.

4. LR schedule: cosine with linear warmup (steps-level, not epoch-level).

Usage
─────
Single fold:
    python run_blemore_finetuning.py \\
        --data_path /path/to/videos \\
        --metadata_path /path/to/train_metadata.csv \\
        --finetune /path/to/vit_base_voxceleb2+affectnet_100.pt \\
        --output_dir results/blemore_s4d \\
        --fold 0

All 5 folds:
    for fold in 0 1 2 3 4; do
        python run_blemore_finetuning.py --fold $fold [... other args]
    done
"""

import os
import sys
import json
import argparse
import datetime
import numpy as np
import torch
import torch.nn as nn
import torch.backends.cudnn as cudnn
from torch.utils.data import DataLoader
from collections import OrderedDict

# ── Path setup ────────────────────────────────────────────────────────────────
S4D_PATH = os.environ.get('S4D_PATH', '')
if S4D_PATH:
    sys.path.insert(0, os.path.join(S4D_PATH, 'finetune'))
    sys.path.insert(0, os.path.join(S4D_PATH, 'finetune', 's4d'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from blemore_dataset import (
    parse_blemore_metadata,
    get_fold_splits,
    BlEmoReVideoDataset,
    BlEmoReTestDataset,
    NUM_CLASSES,
)
from engine_blemore import (
    BlEmoreLoss,
    train_one_epoch_blemore,
    validate_blemore,
)
from blemore_postprocessing import apply_thresholds, BLEMORE_EMOTIONS


# ─── Args ─────────────────────────────────────────────────────────────────────

def get_args():
    p = argparse.ArgumentParser('S4D BlEmoRe Finetuning')

    # ── Data ──────────────────────────────────────────────────────────────────
    p.add_argument('--data_path',      type=str, default='',
                   help='Path to raw BlEmoRe video files (fallback if no face frames)')
    p.add_argument('--face_frames_dir', type=str, default='',
                   help='Path to pre-extracted face frames from preprocess_blemore_faces.py '
                        '(recommended). If set, used instead of raw video decoding.')
    p.add_argument('--metadata_path',  type=str, required=True)
    p.add_argument('--fold', type=int, default=0, choices=range(5))

    # ── Model ─────────────────────────────────────────────────────────────────
    p.add_argument('--model',      type=str, default='vitmoe_base_patch16_160')
    p.add_argument('--finetune',   type=str, required=True)
    p.add_argument('--nb_classes', type=int, default=NUM_CLASSES)

    # ── MoE ───────────────────────────────────────────────────────────────────
    p.add_argument('--moe_type',         type=str,   default='moe_adapters')
    p.add_argument('--num_experts',      type=int,   default=8)
    p.add_argument('--top_k',           type=int,   default=2)
    p.add_argument('--moe_layers',      type=int,   default=6,
                   help='First MoE block index; blocks moe_layers..11 become MoE')
    p.add_argument('--capacity_factor', type=float, default=1.0)
    p.add_argument('--lora_rank',       type=int,   default=16)
    p.add_argument('--lora_alpha',      type=int,   default=16)

    # ── Apex ──────────────────────────────────────────────────────────────────
    p.add_argument('--use_apex_detection', action='store_true', default=False)
    p.add_argument('--num_apex', type=int, default=3)

    # ── Video ─────────────────────────────────────────────────────────────────
    p.add_argument('--num_frames',       type=int, default=16)
    p.add_argument('--sampling_rate',    type=int, default=4)
    p.add_argument('--input_size',       type=int, default=160)
    p.add_argument('--short_side_size',  type=int, default=160)
    p.add_argument('--test_num_segment', type=int, default=2)
    p.add_argument('--test_num_crop',    type=int, default=2)

    # ── Training ──────────────────────────────────────────────────────────────
    p.add_argument('--epochs',            type=int,   default=100)
    p.add_argument('--batch_size',        type=int,   default=16)
    p.add_argument('--lr',                type=float, default=1e-4,
                   help='Learning rate for MoE layers (blocks 6-11) and head')
    p.add_argument('--weight_decay',      type=float, default=0.05)
    p.add_argument('--opt_betas',         type=float, nargs=2, default=[0.9, 0.999])
    p.add_argument('--warmup_epochs',     type=int,   default=5)
    p.add_argument('--min_lr',            type=float, default=1e-7)
    p.add_argument('--max_norm',          type=float, default=1.0)
    p.add_argument('--update_freq',       type=int,   default=1)
    p.add_argument('--num_workers',       type=int,   default=4)
    p.add_argument('--eval_freq',         type=int,   default=1)

    # ── Loss ──────────────────────────────────────────────────────────────────
    p.add_argument('--lambda_kl',   type=float, default=1.0,
                   help='Weight for standard KL divergence loss (always active)')
    p.add_argument('--lambda_skl',  type=float, default=0.0,
                   help='Weight for label-smoothed KL loss. '
                        'Default=0 (OFF). Set >0 to enable, e.g. --lambda_skl 0.5')
    p.add_argument('--smoothing',   type=float, default=0.1,
                   help='Label smoothing epsilon, only used when --lambda_skl > 0 '
                        '(spreads this fraction of prob mass uniformly across 6 classes)')

    # ── Output ────────────────────────────────────────────────────────────────
    p.add_argument('--output_dir',     type=str, default='results/blemore_s4d')
    p.add_argument('--save_ckpt_freq', type=int, default=10)

    # ── Device / reproducibility ──────────────────────────────────────────────
    p.add_argument('--device', type=str, default='cuda')
    p.add_argument('--seed',   type=int, default=42)

    return p.parse_args()


# ─── Head replacement ─────────────────────────────────────────────────────────

def _replace_head(model, num_classes: int):
    """
    Replace S4D's classification head with num_classes outputs.

    model.head is a ModuleDict (confirmed by diagnostic):
        ModuleDict(
            (image): Linear(768, 7)
            (video): Linear(768, 7)
        )
    Forward does: self.head[key](self.fc_dropout(x))
    → must stay a ModuleDict, just swap each Linear's out_features.
    """
    head = getattr(model, 'head', None)
    if head is None:
        print("  [_replace_head] WARNING: no 'head' attribute — skipping")
        return model

    # ── ModuleDict (S4D vitmoe) ───────────────────────────────────────────────
    if isinstance(head, nn.ModuleDict):
        embed_dim = 768
        for v in head.values():
            if isinstance(v, nn.Linear):
                embed_dim = v.in_features
                break
        for key in list(head.keys()):
            lin = nn.Linear(embed_dim, num_classes)
            nn.init.trunc_normal_(lin.weight, std=0.02)
            nn.init.zeros_(lin.bias)
            head[key] = lin
        print(f"  [_replace_head] ModuleDict keys {list(head.keys())} "
              f"→ Linear({embed_dim}, {num_classes})")
        return model

    # ── Plain Linear ─────────────────────────────────────────────────────────
    if isinstance(head, nn.Linear):
        embed_dim = head.in_features
        lin = nn.Linear(embed_dim, num_classes)
        nn.init.trunc_normal_(lin.weight, std=0.02)
        nn.init.zeros_(lin.bias)
        model.head = lin
        print(f"  [_replace_head] Linear → Linear({embed_dim}, {num_classes})")
        return model

    # ── Sequential – replace last Linear ─────────────────────────────────────
    if isinstance(head, nn.Sequential):
        layers = list(head.children())
        for i in reversed(range(len(layers))):
            if isinstance(layers[i], nn.Linear):
                embed_dim = layers[i].in_features
                layers[i] = nn.Linear(embed_dim, num_classes)
                nn.init.trunc_normal_(layers[i].weight, std=0.02)
                nn.init.zeros_(layers[i].bias)
                model.head = nn.Sequential(*layers)
                print(f"  [_replace_head] Sequential last Linear "
                      f"→ Linear({embed_dim}, {num_classes})")
                return model

    print(f"  [_replace_head] Unknown head type {type(head)}, "
          f"replacing with Linear(768, {num_classes})")
    model.head = nn.Linear(768, num_classes)
    return model


# ─── Model ────────────────────────────────────────────────────────────────────

def build_model(args, device):
    from timm.models import create_model

    try:
        import s4d.videomae  # noqa
    except ImportError:
        try:
            import videomae  # noqa
        except ImportError:
            raise ImportError(
                "Cannot find S4D videomae module. "
                "Set S4D_PATH or add finetune/s4d to PYTHONPATH."
            )

    moe_layers_start = args.moe_layers if isinstance(args.moe_layers, int) else 6
    moe_layers       = list(range(moe_layers_start, 12))
    args.moe_layers  = moe_layers

    print(f"  MoE layers  : {moe_layers}")
    print(f"  num_experts : {args.num_experts},  top_k: {args.top_k}")
    print(f"  nb_classes  : {args.nb_classes}  (head replaced post-creation)")

    # ── Create model ──────────────────────────────────────────────────────────
    model = create_model(
        args.model,
        pretrained=False,
        num_classes=args.nb_classes,
        moe={
            'type':            args.moe_type,
            'layers':          moe_layers,
            'num_experts':     args.num_experts,
            'top_k':           args.top_k,
            'capacity_factor': getattr(args, 'capacity_factor', 1.0),
            'lora_rank':       getattr(args, 'lora_rank', 16),
            'lora_alpha':      getattr(args, 'lora_alpha', 16),
        },
        use_apex_detection=getattr(args, 'use_apex_detection', False),
        num_apex=getattr(args, 'num_apex', 3),
    )

    # ── Load pretrained checkpoint ────────────────────────────────────────────
    if args.finetune and os.path.exists(args.finetune):
        print(f"\nLoading pretrained checkpoint: {args.finetune}")
        ckpt = torch.load(args.finetune, map_location='cpu')

        ckpt_model = None
        for key in ('model', 'module', 'state_dict'):
            if key in ckpt:
                ckpt_model = ckpt[key]
                print(f"  Found state_dict under key '{key}'")
                break
        if ckpt_model is None:
            ckpt_model = ckpt

        # ── Key remapping ─────────────────────────────────────────────────────
        all_keys = list(ckpt_model.keys())
        new_dict = OrderedDict()
        for key in all_keys:
            if key.startswith('backbone.'):
                new_dict[key[9:]] = ckpt_model[key]
            elif key.startswith('encoder.'):
                new_dict[key[8:]] = ckpt_model[key]
            elif key.startswith('head.video'):
                new_dict[key.replace('head.video', 'head')] = ckpt_model[key]
            else:
                new_dict[key] = ckpt_model[key]

        # ── Duplicate MLP → expert slots for MoE layers ───────────────────────
        for key in all_keys:
            if not key.startswith('encoder.'):
                continue
            try:
                parts = key.split('.')
                if 'blocks' not in parts:
                    continue
                layer = int(parts[parts.index('blocks') + 1])
                if layer in moe_layers and '.mlp.' in key:
                    base = key[8:]  # strip 'encoder.'
                    for exp in range(args.num_experts):
                        exp_key = base.replace('.mlp.', f'.mlp.experts.{exp}.')
                        new_dict[exp_key] = ckpt_model[key]
            except (ValueError, IndexError):
                pass

        ckpt_model = new_dict

        # Drop head.* — we re-initialise with correct class count below
        for k in list(ckpt_model.keys()):
            if k.startswith('head.'):
                del ckpt_model[k]

        # Drop shape mismatches
        model_state = model.state_dict()
        for k in list(ckpt_model.keys()):
            if k not in model_state:
                del ckpt_model[k]
            elif ckpt_model[k].shape != model_state[k].shape:
                print(f"  Shape mismatch – dropping {k}: "
                      f"{ckpt_model[k].shape} vs {model_state[k].shape}")
                del ckpt_model[k]

        msg = model.load_state_dict(ckpt_model, strict=False)
        print(f"  Missing keys  : {len(msg.missing_keys)}")
        print(f"  Unexpected    : {len(msg.unexpected_keys)}")
        if msg.missing_keys:
            print(f"  First missing : {msg.missing_keys[:5]}")
    else:
        print("  No pretrained checkpoint — random init.")

    # ── Replace head with correct class count ─────────────────────────────────
    model = _replace_head(model, args.nb_classes)

    # ── Verify output shape ───────────────────────────────────────────────────
    _d = torch.zeros(2, 3, args.num_frames, args.input_size, args.input_size)
    model.eval()
    with torch.no_grad():
        _out = model(_d)
        if isinstance(_out, (tuple, list)):
            _out = _out[0]
    assert _out.shape[-1] == args.nb_classes, (
        f"Head replacement failed: got {tuple(_out.shape)}, "
        f"expected last dim = {args.nb_classes}"
    )
    print(f"  Output shape verified: {tuple(_out.shape)}")
    model.train()

    # ── Selective parameter freezing ──────────────────────────────────────────
    # Strategy:
    #   FROZEN  : pretrained ViT backbone (blocks 0..moe_start-1, patch_embed,
    #             cls_token, pos_embed, norm) — stable pretrained features,
    #             small LR would still be noisy with 222 missing MoE weights
    #   TRAINABLE: blocks moe_start..11 (routers + experts, all randomly init)
    #              + classification head (re-initialised)
    #              + anything with moe/expert/router/gate/lora in the name
    moe_start = moe_layers[0]   # e.g. 6

    frozen_count    = 0
    trainable_count = 0
    for name, param in model.named_parameters():
        is_moe_layer = any(f'blocks.{i}.' in name for i in range(moe_start, 12))
        is_moe_component = any(
            k in name for k in ('moe', 'expert', 'router', 'gate', 'lora')
        )
        is_head = name.startswith('head.')

        if is_moe_layer or is_moe_component or is_head:
            param.requires_grad = True
            trainable_count += param.numel()
        else:
            param.requires_grad = False
            frozen_count += param.numel()

    print(f"\n  Freezing strategy:")
    print(f"    FROZEN    (blocks 0–{moe_start-1}, patch_embed, norm): "
          f"{frozen_count:,} params")
    print(f"    TRAINABLE (blocks {moe_start}–11 MoE + head):          "
          f"{trainable_count:,} params")

    model.to(device)
    return model


# ─── Differential LR optimizer ────────────────────────────────────────────────

def build_optimizer(model: nn.Module, args) -> torch.optim.Optimizer:
    """
    Two trainable parameter groups:

      'moe'  : blocks moe_start..11 (routers, experts, all MoE components)
               → lr = args.lr   (these are randomly initialised, need full LR)
      'head' : classification head
               → lr = args.lr   (re-initialised, same as MoE)

    Backbone (blocks 0..moe_start-1) is frozen in build_model and has no
    requires_grad params, so it does not appear in any group here.
    """
    moe_start = args.moe_layers[0] if isinstance(args.moe_layers, list) \
                else args.moe_layers

    moe_params  = []
    head_params = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith('head.') or name.startswith('fc_dropout.'):
            head_params.append(param)
        else:
            moe_params.append(param)

    groups = [
        {
            'name':         'moe',
            'params':       moe_params,
            'lr':           args.lr,
            'lr_scale':     1.0,
            'weight_decay': args.weight_decay,
        },
        {
            'name':         'head',
            'params':       head_params,
            'lr':           args.lr,
            'lr_scale':     1.0,
            'weight_decay': 0.0,   # no weight decay on linear head
        },
    ]
    groups = [g for g in groups if len(g['params']) > 0]

    for g in groups:
        print(f"  Param group '{g['name']}': "
              f"{sum(p.numel() for p in g['params']):>12,} params  "
              f"lr={g['lr']:.2e}")

    return torch.optim.AdamW(groups, betas=tuple(args.opt_betas))


# ─── LR schedule ──────────────────────────────────────────────────────────────

def cosine_scheduler(base_lr, min_lr, epochs, steps_per_epoch, warmup_epochs):
    """
    Build a step-level LR schedule array of length epochs * steps_per_epoch.
    Values are multipliers for the MoE group (lr_scale=1.0).
    Backbone/head groups multiply this by their own lr_scale.
    """
    warmup_steps = warmup_epochs * steps_per_epoch
    total_steps  = epochs * steps_per_epoch

    schedule = np.zeros(total_steps)

    # Linear warmup
    for i in range(warmup_steps):
        schedule[i] = base_lr * (i + 1) / max(warmup_steps, 1)

    # Cosine decay
    decay_steps = total_steps - warmup_steps
    for i in range(decay_steps):
        progress = i / max(decay_steps - 1, 1)
        schedule[warmup_steps + i] = min_lr + 0.5 * (base_lr - min_lr) * (
            1 + np.cos(np.pi * progress)
        )

    return schedule


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = get_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    cudnn.benchmark = True

    fold_dir = os.path.join(args.output_dir, f'fold_{args.fold}')
    os.makedirs(fold_dir, exist_ok=True)

    with open(os.path.join(fold_dir, 'args.json'), 'w') as f:
        json.dump(vars(args), f, indent=2)

    # ── Data ──────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nLoading BlEmoRe (fold {args.fold})\n{'='*60}")

    all_samples                = parse_blemore_metadata(args.metadata_path)
    train_samples, val_samples = get_fold_splits(all_samples, args.fold)

    n_single_tr = sum(s['mix'] == 0 for s in train_samples)
    n_blend_tr  = sum(s['mix'] == 1 for s in train_samples)
    n_single_v  = sum(s['mix'] == 0 for s in val_samples)
    n_blend_v   = sum(s['mix'] == 1 for s in val_samples)

    print(f"Total  : {len(all_samples)}")
    print(f"Train  : {len(train_samples)}  ({n_single_tr} single, {n_blend_tr} blend)")
    print(f"Val    : {len(val_samples)}  ({n_single_v} single, {n_blend_v} blend)")

    face_frames_dir = args.face_frames_dir if args.face_frames_dir else None
    if face_frames_dir:
        print(f"  Mode: FACE-FRAME  ({face_frames_dir})")
    else:
        print(f"  Mode: RAW-VIDEO   (no face cropping — run preprocess_blemore_faces.py first)")

    train_dataset = BlEmoReVideoDataset(
        samples=train_samples, data_path=args.data_path,
        num_frames=args.num_frames, sampling_rate=args.sampling_rate,
        input_size=args.input_size, short_side_size=args.short_side_size,
        is_train=True,
        face_frames_dir=face_frames_dir,
    )
    val_dataset = BlEmoReTestDataset(
        samples=val_samples, data_path=args.data_path,
        num_frames=args.num_frames, sampling_rate=args.sampling_rate,
        input_size=args.input_size, short_side_size=args.short_side_size,
        num_segment=args.test_num_segment, num_crop=args.test_num_crop,
        face_frames_dir=face_frames_dir,
    )

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True,
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nBuilding model: {args.model}\n{'='*60}")
    model = build_model(args, device)

    # ── Loss ──────────────────────────────────────────────────────────────────
    criterion = BlEmoreLoss(
        lambda_kl   = args.lambda_kl,
        lambda_skl  = args.lambda_skl,
        smoothing   = args.smoothing,
        num_classes = args.nb_classes,
    )
   
    skl_status = (f"ON  (lambda={args.lambda_skl}, smoothing={args.smoothing})"
                  if args.lambda_skl > 0 else "OFF (use --lambda_skl 0.5 to enable)")
    print(f"\nLoss config:")
    print(f"  Standard KL  : lambda={args.lambda_kl}")
    print(f"  Smoothed KL  : {skl_status}")

    # ── Optimiser & schedule ──────────────────────────────────────────────────
    print("\nParam groups:")
    optimizer = build_optimizer(model, args)

    total_trainable = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    print(f"Total trainable: {total_trainable:,}")

    loss_scaler      = torch.cuda.amp.GradScaler()
    steps_per_epoch  = len(train_loader) // args.update_freq
    lr_sched_values  = cosine_scheduler(
        base_lr        = args.lr,
        min_lr         = args.min_lr,
        epochs         = args.epochs,
        steps_per_epoch= steps_per_epoch,
        warmup_epochs  = args.warmup_epochs,
    )

    print(f"\nSchedule: {args.epochs} epochs × {steps_per_epoch} steps  "
          f"| warmup {args.warmup_epochs} epochs  "
          f"| peak LR {args.lr:.1e}  "
          f"| min LR {args.min_lr:.1e}")

    # ── Training loop ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}\nStarting training ({args.epochs} epochs)\n{'='*60}")

    # Model selection uses the official scoring metric:
    #   val_score = 0.5 * ACC_presence + 0.5 * ACC_salience  (MEAN, not sum)
    # This matches trainer/trainer.py in the official BlEmoRe repository.
    best_val_score = -1.0
    best_presence  = 0.0
    best_salience  = 0.0
    best_epoch     = -1
    best_alpha     = 0.05
    best_beta      = 0.05
    results_log    = []

    for epoch in range(args.epochs):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs - 1}  (Fold {args.fold})")
        print(f"{'='*60}")

        train_stats = train_one_epoch_blemore(
            model       = model,
            model2      = None,
            criterion   = criterion,
            data_loader = train_loader,
            optimizer   = optimizer,
            device      = device,
            epoch       = epoch,
            loss_scaler = loss_scaler,
            max_norm    = args.max_norm,
            start_steps = epoch * steps_per_epoch,
            lr_schedule_values           = lr_sched_values,
            wd_schedule_values           = None,
            num_training_steps_per_epoch = steps_per_epoch,
            update_freq = args.update_freq,
        )

        # ── Validate ─────────────────────────────────────────────────────────
        if (epoch + 1) % args.eval_freq == 0 or epoch == args.epochs - 1:
            print(f"\nValidation (Fold {args.fold}, Epoch {epoch}):")
            val_stats = validate_blemore(
                data_loader = val_loader,
                model       = model,
                model2      = None,
                device      = device,
                val_samples = val_samples,
                criterion   = criterion,
            )

            # val_score is the official selection metric: 0.5*P + 0.5*S
            val_score = val_stats['val_score']

            epoch_result = {
                'epoch':        epoch,
                'train_loss':   train_stats['loss'],
                'val_loss':     val_stats['loss'],
                'acc_presence': val_stats['acc_presence'],
                'acc_salience': val_stats['acc_salience'],
                'val_score':    val_score,
                'alpha':        val_stats['alpha'],
                'beta':         val_stats['beta'],
            }
            results_log.append(epoch_result)

            if val_score > best_val_score:
                best_val_score = val_score
                best_presence  = val_stats['acc_presence']
                best_salience  = val_stats['acc_salience']
                best_epoch     = epoch
                best_alpha     = val_stats['alpha']
                best_beta      = val_stats['beta']

                torch.save({
                    'model':        model.state_dict(),
                    'optimizer':    optimizer.state_dict(),
                    'epoch':        epoch,
                    'args':         vars(args),
                    'acc_presence': best_presence,
                    'acc_salience': best_salience,
                    'val_score':    best_val_score,
                    'alpha':        best_alpha,   # ← CRITICAL: saved for test inference
                    'beta':         best_beta,    # ← CRITICAL: saved for test inference
                }, os.path.join(fold_dir, 'checkpoint-best.pth'))

                print(f"  ★ New best!  "
                      f"Presence={best_presence:.4f}  "
                      f"Salience={best_salience:.4f}  "
                      f"Val score={best_val_score:.4f}")

            print(f"  Best so far: epoch {best_epoch}  "
                  f"Presence={best_presence:.4f}  "
                  f"Salience={best_salience:.4f}  "
                  f"Val score={best_val_score:.4f}")

        # ── Periodic checkpoint ───────────────────────────────────────────────
        if (epoch + 1) % args.save_ckpt_freq == 0:
            torch.save({
                'model':     model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch':     epoch,
                'args':      vars(args),
            }, os.path.join(fold_dir, f'checkpoint-{epoch:04d}.pth'))

    # ── Final summary ─────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Training complete  |  Fold {args.fold}")
    print(f"{'='*60}")
    print(f"Best epoch    : {best_epoch}")
    print(f"ACC_presence  : {best_presence:.4f}")
    print(f"ACC_salience  : {best_salience:.4f}")
    print(f"Val score     : {best_val_score:.4f}  [= 0.5×presence + 0.5×salience]")
    print(f"Best alpha    : {best_alpha:.2f}")
    print(f"Best beta     : {best_beta:.2f}")

    with open(os.path.join(fold_dir, 'results_log.json'), 'w') as f:
        json.dump(results_log, f, indent=2)

    summary = {
        'fold':         args.fold,
        'best_epoch':   best_epoch,
        'acc_presence': best_presence,
        'acc_salience': best_salience,
        'val_score':    best_val_score,
        'alpha':        best_alpha,
        'beta':         best_beta,
    }
    with open(os.path.join(fold_dir, 'best_results.json'), 'w') as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == '__main__':
    main()