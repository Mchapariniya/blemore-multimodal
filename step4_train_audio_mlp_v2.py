"""
step4_train_audio_mlp_v2.py
============================
Improved training with better hyperparameters for Wav2Vec2 features.

Key differences from v1:
  1. Higher learning rate (1e-4 vs 5e-6) — v1 lr was tuned for 768-dim HuBERT,
     Wav2Vec2-large gives 7168-dim features that need faster convergence.
  2. Dropout (0.3) — reduces overfitting on the large feature space.
  3. More epochs (500 vs 200) with early stopping (patience=50).
  4. Larger hidden dim (1024 vs 512) — more capacity for 7168-dim input.
  5. ReduceLROnPlateau scheduler — adapts lr when progress stalls.
  6. Gradient clipping — stabilises training.

Use the SAME .npz from step3 — no re-extraction needed.

Usage (all 5 folds):
    CUDA_VISIBLE_DEVICES=7 for FOLD in 0 1 2 3 4; do
        python step4_train_audio_mlp_v2.py \
            --features_npz BlEmoRe/wav2vec2_features/wav2vec2_static_features.npz \
            --metadata_csv BlEmoRe/train_metadata.csv \
            --output_dir   results/wav2vec2_audio_v2 \
            --fold $FOLD --model mlp_1024 --device cuda:0
    done

    python step5_summarize_results.py \
        --output_dir results/wav2vec2_audio_v2 --model mlp_1024
"""

import os
import sys
import json
import random
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from blemore_postprocessing import grid_search_thresholds, BLEMORE_EMOTIONS

SEED = 42
random.seed(SEED); np.random.seed(SEED)
torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

NUM_CLASSES = 6


# ── Dataset ───────────────────────────────────────────────────────────────────

class AudioFeatureDataset(Dataset):
    def __init__(self, X, soft_labels, filenames, scaler=None):
        self.X           = scaler.transform(X) if scaler else X
        self.soft_labels = soft_labels
        self.filenames   = filenames

    def __len__(self): return len(self.X)

    def __getitem__(self, idx):
        return (torch.tensor(self.X[idx],           dtype=torch.float32),
                torch.tensor(self.soft_labels[idx], dtype=torch.float32))


# ── Improved MLP ──────────────────────────────────────────────────────────────

class ImprovedMLP(nn.Module):
    """
    MLP with dropout and BatchNorm.
    Choices:
      mlp_512  : 7168 → BN → 512 → Drop → 6
      mlp_1024 : 7168 → BN → 1024 → Drop → 512 → Drop → 6   ← recommended
      mlp_2048 : 7168 → BN → 2048 → Drop → 1024 → Drop → 6
    """
    CONFIGS = {
        'linear':   [],
        'mlp_64':   [64],
        'mlp_128':  [128],
        'mlp_256':  [256],
        'mlp_512':  [512],
        'mlp_1024': [1024, 512],
        'mlp_2048': [2048, 1024],
    }

    def __init__(self, input_dim: int, model_type: str = 'mlp_1024',
                 dropout: float = 0.3):
        super().__init__()
        self.input_dim  = input_dim
        self.output_dim = NUM_CLASSES
        self.model_type = model_type

        hidden_dims = self.CONFIGS[model_type]
        layers = [nn.BatchNorm1d(input_dim)]
        prev = input_dim
        for h in hidden_dims:
            layers += [nn.Linear(prev, h), nn.ReLU(), nn.Dropout(dropout)]
            prev = h
        layers.append(nn.Linear(prev, NUM_CLASSES))
        self.fc = nn.Sequential(*layers)

    def forward(self, x, targets=None):
        logits = self.fc(x)
        probs  = F.softmax(logits, dim=-1)
        loss   = None
        if targets is not None:
            loss = F.kl_div(probs.clamp(min=1e-8).log(), targets,
                            reduction='batchmean')
        return probs, logits, loss


# ── Label utilities (same as v1) ──────────────────────────────────────────────

def build_soft_labels(df):
    emo2idx = {e: i for i, e in enumerate(BLEMORE_EMOTIONS)}
    labels  = np.zeros((len(df), NUM_CLASSES), dtype=np.float32)
    for i, row in df.iterrows():
        e1, mix = row['emotion_1'].strip(), int(row['mix'])
        if mix == 0:
            labels[i, emo2idx[e1]] = 1.0
        else:
            e2 = row['emotion_2'].strip()
            labels[i, emo2idx[e1]] = float(row['emotion_1_salience']) / 100.0
            labels[i, emo2idx[e2]] = float(row['emotion_2_salience']) / 100.0
    return labels


def build_labels_dict(df):
    ld = {}
    for _, row in df.iterrows():
        fn  = row['filename'].strip()
        e1  = row['emotion_1'].strip()
        mix = int(row['mix'])
        if mix == 0:
            ld[fn] = [{'emotion': e1, 'salience': 100.0}]
        else:
            e2, s1, s2 = row['emotion_2'].strip(), float(row['emotion_1_salience']), float(row['emotion_2_salience'])
            ld[fn] = [{'emotion': e1, 'salience': s1}, {'emotion': e2, 'salience': s2}]
    return ld


# ── Validation ────────────────────────────────────────────────────────────────

@torch.no_grad()
def validate(model, loader, device, labels_dict):
    model.eval()
    all_probs = []
    for X_batch, _ in loader:
        probs, _, _ = model(X_batch.to(device))
        all_probs.append(probs.cpu().numpy())
    all_probs_arr = np.concatenate(all_probs, axis=0)
    return grid_search_thresholds(all_probs_arr, loader.dataset.filenames,
                                  labels_dict, presence_weight=0.5)


# ── Training ──────────────────────────────────────────────────────────────────

def train_fold(train_X, train_labels, train_files,
               val_X, val_labels, val_files, val_ld,
               model_type, dropout, fold_dir, hparams, device):

    scaler     = StandardScaler()
    train_X_sc = scaler.fit_transform(train_X)
    val_X_sc   = scaler.transform(val_X)

    train_ds = AudioFeatureDataset(train_X_sc, train_labels, train_files)
    val_ds   = AudioFeatureDataset(val_X_sc,   val_labels,   val_files)
    train_ld = DataLoader(train_ds, hparams['batch_size'], shuffle=True)
    val_ld_  = DataLoader(val_ds,   hparams['batch_size'], shuffle=False)

    model     = ImprovedMLP(train_X.shape[1], model_type, dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),
                                  lr=hparams['lr'],
                                  weight_decay=hparams['weight_decay'])
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', patience=20, factor=0.5, min_lr=1e-6, verbose=False
    )

    best_val_score    = -1.0
    best_epoch_stats  = None
    no_improve_epochs = 0
    patience          = hparams['patience']
    log               = []

    for epoch in range(hparams['epochs']):
        # ── train ─────────────────────────────────────────────────────────────
        model.train()
        total_loss = 0.0
        for X_b, y_b in train_ld:
            optimizer.zero_grad()
            _, _, loss = model(X_b.to(device), y_b.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        # ── validate ──────────────────────────────────────────────────────────
        stats     = validate(model, val_ld_, device, val_ld)
        val_score = stats['val_score']
        scheduler.step(val_score)

        row = dict(epoch=epoch,
                   train_loss=total_loss / len(train_ld),
                   **{k: stats[k] for k in ('acc_presence','acc_salience','val_score','alpha','beta')})
        log.append(row)

        if (epoch + 1) % 50 == 0 or epoch == 0:
            lr_now = optimizer.param_groups[0]['lr']
            print(f"  ep{epoch+1:4d}  loss={row['train_loss']:.4f}  "
                  f"P={stats['acc_presence']:.4f}  S={stats['acc_salience']:.4f}  "
                  f"score={val_score:.4f}  lr={lr_now:.2e}")

        if val_score > best_val_score:
            best_val_score   = val_score
            best_epoch_stats = {**row}
            no_improve_epochs = 0
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_type': model_type, 'input_dim': train_X.shape[1],
                'output_dim': NUM_CLASSES, 'epoch': epoch,
                'acc_presence': stats['acc_presence'],
                'acc_salience': stats['acc_salience'],
                'val_score': val_score,
                'alpha': stats['alpha'], 'beta': stats['beta'],
                'scaler_mean': scaler.mean_, 'scaler_scale': scaler.scale_,
            }, fold_dir / 'checkpoint_best.pth')
            print(f"  ★ ep{epoch+1}  P={stats['acc_presence']:.4f}  "
                  f"S={stats['acc_salience']:.4f}  score={val_score:.4f}")
        else:
            no_improve_epochs += 1
            if patience > 0 and no_improve_epochs >= patience:
                print(f"  Early stop at epoch {epoch+1} (no improvement for {patience} epochs)")
                break

    with open(fold_dir / 'results_log.json', 'w') as f:
        json.dump(log, f, indent=2)

    return best_epoch_stats


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--features_npz', required=True)
    ap.add_argument('--metadata_csv', required=True)
    ap.add_argument('--output_dir',   required=True)
    ap.add_argument('--fold',         type=int, required=True, choices=range(5))
    ap.add_argument('--model',        default='mlp_64',
                    choices=['linear','mlp_64','mlp_128','mlp_256','mlp_512','mlp_1024','mlp_2048'])
    ap.add_argument('--dropout',      type=float, default=0.3)
    ap.add_argument('--epochs',       type=int,   default=500)
    ap.add_argument('--patience',     type=int,   default=80,
                    help='Early stopping patience (0 = disabled)')
    ap.add_argument('--batch_size',   type=int,   default=32)
    ap.add_argument('--lr',           type=float, default=1e-4)
    ap.add_argument('--weight_decay', type=float, default=1e-3)
    ap.add_argument('--device',       default='cuda:0')
    args = ap.parse_args()

    hparams = dict(epochs=args.epochs, batch_size=args.batch_size,
                   lr=args.lr, weight_decay=args.weight_decay,
                   patience=args.patience)

    device   = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    fold_dir = Path(args.output_dir) / args.model / f'fold{args.fold}'
    fold_dir.mkdir(parents=True, exist_ok=True)

    print(f'Device  : {device}')
    print(f'Model   : {args.model}  dropout={args.dropout}')
    print(f'LR      : {args.lr}  (v1 was 5e-6)')
    print(f'Epochs  : {args.epochs}  patience={args.patience}')

    # Load features
    data          = np.load(args.features_npz)
    X_all         = data['X'].astype(np.float32)
    filenames_all = data['filenames'].tolist()
    name2feat     = {n: i for i, n in enumerate(filenames_all)}
    print(f'\nFeatures: {X_all.shape}  ({X_all.shape[1]}-dim per video)')

    # Load metadata
    df = pd.read_csv(args.metadata_csv)
    df['filename'] = df['filename'].str.strip()
    soft_labels_all = build_soft_labels(df)
    labels_dict_all = build_labels_dict(df)
    meta_name2idx   = {fn: i for i, fn in enumerate(df['filename'].tolist())}

    # Split
    train_rows = df[df['fold'] != args.fold].reset_index(drop=True)
    val_rows   = df[df['fold'] == args.fold].reset_index(drop=True)

    train_idx  = [name2feat[fn]      for fn in train_rows['filename']]
    val_idx    = [name2feat[fn]      for fn in val_rows['filename']]
    train_meta = [meta_name2idx[fn]  for fn in train_rows['filename']]
    val_meta   = [meta_name2idx[fn]  for fn in val_rows['filename']]

    train_X, val_X           = X_all[train_idx], X_all[val_idx]
    train_labels, val_labels = soft_labels_all[train_meta], soft_labels_all[val_meta]
    train_files, val_files   = train_rows['filename'].tolist(), val_rows['filename'].tolist()
    val_ld                   = {fn: labels_dict_all[fn] for fn in val_files}

    print(f'Fold {args.fold}: train={len(train_files)}  val={len(val_files)}')

    print(f'\n{"="*60}')
    print(f'Training fold {args.fold}')
    print(f'{"="*60}')

    best = train_fold(train_X, train_labels, train_files,
                      val_X, val_labels, val_files, val_ld,
                      args.model, args.dropout, fold_dir, hparams, device)

    print(f'\n{"="*60}')
    print(f'Fold {args.fold} done')
    print(f'  Best epoch   : {best["epoch"]}')
    print(f'  ACC_presence : {best["acc_presence"]:.4f}')
    print(f'  ACC_salience : {best["acc_salience"]:.4f}')
    print(f'  Val score    : {best["val_score"]:.4f}')
    print(f'  α={best["alpha"]:.2f}  β={best["beta"]:.2f}')

    summary = dict(fold=args.fold, model=args.model,
                   best_epoch=best['epoch'],
                   acc_presence=best['acc_presence'],
                   acc_salience=best['acc_salience'],
                   val_score=best['val_score'],
                   alpha=best['alpha'], beta=best['beta'])
    with open(fold_dir / 'best_results.json', 'w') as f:
        json.dump(summary, f, indent=2)


if __name__ == '__main__':
    main()