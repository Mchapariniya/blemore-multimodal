#!/usr/bin/env python3
"""
ensemble_fusion.py
==================
Multi-model ensemble with learned per-model weights and robust threshold
averaging across folds (Ideas 1, 2, and 5).

What this does vs. step1_late_fusion.py:
─────────────────────────────────────────
OLD (step1):  P_fused = w_v * P_s4d + (1 - w_v) * P_wav2vec
              → Single scalar weight between exactly 2 models
              → Thresholds from single best fold (fragile!)

NEW (here):   P_fused = Σ w_i * P_i  for i in {s4d, wav2vec, hicmae, imagebind, wavlm, ...}
              → N-model weighted average
              → Weights found by CV grid search (or uniform as fallback)
              → Thresholds AVERAGED across all 5 folds (stable!)
              → Optional: stack meta-learner instead of linear combination

Ideas implemented:
  Idea 1: Add HiCMAE pre-extracted features to the ensemble
  Idea 2: Add ImageBind + WavLM pre-extracted features to the ensemble
  Idea 5: Average alpha/beta thresholds across all 5 folds instead of
          using the single best fold's values (fixes validation→test drop)

Usage:
─────
# Step A: validate fusion on training folds
python ensemble_fusion.py validate \
    --probs_dir        results/fusion_probs \
    --metadata_csv     BlEmoRe/train_metadata.csv \
    --output_dir       results/ensemble \
    --weight_mode      grid           # grid | uniform | equal
    # weight_mode:
    #   grid    = sweep all model weights (best but slow for many models)
    #   uniform = equal weight for all models (fast, surprisingly strong)
    #   equal   = alias for uniform

# Step B: generate test submission
python ensemble_fusion.py submit \
    --probs_dir        results/fusion_probs \
    --val_summary      results/ensemble/val_summary.json \
    --submission_template data/submission_template.json \
    --output_path      submission_ensemble.json

──────────────────────────────────────────────────────────────────────────────
Expected .npz file naming convention in --probs_dir:
  Validation (per-fold):
    s4d_val_probs_fold{0..4}.npz
    audio_val_probs_fold{0..4}.npz          ← your Wav2Vec2
    HiCMAE_val_probs_fold{0..4}.npz         ← from train_preextracted_models.py
    ImageBind_val_probs_fold{0..4}.npz
    WavLM_large_val_probs_fold{0..4}.npz

  Test (single ensemble file per model):
    s4d_test_probs.npz
    audio_test_probs.npz
    HiCMAE_test_probs.npz
    ImageBind_test_probs.npz
    WavLM_large_test_probs.npz

Each .npz has keys:
    filenames : string array of shape (N,)
    probs     : float32 array of shape (N, 6)
──────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import json
import argparse
import numpy as np
from pathlib import Path
from itertools import product
from collections import defaultdict

# ── BlEmoRe constants ─────────────────────────────────────────────────────────
EMOTIONS       = ['ang', 'disg', 'fea', 'hap', 'sad', 'neu']
NEUTRAL_IDX    = 5
NUM_CLASSES    = 6


# ═════════════════════════════════════════════════════════════════════════════
# Post-processing (self-contained)
# ═════════════════════════════════════════════════════════════════════════════

def get_top2(probs):
    """Zero out all but top-2 per row."""
    out  = np.zeros_like(probs)
    idx  = np.argsort(-probs, axis=1)[:, :2]
    for r, (i, j) in enumerate(idx):
        out[r, i] = probs[r, i]
        out[r, j] = probs[r, j]
    return out


def probs_to_preds(probs, filenames, alpha, beta):
    """
    Convert softmax probs → BlEmoRe prediction dict.
    alpha : presence threshold (emotion present if prob >= alpha)
    beta  : salience gap threshold (|p1-p2| <= beta → 50/50, else 70/30)
    """
    probs = get_top2(probs)
    result = {}
    for fn, vec in zip(filenames, probs):
        vec = vec.copy()
        top_idx = int(np.argmax(vec))
        if vec[top_idx] < alpha:
            result[fn] = [{'emotion': EMOTIONS[top_idx], 'salience': 100.0}]
            continue
        vec[vec < alpha] = 0.0
        nz = np.where(vec > 0)[0]
        if len(nz) == 1:
            result[fn] = [{'emotion': EMOTIONS[nz[0]], 'salience': 100.0}]
            continue
        if NEUTRAL_IDX in nz:
            non_neu = [i for i in nz if i != NEUTRAL_IDX]
            winner = non_neu[0] if vec[non_neu[0]] >= vec[NEUTRAL_IDX] else NEUTRAL_IDX
            result[fn] = [{'emotion': EMOTIONS[winner], 'salience': 100.0}]
            continue
        i, j = int(nz[0]), int(nz[1])
        p1, p2 = float(vec[i]), float(vec[j])
        if abs(p1 - p2) <= beta:
            result[fn] = [{'emotion': EMOTIONS[i], 'salience': 50.0},
                          {'emotion': EMOTIONS[j], 'salience': 50.0}]
        elif p1 > p2:
            result[fn] = [{'emotion': EMOTIONS[i], 'salience': 70.0},
                          {'emotion': EMOTIONS[j], 'salience': 30.0}]
        else:
            result[fn] = [{'emotion': EMOTIONS[i], 'salience': 30.0},
                          {'emotion': EMOTIONS[j], 'salience': 70.0}]
    return result


# ═════════════════════════════════════════════════════════════════════════════
# Evaluation helpers
# ═════════════════════════════════════════════════════════════════════════════

def parse_fn(fn):
    parts = fn.split('_')
    if parts[1] == 'mix':
        return {'mix': 1, 'e1': parts[2], 'e2': parts[3],
                's1': float(parts[4]), 's2': float(parts[5])}
    return {'mix': 0, 'e1': parts[1]}


def evaluate_preds(preds):
    """Return (presence_acc, salience_acc) for a prediction dict."""
    pres_hits, sal_hits, sal_total = 0, 0, 0
    for fn, pred in preds.items():
        meta = parse_fn(fn)
        label_set = {meta['e1']} if meta['mix'] == 0 else {meta['e1'], meta['e2']}
        pred_set  = {p['emotion'] for p in pred}
        if pred_set == label_set:
            pres_hits += 1
        if meta['mix'] == 1:
            sal_total += 1
            if len(pred) == 2:
                ldict = {meta['e1']: meta['s1'], meta['e2']: meta['s2']}
                pdict = {p['emotion']: float(p['salience']) for p in pred}
                if ldict == pdict:
                    sal_hits += 1
    n = len(preds)
    p = pres_hits / n if n > 0 else 0.0
    s = sal_hits  / sal_total if sal_total > 0 else 0.0
    return p, s


def grid_search_thresholds(probs, filenames, alpha_n=25, beta_n=25):
    """
    Find best (alpha, beta) on a given probability array.
    Returns best_alpha, best_beta, best_presence, best_salience, best_score.
    """
    alphas = np.linspace(0.05, 0.60, alpha_n)
    betas  = np.linspace(0.02, 0.40, beta_n)
    best   = None
    for a in alphas:
        for b in betas:
            preds = probs_to_preds(probs, filenames, float(a), float(b))
            P, S  = evaluate_preds(preds)
            score = 0.5 * P + 0.5 * S
            if best is None or score > best['score']:
                best = {'alpha': float(a), 'beta': float(b),
                        'P': P, 'S': S, 'score': score}
    return best


# ═════════════════════════════════════════════════════════════════════════════
# Probability loading
# ═════════════════════════════════════════════════════════════════════════════

def load_val_probs(probs_dir, model_name, fold):
    """
    Load per-fold validation probs for one model.
    Returns {filename: np.array(6)} or None if not found.
    """
    # Try multiple naming conventions
    candidates = [
        os.path.join(probs_dir, f'{model_name}_val_probs_fold{fold}.npz'),
        os.path.join(probs_dir, f'{model_name}_val_probs_fold{fold}.npz'),
        # Your existing naming from step0
        os.path.join(probs_dir, f's4d_val_probs_fold{fold}.npz')
        if model_name == 's4d' else None,
        os.path.join(probs_dir, f'audio_val_probs_fold{fold}.npz')
        if model_name in ('audio', 'wav2vec', 'wav2vec2') else None,
    ]
    for path in candidates:
        if path and os.path.exists(path):
            data = np.load(path)
            return {fn: data['probs'][i]
                    for i, fn in enumerate(data['filenames'].tolist())}
    return None


def load_test_probs(probs_dir, model_name):
    """
    Load test probs for one model.
    Returns (filenames_list, probs_array) or (None, None).
    """
    candidates = [
        os.path.join(probs_dir, f'{model_name}_test_probs.npz'),
        os.path.join(probs_dir, f's4d_test_probs.npz')
        if model_name == 's4d' else None,
        os.path.join(probs_dir, f'audio_test_probs.npz')
        if model_name in ('audio', 'wav2vec', 'wav2vec2') else None,
    ]
    for path in candidates:
        if path and os.path.exists(path):
            data = np.load(path)
            return data['filenames'].tolist(), data['probs']
    return None, None


def discover_available_models(probs_dir, fold=0):
    """
    Scan probs_dir and return list of model names that have fold-0 val probs.
    """
    models = []
    for f in sorted(Path(probs_dir).glob('*_val_probs_fold0.npz')):
        name = f.name.replace('_val_probs_fold0.npz', '')
        models.append(name)
    return models


# ═════════════════════════════════════════════════════════════════════════════
# Fusion
# ═════════════════════════════════════════════════════════════════════════════

def fuse_probs(model_probs_list, weights, filenames):
    """
    Weighted average of probability dicts.
    model_probs_list : list of {filename: np.array(6)}
    weights          : list of floats, same length, will be normalized
    filenames        : list of filenames to include
    Returns: np.array(N, 6)
    """
    w = np.array(weights, dtype=np.float32)
    w = w / w.sum()

    result = []
    for fn in filenames:
        fused = np.zeros(NUM_CLASSES, dtype=np.float32)
        total_w = 0.0
        for mp, wi in zip(model_probs_list, w):
            if fn in mp:
                fused    += wi * mp[fn]
                total_w  += wi
        if total_w > 0:
            fused /= total_w   # re-normalize if some models missing a file
        else:
            fused = np.ones(NUM_CLASSES, dtype=np.float32) / NUM_CLASSES
        result.append(fused)
    return np.stack(result, axis=0)


def grid_search_weights(models_val_probs, val_files, steps=5, verbose=True):
    """
    Grid search over per-model weights. For N models, sweeps a simplex grid.
    For large N this is exponential — we fall back to pair-wise greedy search.
    Returns best_weights (list), best_score, best_alpha, best_beta.
    """
    N = len(models_val_probs)

    if N == 1:
        # Nothing to sweep
        probs = fuse_probs(models_val_probs, [1.0], val_files)
        best  = grid_search_thresholds(probs, val_files)
        return [1.0], best['score'], best['alpha'], best['beta']

    if N == 2:
        # Original 2-model sweep (fine-grained)
        weight_vals = np.linspace(0.0, 1.0, steps * 4 + 1)
        best_result = None
        for w0 in weight_vals:
            w1 = 1.0 - w0
            probs = fuse_probs(models_val_probs, [w0, w1], val_files)
            res   = grid_search_thresholds(probs, val_files)
            if best_result is None or res['score'] > best_result[0]['score']:
                best_result = (res, [float(w0), float(w1)])
        best_thresh, best_w = best_result
        return best_w, best_thresh['score'], best_thresh['alpha'], best_thresh['beta']

    # For N > 2: greedy coordinate ascent (fast, good enough)
    # Start with uniform weights, iteratively optimize one weight at a time
    weights = np.ones(N, dtype=np.float32) / N
    best_score = -1.0
    best_alpha, best_beta = 0.25, 0.15

    for outer_iter in range(3):  # 3 passes of coordinate ascent
        improved = False
        for model_idx in range(N):
            candidates = np.linspace(0.0, 1.0, steps + 1)
            for cand in candidates:
                w_try = weights.copy()
                w_try[model_idx] = cand
                # Renormalize
                if w_try.sum() < 1e-8:
                    continue
                w_norm = w_try / w_try.sum()
                probs  = fuse_probs(models_val_probs, w_norm.tolist(), val_files)
                res    = grid_search_thresholds(probs, val_files)
                if res['score'] > best_score:
                    best_score = res['score']
                    best_alpha = res['alpha']
                    best_beta  = res['beta']
                    weights    = w_norm.copy()
                    improved   = True
        if verbose:
            print(f'    Coord ascent iter {outer_iter+1}: score={best_score:.4f}  '
                  f'weights={np.round(weights, 3).tolist()}')
        if not improved:
            break

    return weights.tolist(), best_score, best_alpha, best_beta


# ═════════════════════════════════════════════════════════════════════════════
# VALIDATE command
# ═════════════════════════════════════════════════════════════════════════════

def cmd_validate(args):
    import pandas as pd
    os.makedirs(args.output_dir, exist_ok=True)

    df = pd.read_csv(args.metadata_csv)
    df['filename'] = df['filename'].str.strip()

    # Discover all available models
    if args.models:
        model_names = args.models
    else:
        model_names = discover_available_models(args.probs_dir)
        if not model_names:
            print(f'ERROR: No val prob files found in {args.probs_dir}')
            print('Expected files like: <model>_val_probs_fold0.npz')
            sys.exit(1)

    print(f'\n{"="*70}')
    print(f'Multi-Model Ensemble Fusion — Validation')
    print(f'{"="*70}')
    print(f'Models found: {model_names}')
    print(f'Weight mode:  {args.weight_mode}')
    print(f'Output dir:   {args.output_dir}')

    all_fold_results = []
    all_fold_thresholds = []

    for fold in range(5):
        print(f'\n{"─"*70}')
        print(f'Fold {fold}')
        print(f'{"─"*70}')

        val_files = df[df['fold'] == fold]['filename'].tolist()

        # Load probs for each model
        loaded_models = {}
        for name in model_names:
            probs = load_val_probs(args.probs_dir, name, fold)
            if probs is None:
                print(f'  WARNING: No val probs for {name} fold {fold} — skipping this model')
                continue
            # Filter to val files only
            probs_filt = {fn: probs[fn] for fn in val_files if fn in probs}
            if not probs_filt:
                print(f'  WARNING: {name} fold {fold} has no matching val files')
                continue
            loaded_models[name] = probs_filt
            print(f'  Loaded {name}: {len(probs_filt)} val samples')

        if not loaded_models:
            print(f'  No models loaded for fold {fold}, skipping')
            continue

        # Individual model baselines
        print(f'\n  Individual model scores:')
        for name, mp in loaded_models.items():
            fns   = [f for f in val_files if f in mp]
            probs = np.stack([mp[f] for f in fns])
            res   = grid_search_thresholds(probs, fns)
            print(f'    {name:<25}  P={res["P"]:.4f}  S={res["S"]:.4f}  '
                  f'Score={res["score"]:.4f}  α={res["alpha"]:.2f}  β={res["beta"]:.2f}')

        # Common val files across all loaded models
        common_fns = val_files
        for mp in loaded_models.values():
            common_fns = [f for f in common_fns if f in mp]
        print(f'\n  Common val files: {len(common_fns)} / {len(val_files)}')

        models_list  = list(loaded_models.values())
        models_names = list(loaded_models.keys())

        # ── Weight strategy ───────────────────────────────────────────────────
        if args.weight_mode in ('uniform', 'equal'):
            weights = [1.0 / len(models_list)] * len(models_list)
            fused_probs = fuse_probs(models_list, weights, common_fns)
            res = grid_search_thresholds(fused_probs, common_fns)
            best_weights = weights
            best_alpha   = res['alpha']
            best_beta    = res['beta']
            best_score   = res['score']
            best_P       = res['P']
            best_S       = res['S']

        elif args.weight_mode == 'grid':
            print(f'  Running weight grid search ({args.weight_steps} steps per model)...')
            best_weights, best_score, best_alpha, best_beta = grid_search_weights(
                models_list, common_fns, steps=args.weight_steps, verbose=True,
            )
            fused_probs = fuse_probs(models_list, best_weights, common_fns)
            res = grid_search_thresholds(fused_probs, common_fns)
            best_P, best_S = res['P'], res['S']

        else:
            raise ValueError(f'Unknown weight_mode: {args.weight_mode}')

        print(f'\n  BEST ENSEMBLE fold {fold}:')
        print(f'    Score={best_score:.4f}  P={best_P:.4f}  S={best_S:.4f}')
        print(f'    alpha={best_alpha:.3f}  beta={best_beta:.3f}')
        print(f'    Weights: ' +
              '  '.join(f'{n}={w:.3f}' for n, w in zip(models_names, best_weights)))

        fold_result = {
            'fold': fold,
            'models': models_names,
            'weights': best_weights,
            'alpha': best_alpha,
            'beta':  best_beta,
            'P':     best_P,
            'S':     best_S,
            'score': best_score,
        }
        all_fold_results.append(fold_result)
        all_fold_thresholds.append({'alpha': best_alpha, 'beta': best_beta,
                                    'weights': best_weights})

        # Save per-fold result
        fold_dir = os.path.join(args.output_dir, f'fold{fold}')
        os.makedirs(fold_dir, exist_ok=True)
        with open(os.path.join(fold_dir, 'ensemble_best.json'), 'w') as f:
            json.dump(fold_result, f, indent=2)

    if not all_fold_results:
        print('ERROR: No folds processed.')
        sys.exit(1)

    # ── Cross-fold summary ────────────────────────────────────────────────────
    print(f'\n{"="*70}')
    print(f'CROSS-FOLD SUMMARY')
    print(f'{"="*70}')

    mean_P     = np.mean([r['P']     for r in all_fold_results])
    mean_S     = np.mean([r['S']     for r in all_fold_results])
    mean_score = np.mean([r['score'] for r in all_fold_results])
    std_P      = np.std( [r['P']     for r in all_fold_results])
    std_S      = np.std( [r['S']     for r in all_fold_results])
    std_score  = np.std( [r['score'] for r in all_fold_results])

    print(f'\n  P={mean_P:.4f}±{std_P:.4f}  '
          f'S={mean_S:.4f}±{std_S:.4f}  '
          f'Score={mean_score:.4f}±{std_score:.4f}')

    # ── IDEA 5: Average thresholds across folds ───────────────────────────────
    avg_alpha   = float(np.mean([r['alpha']   for r in all_fold_results]))
    avg_beta    = float(np.mean([r['beta']    for r in all_fold_results]))
    # Average weights per model position
    n_models = len(all_fold_results[0]['weights'])
    avg_weights = [
        float(np.mean([r['weights'][i] for r in all_fold_results
                        if len(r['weights']) > i]))
        for i in range(n_models)
    ]
    # Renormalize
    avg_weights_sum = sum(avg_weights)
    avg_weights = [w / avg_weights_sum for w in avg_weights]

    print(f'\n  [IDEA 5] Fold-averaged thresholds (robust to val→test drop):')
    print(f'    alpha={avg_alpha:.4f} (was using single-fold: '
          f'{[r["alpha"] for r in all_fold_results]})')
    print(f'    beta ={avg_beta:.4f} (was using single-fold: '
          f'{[r["beta"]  for r in all_fold_results]})')
    print(f'    weights (avg): '
          + '  '.join(f'{n}={w:.3f}' for n, w in
                      zip(all_fold_results[0]['models'], avg_weights)))

    # Validate averaged thresholds on each fold
    print(f'\n  Evaluating fold-averaged thresholds on each fold:')
    avg_P_list, avg_S_list = [], []
    for fold in range(5):
        val_files = df[df['fold'] == fold]['filename'].tolist()
        loaded_models = {}
        for name in model_names:
            probs = load_val_probs(args.probs_dir, name, fold)
            if probs:
                loaded_models[name] = {fn: probs[fn] for fn in val_files if fn in probs}

        if not loaded_models:
            continue
        common_fns  = [f for f in val_files
                       if all(f in mp for mp in loaded_models.values())]
        models_list = list(loaded_models.values())
        fused = fuse_probs(models_list, avg_weights, common_fns)
        preds = probs_to_preds(fused, common_fns, avg_alpha, avg_beta)
        P, S  = evaluate_preds(preds)
        avg_P_list.append(P)
        avg_S_list.append(S)
        print(f'    Fold {fold}: P={P:.4f}  S={S:.4f}  '
              f'Score={0.5*P+0.5*S:.4f}')

    avg_robust_P     = float(np.mean(avg_P_list))
    avg_robust_S     = float(np.mean(avg_S_list))
    avg_robust_score = float(0.5 * avg_robust_P + 0.5 * avg_robust_S)
    print(f'    Mean with averaged thresholds: '
          f'P={avg_robust_P:.4f}  S={avg_robust_S:.4f}  '
          f'Score={avg_robust_score:.4f}')
    print(f'    (vs per-fold best thresholds:  '
          f'P={mean_P:.4f}  S={mean_S:.4f}  Score={mean_score:.4f})')

    # ── Save summary ──────────────────────────────────────────────────────────
    summary = {
        'models': model_names,
        'weight_mode': args.weight_mode,
        # Per-fold best thresholds
        'per_fold_best': all_fold_results,
        'per_fold_best_mean_P':     float(mean_P),
        'per_fold_best_mean_S':     float(mean_S),
        'per_fold_best_mean_score': float(mean_score),
        # IDEA 5: fold-averaged thresholds
        'avg_alpha':   avg_alpha,
        'avg_beta':    avg_beta,
        'avg_weights': avg_weights,
        'avg_robust_P':     avg_robust_P,
        'avg_robust_S':     avg_robust_S,
        'avg_robust_score': avg_robust_score,
        # Recommendation: use averaged thresholds for submission
        'RECOMMENDED_alpha':   avg_alpha,
        'RECOMMENDED_beta':    avg_beta,
        'RECOMMENDED_weights': avg_weights,
        'RECOMMENDED_models':  model_names,
    }
    summary_path = os.path.join(args.output_dir, 'val_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f'\nSaved: {summary_path}')
    print(f'\nNext step:')
    print(f'  python ensemble_fusion.py submit \\')
    print(f'    --probs_dir {args.probs_dir} \\')
    print(f'    --val_summary {summary_path} \\')
    print(f'    --submission_template <path> \\')
    print(f'    --output_path submission_ensemble.json')


# ═════════════════════════════════════════════════════════════════════════════
# SUBMIT command
# ═════════════════════════════════════════════════════════════════════════════

def cmd_submit(args):
    # Load summary from validate step
    with open(args.val_summary, 'r') as f:
        summary = json.load(f)

    model_names = summary['RECOMMENDED_models']
    weights     = summary['RECOMMENDED_weights']
    alpha       = summary['RECOMMENDED_alpha']
    beta        = summary['RECOMMENDED_beta']

    print(f'\n{"="*70}')
    print(f'Multi-Model Ensemble Fusion — Test Submission')
    print(f'{"="*70}')
    print(f'Models:  {model_names}')
    print(f'Weights: {[round(w, 4) for w in weights]}')
    print(f'Alpha (presence threshold):  {alpha:.4f}')
    print(f'Beta  (salience threshold):  {beta:.4f}')
    print(f'[These are fold-averaged values for robustness — Idea 5]')

    # Determine test filenames from template
    if args.submission_template:
        with open(args.submission_template, 'r') as f:
            template = json.load(f)
        test_movs  = list(template['predictions'].keys())
        test_stems = [fn.replace('.mov', '') for fn in test_movs]
    else:
        # Discover from first model's test probs
        fns, _ = load_test_probs(args.probs_dir, model_names[0])
        if fns is None:
            print('ERROR: No submission template and no test probs found.')
            sys.exit(1)
        test_stems = fns
        test_movs  = [f + '.mov' for f in test_stems]

    print(f'Test samples: {len(test_stems)}')

    # Load test probs for each model
    models_test_probs = []
    loaded_names = []
    for name, w in zip(model_names, weights):
        fns, probs = load_test_probs(args.probs_dir, name)
        if fns is None:
            print(f'  WARNING: No test probs for {name} — excluding from ensemble')
            continue
        prob_dict = {fn: probs[i] for i, fn in enumerate(fns)}
        models_test_probs.append(prob_dict)
        loaded_names.append(name)
        print(f'  Loaded test probs: {name} ({len(fns)} samples)')

    if not models_test_probs:
        print('ERROR: No test probs loaded.')
        sys.exit(1)

    # Realign weights to loaded models
    loaded_weights = [weights[model_names.index(n)] for n in loaded_names]
    loaded_weights_sum = sum(loaded_weights)
    loaded_weights = [w / loaded_weights_sum for w in loaded_weights]
    print(f'\nFinal weights: '
          + '  '.join(f'{n}={w:.3f}' for n, w in zip(loaded_names, loaded_weights)))

    # Fuse
    fused_probs = fuse_probs(models_test_probs, loaded_weights, test_stems)
    preds = probs_to_preds(fused_probs, test_stems, alpha, beta)

    # Build submission
    submission = {'predictions': {}}
    for stem, mov in zip(test_stems, test_movs):
        if stem in preds:
            submission['predictions'][mov] = preds[stem]
        elif args.submission_template:
            # Fallback: copy from template
            submission['predictions'][mov] = template['predictions'][mov]

    # Stats
    n_single = sum(1 for v in submission['predictions'].values() if len(v) == 1)
    n_blend  = sum(1 for v in submission['predictions'].values() if len(v) == 2)
    print(f'\nPrediction breakdown:')
    print(f'  Total:  {len(submission["predictions"])}')
    print(f'  Single: {n_single}  ({100*n_single/len(submission["predictions"]):.1f}%)')
    print(f'  Blend:  {n_blend}   ({100*n_blend/len(submission["predictions"]):.1f}%)')

    # Blend salience breakdown
    sal_50 = sum(1 for v in submission['predictions'].values()
                 if len(v) == 2 and v[0]['salience'] == 50.0)
    sal_70 = sum(1 for v in submission['predictions'].values()
                 if len(v) == 2 and v[0]['salience'] != 50.0)
    print(f'  Blend 50/50: {sal_50}  |  Blend 70/30: {sal_70}')

    os.makedirs(os.path.dirname(os.path.abspath(args.output_path)), exist_ok=True)
    with open(args.output_path, 'w') as f:
        json.dump(submission, f, indent=4)
    print(f'\nSubmission saved: {args.output_path}')


# ═════════════════════════════════════════════════════════════════════════════
# Entry point
# ═════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser('BlEmoRe Multi-Model Ensemble Fusion')
    sub = parser.add_subparsers(dest='command')

    # ── validate ──────────────────────────────────────────────────────────────
    val_p = sub.add_parser('validate', help='Run CV fusion and find best weights/thresholds')
    val_p.add_argument('--probs_dir',    required=True,
                       help='Directory with all *_val_probs_fold{N}.npz files')
    val_p.add_argument('--metadata_csv', required=True)
    val_p.add_argument('--output_dir',   default='results/ensemble')
    val_p.add_argument('--models',       nargs='+', default=None,
                       help='Model names to include. Auto-discovered if not set.')
    val_p.add_argument('--weight_mode',  default='grid',
                       choices=['grid', 'uniform', 'equal'],
                       help='grid=optimize weights, uniform=equal weights')
    val_p.add_argument('--weight_steps', type=int, default=5,
                       help='Steps per model in grid search (5 is fast, 10 is thorough)')

    # ── submit ────────────────────────────────────────────────────────────────
    sub_p = sub.add_parser('submit', help='Generate test submission using saved val summary')
    sub_p.add_argument('--probs_dir',             required=True)
    sub_p.add_argument('--val_summary',           required=True,
                       help='Path to val_summary.json from validate step')
    sub_p.add_argument('--submission_template',   default='')
    sub_p.add_argument('--output_path',           default='submission_ensemble.json')

    args = parser.parse_args()

    if args.command == 'validate':
        cmd_validate(args)
    elif args.command == 'submit':
        cmd_submit(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()