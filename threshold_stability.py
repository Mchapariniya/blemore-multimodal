#!/usr/bin/env python3
"""
threshold_stability.py
======================
Before using your last submission, run this script to answer:

  "Is this val improvement REAL or just actor-specific noise?"

It uses three methods:
  1. Bootstrap confidence intervals — how much variance is there in the
     val score across resamples? If CI is wide, don't trust the improvement.

  2. Cross-actor leave-one-out — remove one actor at a time and recompute
     the score. If the improvement disappears when certain actors are removed,
     it is actor-specific and will not transfer to test.

  3. Fold consistency check — does the new config beat the old one on
     ALL folds, or just some? Consistent improvement = real. Inconsistent = noise.

THE RULE:
  A parameter change is SAFE to submit if:
    - It improves score on ALL 5 folds (fold consistency)
    - The bootstrap 95% CI of the improvement does not include 0
    - The leave-one-actor-out improvement is positive for >80% of actors

  A parameter change is UNSAFE if:
    - It improves val salience by more than 0.05 in one step
    - The improvement disappears when any single actor is removed
    - Fold improvements are inconsistent (some folds win, some lose)

Usage:
    python threshold_stability.py \\
        --probs_dir    results/all_probs1 \\
        --metadata_csv BlEmoRe/train_metadata.csv \\
        --config_old   "0.1554,0.1087" \\
        --config_new   "0.2153,0.1087" \\
        --weights_json '{"HiCMAE":0.261,...}'  # or omit for equal weights
"""

import argparse
import numpy as np
import pandas as pd
import os
from pathlib import Path

EMOTIONS = ['ang', 'disg', 'fea', 'hap', 'sad', 'neu']
NEUTRAL  = 5
NUM_CLASSES = 6


# =============================================================================
# Core prediction and scoring
# =============================================================================

def predict(probs, alpha, beta):
    pres, sal = [], []
    for vec in probs:
        vec = vec.copy()
        top = int(np.argmax(vec))
        if vec[top] < alpha:
            pres.append(frozenset([top])); sal.append({top: 100}); continue
        vec[vec < alpha] = 0.0
        nz = np.where(vec > 0)[0]
        if len(nz) == 1 or NEUTRAL in nz:
            best = int(np.argmax(vec))
            pres.append(frozenset([best])); sal.append({best: 100}); continue
        i, j = int(nz[0]), int(nz[1])
        p1, p2 = float(vec[i]), float(vec[j])
        pres.append(frozenset([i, j]))
        if abs(p1 - p2) <= beta:
            sal.append({i: 50, j: 50})
        elif p1 > p2:
            sal.append({i: 70, j: 30})
        else:
            sal.append({i: 30, j: 70})
    return pres, sal


def score(pp, sp, pg, sg):
    N = len(pp)
    P = sum(p == g for p, g in zip(pp, pg)) / N
    S = sum(p == g and s == gs
            for p, s, g, gs in zip(pp, sp, pg, sg)) / N
    return P, S, 0.5 * P + 0.5 * S


def parse_labels(df_sub):
    pres, sal = [], []
    for _, row in df_sub.iterrows():
        if row['mix'] == 0:
            idx = EMOTIONS.index(row['emotion_1'])
            pres.append(frozenset([idx]))
            sal.append({idx: 100})
        else:
            i1 = EMOTIONS.index(row['emotion_1'])
            i2 = EMOTIONS.index(row['emotion_2'])
            pres.append(frozenset([i1, i2]))
            sal.append({i1: int(round(row['emotion_1_salience'])),
                        i2: int(round(row['emotion_2_salience']))})
    return pres, sal


# =============================================================================
# Feature loading
# =============================================================================

def load_fuse(probs_dir, encoders, weights, fold, val_files):
    fused   = np.zeros((len(val_files), NUM_CLASSES), dtype=np.float32)
    total_w = np.zeros(len(val_files), dtype=np.float32)
    for enc in encoders:
        p = os.path.join(probs_dir, f'{enc}_val_probs_fold{fold}.npz')
        if not os.path.exists(p):
            continue
        data = np.load(p)
        w    = weights.get(enc, 1.0)
        fn2i = {fn: i for i, fn in enumerate(data['filenames'].tolist())}
        for k, fn in enumerate(val_files):
            if fn in fn2i:
                fused[k]   += w * data['probs'][fn2i[fn]]
                total_w[k] += w
    mask = total_w > 0
    fused[mask] /= total_w[mask, None]
    fused[~mask] = 1.0 / NUM_CLASSES
    return fused


# =============================================================================
# Method 1: Fold consistency
# =============================================================================

def fold_consistency(probs_dir, encoders, weights, df,
                     alpha_old, beta_old, alpha_new, beta_new):
    print(f'\n── METHOD 1: FOLD CONSISTENCY ──────────────────────────────')
    print(f'  Does new config beat old on EVERY fold?')
    print(f'  {"Fold":>4}  {"Old_Sc":>8}  {"New_Sc":>8}  {"Δ":>8}  {"Win?":>6}')
    print(f'  {"─"*44}')

    wins = 0
    deltas = []
    for fold in range(5):
        fold_df   = df[df['fold'] == fold]
        val_files = fold_df['filename'].tolist()
        pres_gt, sal_gt = parse_labels(fold_df)
        probs = load_fuse(probs_dir, encoders, weights, fold, val_files)

        pp, sp   = predict(probs, alpha_old, beta_old)
        _, _, sc_old = score(pp, sp, pres_gt, sal_gt)

        pp, sp   = predict(probs, alpha_new, beta_new)
        _, _, sc_new = score(pp, sp, pres_gt, sal_gt)

        delta = sc_new - sc_old
        win   = delta > 0
        if win:
            wins += 1
        deltas.append(delta)
        print(f'  {fold:>4}  {sc_old:>8.4f}  {sc_new:>8.4f}  {delta:>+8.4f}  {"✓" if win else "✗":>6}')

    print(f'  {"─"*44}')
    print(f'  Wins: {wins}/5  Mean Δ: {np.mean(deltas):+.4f}  '
          f'Min Δ: {min(deltas):+.4f}')

    if wins == 5:
        verdict = 'SAFE — wins all 5 folds'
    elif wins >= 4:
        verdict = 'PROBABLY SAFE — wins 4/5 folds, check bootstrap'
    elif wins >= 3:
        verdict = 'BORDERLINE — only 3/5 folds, do not submit'
    else:
        verdict = 'UNSAFE — do not submit this change'

    print(f'\n  Verdict: {verdict}')
    return wins, deltas


# =============================================================================
# Method 2: Bootstrap confidence intervals
# =============================================================================

def bootstrap_ci(probs_all, pres_gt_all, sal_gt_all,
                 alpha_old, beta_old, alpha_new, beta_new,
                 n_bootstrap=2000, ci=95):
    print(f'\n── METHOD 2: BOOTSTRAP CI ({n_bootstrap} resamples) ────────────────────')
    print(f'  "Is the improvement statistically real or could it be luck?"')

    N = len(probs_all)
    delta_scores = []
    delta_P      = []
    delta_S      = []

    rng = np.random.default_rng(42)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, N, size=N)
        p_b  = probs_all[idx]
        pg_b = [pres_gt_all[i] for i in idx]
        sg_b = [sal_gt_all[i]  for i in idx]

        pp, sp       = predict(p_b, alpha_old, beta_old)
        P_o, S_o, sc_o = score(pp, sp, pg_b, sg_b)

        pp, sp       = predict(p_b, alpha_new, beta_new)
        P_n, S_n, sc_n = score(pp, sp, pg_b, sg_b)

        delta_scores.append(sc_n  - sc_o)
        delta_P.append(P_n  - P_o)
        delta_S.append(S_n  - S_o)

    lo = (100 - ci) / 2
    hi = 100 - lo

    def ci_str(deltas):
        arr = np.array(deltas)
        l, h = np.percentile(arr, [lo, hi])
        m    = np.mean(arr)
        safe = '✓ REAL' if l > 0 else ('✗ NOISE' if h < 0 else '? UNCERTAIN')
        return m, l, h, safe

    m_sc, l_sc, h_sc, v_sc = ci_str(delta_scores)
    m_P,  l_P,  h_P,  v_P  = ci_str(delta_P)
    m_S,  l_S,  h_S,  v_S  = ci_str(delta_S)

    print(f'\n  {ci}% Bootstrap CI for improvement (new − old):')
    print(f'  {"Metric":<10} {"Mean":>8}  {"CI_low":>8}  {"CI_high":>8}  {"Verdict":>12}')
    print(f'  {"─"*52}')
    print(f'  {"Score":<10} {m_sc:>+8.4f}  {l_sc:>+8.4f}  {h_sc:>+8.4f}  {v_sc:>12}')
    print(f'  {"Presence":<10} {m_P:>+8.4f}  {l_P:>+8.4f}  {h_P:>+8.4f}  {v_P:>12}')
    print(f'  {"Salience":<10} {m_S:>+8.4f}  {l_S:>+8.4f}  {h_S:>+8.4f}  {v_S:>12}')

    print(f'\n  Interpretation:')
    print(f'    ✓ REAL     = 95% CI entirely above 0 → safe to trust')
    print(f'    ✗ NOISE    = 95% CI entirely below 0 → change hurts')
    print(f'    ? UNCERTAIN= CI crosses 0 → could go either way, do NOT submit')

    return v_sc, v_P, v_S


# =============================================================================
# Method 3: Leave-one-actor-out
# =============================================================================

def leave_one_actor_out(probs_dir, encoders, weights, df,
                        alpha_old, beta_old, alpha_new, beta_new):
    print(f'\n── METHOD 3: LEAVE-ONE-ACTOR-OUT ───────────────────────────')
    print(f'  "Does improvement depend on specific actors or is it general?"')

    actors = df['video_id'].unique()
    n_positive = 0
    n_total    = 0
    worst_actor = None
    worst_delta = 999

    # Build full val probs
    all_probs, all_pres, all_sal, all_actors_per_clip = [], [], [], []
    for fold in range(5):
        fold_df   = df[df['fold'] == fold]
        val_files = fold_df['filename'].tolist()
        pres_gt, sal_gt = parse_labels(fold_df)
        probs = load_fuse(probs_dir, encoders, weights, fold, val_files)
        all_probs.append(probs)
        all_pres.extend(pres_gt)
        all_sal.extend(sal_gt)
        all_actors_per_clip.extend(fold_df['video_id'].tolist())

    all_probs_arr = np.concatenate(all_probs)
    all_actors_arr = np.array(all_actors_per_clip)

    for actor in actors:
        mask     = all_actors_arr != actor   # leave this actor OUT
        p_sub    = all_probs_arr[mask]
        pg_sub   = [all_pres[i] for i in range(len(all_pres)) if mask[i]]
        sg_sub   = [all_sal[i]  for i in range(len(all_sal))  if mask[i]]

        if len(p_sub) == 0:
            continue

        pp, sp       = predict(p_sub, alpha_old, beta_old)
        _, _, sc_old = score(pp, sp, pg_sub, sg_sub)

        pp, sp       = predict(p_sub, alpha_new, beta_new)
        _, _, sc_new = score(pp, sp, pg_sub, sg_sub)

        delta = sc_new - sc_old
        if delta > 0:
            n_positive += 1
        if delta < worst_delta:
            worst_delta = delta
            worst_actor = actor
        n_total += 1

    pct_positive = 100 * n_positive / n_total
    print(f'\n  Improvement holds when removing each actor:')
    print(f'  Positive for {n_positive}/{n_total} actors ({pct_positive:.1f}%)')
    print(f'  Worst case: remove actor {worst_actor} → Δ = {worst_delta:+.4f}')

    if pct_positive >= 85:
        verdict = 'SAFE — improvement is general across actors'
    elif pct_positive >= 70:
        verdict = 'PROBABLY SAFE — improvement holds for most actors'
    elif pct_positive >= 50:
        verdict = 'BORDERLINE — actor-dependent, risky to submit'
    else:
        verdict = 'UNSAFE — improvement driven by specific actors, will not transfer'

    print(f'\n  Verdict: {verdict}')
    return pct_positive, worst_delta


# =============================================================================
# Main
# =============================================================================

def main():
    ap = argparse.ArgumentParser('Threshold stability analysis')
    ap.add_argument('--probs_dir',    required=True)
    ap.add_argument('--metadata_csv', required=True)
    ap.add_argument('--config_old',   default='0.1554,0.1087',
                    help='alpha,beta for old config')
    ap.add_argument('--config_new',   default='0.2153,0.1087',
                    help='alpha,beta for new config')
    ap.add_argument('--encoders', nargs='+',
                    default=['HiCMAE', 'WavLM_large', 'audio', 's4d',
                             'CLIP', 'DINOv2', 'DINOv3', 'ImageBind', 'VideoSwin'])
    ap.add_argument('--equal_weights', action='store_true', default=True)
    ap.add_argument('--weights_json',  default=None)
    ap.add_argument('--n_bootstrap',   type=int, default=2000)
    args = ap.parse_args()

    alpha_old, beta_old = map(float, args.config_old.split(','))
    alpha_new, beta_new = map(float, args.config_new.split(','))

    if args.weights_json:
        import json
        weights = json.loads(args.weights_json)
    else:
        weights = {enc: 1.0 for enc in args.encoders}

    df = pd.read_csv(args.metadata_csv)
    df['filename'] = df['filename'].str.strip()

    print('=' * 60)
    print('THRESHOLD STABILITY ANALYSIS')
    print('=' * 60)
    print(f'\n  OLD: alpha={alpha_old:.4f}  beta={beta_old:.4f}')
    print(f'  NEW: alpha={alpha_new:.4f}  beta={beta_new:.4f}')
    print(f'\n  KEY RULE:')
    print(f'  Submit only if ALL THREE methods say SAFE or REAL.')
    print(f'  If ANY method says UNSAFE or UNCERTAIN → do not submit.')

    # Method 1
    wins, deltas = fold_consistency(
        args.probs_dir, args.encoders, weights, df,
        alpha_old, beta_old, alpha_new, beta_new)

    # Build full probs for methods 2 and 3
    all_probs, all_pres, all_sal = [], [], []
    for fold in range(5):
        fold_df   = df[df['fold'] == fold]
        val_files = fold_df['filename'].tolist()
        pres_gt, sal_gt = parse_labels(fold_df)
        probs = load_fuse(args.probs_dir, args.encoders, weights,
                          fold, val_files)
        all_probs.append(probs)
        all_pres.extend(pres_gt)
        all_sal.extend(sal_gt)
    all_probs_arr = np.concatenate(all_probs)

    # Method 2
    v_sc, v_P, v_S = bootstrap_ci(
        all_probs_arr, all_pres, all_sal,
        alpha_old, beta_old, alpha_new, beta_new,
        n_bootstrap=args.n_bootstrap)

    # Method 3
    pct_pos, worst = leave_one_actor_out(
        args.probs_dir, args.encoders, weights, df,
        alpha_old, beta_old, alpha_new, beta_new)

    # Final verdict
    print(f'\n{"="*60}')
    print(f'FINAL VERDICT')
    print(f'{"="*60}')

    safe_fold      = wins == 5
    safe_bootstrap = '✓' in v_sc
    safe_actor     = pct_pos >= 80

    print(f'\n  Method 1 (fold consistency):   {"✓ SAFE" if safe_fold else "✗ RISKY"} '
          f'({wins}/5 folds)')
    print(f'  Method 2 (bootstrap CI score): {"✓ SAFE" if safe_bootstrap else "✗ RISKY"} '
          f'({v_sc})')
    print(f'  Method 3 (leave-one-actor):    {"✓ SAFE" if safe_actor else "✗ RISKY"} '
          f'({pct_pos:.0f}% actors)')

    n_safe = sum([safe_fold, safe_bootstrap, safe_actor])

    print()
    if n_safe == 3:
        print('  ✓✓✓ ALL THREE SAFE — SUBMIT THIS CHANGE')
    elif n_safe == 2:
        print('  ⚠ TWO OF THREE SAFE — HIGH RISK, consider carefully')
        print('  If this is your last submission: DO NOT SUBMIT')
    else:
        print('  ✗ DO NOT SUBMIT — change is not reliable')

    print(f'\n  Special warning for BETA changes:')
    if abs(beta_new - beta_old) > 0.01:
        s_improvement = np.mean([predict(all_probs_arr[i:i+1],
                                         alpha_new, beta_new)[0]
                                 for i in range(min(10, len(all_probs_arr)))])
        # Compute actual salience delta
        pp_o, sp_o = predict(all_probs_arr, alpha_old, beta_old)
        pp_n, sp_n = predict(all_probs_arr, alpha_new, beta_new)
        _, S_o, _  = score(pp_o, sp_o, all_pres, all_sal)
        _, S_n, _  = score(pp_n, sp_n, all_pres, all_sal)
        s_delta    = S_n - S_o
        print(f'  Beta changed: {beta_old:.4f} → {beta_new:.4f}')
        print(f'  Salience delta on val: {s_delta:+.4f}')
        if s_delta > 0.05:
            print(f'  ⚠ WARNING: Salience improved by >{0.05:.2f} from beta change alone.')
            print(f'    This is ACTOR-SPECIFIC and will likely NOT transfer to test.')
            print(f'    DO NOT change beta on your last submission.')
        elif s_delta > 0.03:
            print(f'  ⚠ CAUTION: Salience improved by {s_delta:.3f}. Borderline risky.')
        else:
            print(f'  ✓ Salience delta is small ({s_delta:+.4f}). Beta change is moderate.')
    else:
        print(f'  Beta unchanged — no salience stability risk.')


if __name__ == '__main__':
    main()