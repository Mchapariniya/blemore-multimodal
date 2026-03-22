#!/usr/bin/env python3
"""
Aggregate 5-fold cross-validation results and report summary statistics.
Also can generate test set predictions using ensemble of fold models.
"""

import os
import json
import argparse
import numpy as np


def aggregate_fold_results(output_dir):
    """
    Read best_results.json from each fold and compute summary statistics.
    """
    fold_results = []
    
    for fold in range(5):
        result_path = os.path.join(output_dir, f'fold_{fold}', 'best_results.json')
        if os.path.exists(result_path):
            with open(result_path, 'r') as f:
                result = json.load(f)
                fold_results.append(result)
                print(f"Fold {fold}: "
                      f"Presence={result['acc_presence']:.4f}, "
                      f"Salience={result['acc_salience']:.4f}, "
                      f"Combined={result['combined']:.4f}, "
                      f"Epoch={result['best_epoch']}, "
                      f"alpha={result['alpha']:.2f}, beta={result['beta']:.2f}")
        else:
            print(f"Fold {fold}: NOT FOUND at {result_path}")
    
    if not fold_results:
        print("No fold results found!")
        return
    
    # Compute statistics
    presences = [r['acc_presence'] for r in fold_results]
    saliences = [r['acc_salience'] for r in fold_results]
    combineds = [r['combined'] for r in fold_results]
    
    print(f"\n{'='*60}")
    print(f"5-Fold Cross-Validation Summary ({len(fold_results)} folds)")
    print(f"{'='*60}")
    print(f"ACC_presence:  {np.mean(presences):.4f} ± {np.std(presences):.4f}")
    print(f"ACC_salience:  {np.mean(saliences):.4f} ± {np.std(saliences):.4f}")
    print(f"Combined:      {np.mean(combineds):.4f} ± {np.std(combineds):.4f}")
    print(f"{'='*60}")
    
    # Comparison with BlEmoRe baselines
    print(f"\nComparison with BlEmoRe Validation Baselines:")
    print(f"  ImageBind + WavLM:   Presence=0.345±0.035, Salience=0.170±0.055")
    print(f"  WavLM:               Presence=0.265±0.027, Salience=0.121±0.012")
    print(f"  VideoMAEv2:          Presence=0.260±0.030, Salience=0.124±0.027")
    print(f"  S4D (ours):          Presence={np.mean(presences):.3f}±{np.std(presences):.3f}, "
          f"Salience={np.mean(saliences):.3f}±{np.std(saliences):.3f}")
    
    # Save summary
    summary = {
        'num_folds': len(fold_results),
        'fold_results': fold_results,
        'acc_presence_mean': float(np.mean(presences)),
        'acc_presence_std': float(np.std(presences)),
        'acc_salience_mean': float(np.mean(saliences)),
        'acc_salience_std': float(np.std(saliences)),
        'combined_mean': float(np.mean(combineds)),
        'combined_std': float(np.std(combineds)),
    }
    
    summary_path = os.path.join(output_dir, 'cv_summary.json')
    with open(summary_path, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"\nSummary saved to {summary_path}")
    
    return summary


def print_per_fold_detail(output_dir):
    """Print detailed per-fold training logs."""
    for fold in range(5):
        log_path = os.path.join(output_dir, f'fold_{fold}', 'results_log.json')
        if os.path.exists(log_path):
            with open(log_path, 'r') as f:
                log = json.load(f)
            
            print(f"\n--- Fold {fold} Training History ---")
            print(f"{'Epoch':>5} {'TrainLoss':>10} {'ValLoss':>10} "
                  f"{'Presence':>10} {'Salience':>10} {'Combined':>10}")
            for entry in log:
                print(f"{entry['epoch']:>5d} "
                      f"{entry['train_loss']:>10.4f} "
                      f"{entry['val_loss']:>10.4f} "
                      f"{entry['acc_presence']:>10.4f} "
                      f"{entry['acc_salience']:>10.4f} "
                      f"{entry['combined']:>10.4f}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_dir', type=str, default='results/blemore_s4d_5fold')
    parser.add_argument('--detail', action='store_true', help='Show per-fold training history')
    args = parser.parse_args()
    
    aggregate_fold_results(args.output_dir)
    
    if args.detail:
        print_per_fold_detail(args.output_dir)
