"""
BlEmoRe post-processing: convert softmax probability vectors to
BlEmoRe-format predictions via alpha/beta thresholding.

This is an exact port of the official BlEmoRe repository logic from:
  model/post_process.py  (probs2dict, get_top_2_predictions, grid_search_thresholds)
  trainer/trainer.py     (val_score = 0.5*presence + 0.5*salience)

Key design decisions from the official code:
  1. get_top_2_predictions(): zero out everything except the top-2 probabilities
     BEFORE applying any threshold. This is applied first, always.
  2. alpha (presence threshold): minimum probability for a class to be "present"
     after top-2 masking. If top-1 < alpha, predict top-1 as single (100.0).
  3. Neutral suppression: if neutral appears in top-2, collapse to single emotion.
  4. beta (salience threshold): maximum absolute DIFFERENCE between p1 and p2
     to call the blend 50/50 (equal). If |p1-p2| <= beta → 50/50, else 70/30.
  5. Grid search: alpha in linspace(0.05, 0.95, 20),
                  beta  in linspace(0.05, 0.95, 20).
  6. Best model: maximise 0.5*acc_presence + 0.5*acc_salience  (mean, not sum).

Emotion index order (must match training labels):
  ang=0, disg=1, fea=2, hap=3, sad=4, neu=5   ← official order
"""

import numpy as np
from typing import Dict, List, Tuple

from blemore_accuracy import compute_blemore_metrics

# ── Canonical emotion order — matches official config.py ─────────────────────
# IMPORTANT: sad=4, neu=5  (not neu=4, sad=5)
BLEMORE_EMOTIONS = ['ang', 'disg', 'fea', 'hap', 'sad', 'neu']
NEUTRAL_INDEX    = BLEMORE_EMOTIONS.index('neu')   # 5

# Salience values used in the dataset
SAL_SINGLE = 100.0
SAL_HIGH   = 70.0
SAL_EQUAL  = 50.0
SAL_LOW    = 30.0


# ── Step 1: zero out everything except top-2 ─────────────────────────────────

def get_top_2_predictions(y_pred: np.ndarray) -> np.ndarray:
    """
    Keep only the two highest probabilities per row; zero the rest.

    Args:
        y_pred: (N, C) probability array

    Returns:
        (N, C) array with at most 2 non-zero entries per row
    """
    y_pred = np.copy(y_pred)
    sorted_indices = np.argsort(-y_pred, axis=1)        # descending
    top_k_indices  = sorted_indices[:, :2]              # top-2 positions
    mask           = np.zeros_like(y_pred, dtype=bool)
    np.put_along_axis(mask, top_k_indices, True, axis=1)
    y_pred[~mask] = 0.0
    return y_pred


# ── Step 2: convert one probability vector → BlEmoRe prediction dict ─────────

def probs2dict(
    y_pred:             np.ndarray,
    filenames:          List[str],
    presence_threshold: float = 0.1,
    salience_threshold: float = 0.1,
) -> Dict[str, List[Dict]]:
    """
    Exact port of official probs2dict().

    NOTE: y_pred here should already have been masked by get_top_2_predictions().

    Args:
        y_pred:             (N, C) array — already top-2-masked
        filenames:          list of N filenames (stem without extension)
        presence_threshold: alpha — min prob to count a class as present
        salience_threshold: beta  — max |p1-p2| to call the blend 50/50

    Returns:
        {filename: [{'emotion': str, 'salience': float}, ...]}
    """
    y_pred = np.copy(y_pred)
    result = {}

    for fname, vec in zip(filenames, y_pred):
        pred_top_index = int(np.argmax(vec))

        # If even the highest prob is below alpha → single emotion (top-1)
        if vec[pred_top_index] < presence_threshold:
            result[fname] = [{"emotion": BLEMORE_EMOTIONS[pred_top_index],
                               "salience": SAL_SINGLE}]
            continue

        # Zero out anything below alpha
        vec[vec < presence_threshold] = 0.0
        nonzero = np.where(vec > 0)[0]

        # Only one class survived → single emotion
        if len(nonzero) == 1:
            result[fname] = [{"emotion": BLEMORE_EMOTIONS[nonzero[0]],
                               "salience": SAL_SINGLE}]
            continue

        # Neutral in top-2 → always collapse to single emotion
        # (neutral never blends with another emotion in the dataset)
        if NEUTRAL_INDEX in nonzero:
            # nonzero has exactly 2 entries; pick the non-neutral one
            non_neu = [idx for idx in nonzero if idx != NEUTRAL_INDEX]
            if vec[non_neu[0]] >= vec[NEUTRAL_INDEX]:
                result[fname] = [{"emotion": BLEMORE_EMOTIONS[non_neu[0]],
                                   "salience": SAL_SINGLE}]
            else:
                result[fname] = [{"emotion": BLEMORE_EMOTIONS[NEUTRAL_INDEX],
                                   "salience": SAL_SINGLE}]
            continue

        # Blend: exactly two non-neutral classes survived
        i, j   = nonzero[0], nonzero[1]
        p1, p2 = vec[i], vec[j]

        if abs(p1 - p2) <= salience_threshold:
            sal1, sal2 = SAL_EQUAL, SAL_EQUAL
        elif p1 > p2:
            sal1, sal2 = SAL_HIGH, SAL_LOW
        else:
            sal1, sal2 = SAL_LOW, SAL_HIGH

        result[fname] = [
            {"emotion": BLEMORE_EMOTIONS[i], "salience": round(sal1, 1)},
            {"emotion": BLEMORE_EMOTIONS[j], "salience": round(sal2, 1)},
        ]

    return result


# ── Step 3: grid search ───────────────────────────────────────────────────────

def grid_search_thresholds(
    avg_probs:       np.ndarray,
    filenames:       List[str],
    labels_dict:     Dict[str, List[Dict]],
    presence_weight: float = 0.5,
) -> Dict:
    """
    Exact port of official grid_search_thresholds().

    Applies get_top_2_predictions() once, then sweeps alpha × beta.

    scoring = presence_weight * acc_presence + (1-presence_weight) * acc_salience
    Official uses presence_weight=0.5 → equivalent to the mean.

    Args:
        avg_probs:       (N, C) averaged probability array
        filenames:       list of N filenames matching rows of avg_probs
        labels_dict:     {filename -> blemore_label list}
        presence_weight: weight for presence in combined score (official: 0.5)

    Returns:
        dict with keys:
            alpha, beta,
            acc_presence, acc_salience,
            presence_only, salience_only,
            val_score  (= 0.5*presence + 0.5*salience)
    """
    # Apply top-2 mask once before the grid sweep
    masked = get_top_2_predictions(avg_probs)

    alpha_grid = np.linspace(0.05, 0.95, 20)
    beta_grid  = np.linspace(0.05, 0.95, 20)

    grid = []  # (alpha, beta, acc_presence, acc_salience)

    for a in alpha_grid:
        for b in beta_grid:
            preds = probs2dict(masked, filenames,
                               presence_threshold=float(a),
                               salience_threshold=float(b))
            metrics = compute_blemore_metrics(labels_dict, preds)
            grid.append((float(a), float(b),
                         metrics['acc_presence'],
                         metrics['acc_salience']))

    # Best possible for each metric independently
    presence_only = max(g[2] for g in grid)
    salience_only = max(g[3] for g in grid)

    # Best combined (official: 0.5*presence + 0.5*salience)
    scored = sorted(
        grid,
        key=lambda x: presence_weight * x[2] + (1 - presence_weight) * x[3],
        reverse=True,
    )
    best_alpha, best_beta, best_presence, best_salience = scored[0]

    val_score = 0.5 * best_presence + 0.5 * best_salience

    return {
        "alpha":          best_alpha,
        "beta":           best_beta,
        "acc_presence":   best_presence,
        "acc_salience":   best_salience,
        "presence_only":  presence_only,
        "salience_only":  salience_only,
        "val_score":      val_score,         # THIS is what official uses for model selection
    }


# ── Convenience: apply fixed thresholds to produce final predictions ──────────

def apply_thresholds(
    avg_probs: np.ndarray,
    filenames: List[str],
    alpha:     float,
    beta:      float,
) -> Dict[str, List[Dict]]:
    """
    Apply fixed alpha/beta (e.g. from best validation epoch) to produce
    final predictions.  Used for test-set inference.

    Args:
        avg_probs: (N, C) probability array (raw softmax outputs)
        filenames: list of N filename stems
        alpha:     presence threshold from best validation epoch
        beta:      salience threshold from best validation epoch

    Returns:
        {filename: [{'emotion': str, 'salience': float}, ...]}
    """
    masked = get_top_2_predictions(avg_probs)
    return probs2dict(masked, filenames,
                      presence_threshold=alpha,
                      salience_threshold=beta)