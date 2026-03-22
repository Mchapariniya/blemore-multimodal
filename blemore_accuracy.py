"""
BlEmoRe accuracy metrics.

Exact implementation matching:
  - acc_presence_single: set equality of predicted vs ground-truth emotion sets
  - acc_salience_single: presence correct + correct dominant/equal salience ranking

Based on the competition spec and test cases in test_accuracy_measures.py.

Salience ranking rules (from test cases):
  - [50/50] vs [50/50]: salience correct (equal is equal)
  - [70/30] vs [30/70]: salience correct (ranking same: hap>ang in both even if labels
    say ang<hap) -- actually this checks rank order matches
  - [30/70] vs [30/70] swapped: INCORRECT (dominant emotion differs)
  - [30/70] vs [50/50]: INCORRECT (unequal vs equal)

Concrete rule: for each emotion present, rank by salience. The ranked order
(including ties) must match between prediction and ground truth.
"""

from typing import List, Dict


def acc_presence_single(
    label: List[Dict],
    pred: List[Dict],
) -> bool:
    """
    Check if predicted emotions match ground-truth emotions (ignoring salience).

    Args:
        label: list of {'emotion': str, 'salience': float}
        pred:  list of {'emotion': str, 'salience': float}

    Returns:
        True if the sets of predicted emotions exactly match ground truth.
    """
    label_emotions = {d['emotion'] for d in label}
    pred_emotions  = {d['emotion'] for d in pred}
    return label_emotions == pred_emotions


def acc_salience_single(
    label: List[Dict],
    pred: List[Dict],
) -> bool:
    """
    Check if predicted salience ranking matches ground truth.
    Only valid for blended (2-emotion) samples.

    Args:
        label: list of {'emotion': str, 'salience': float} (length 2)
        pred:  list of {'emotion': str, 'salience': float} (length 2)

    Returns:
        True if presence is correct AND salience ranking (dominant/equal) matches.

    Raises:
        ValueError: if either list has length != 2.
    """
    if len(label) != 2 or len(pred) != 2:
        raise ValueError(
            f"acc_salience_single requires exactly 2 emotions in both label and pred. "
            f"Got label={len(label)}, pred={len(pred)}."
        )

    # Presence must be correct first
    if not acc_presence_single(label, pred):
        return False

    # Build salience lookup per emotion
    label_sal = {d['emotion']: d['salience'] for d in label}
    pred_sal  = {d['emotion']: d['salience'] for d in pred}

    # Get the two emotions (same set guaranteed by presence check)
    emotions = list(label_sal.keys())
    e1, e2 = emotions[0], emotions[1]

    # Compare the relationship: dominant, equal, or reversed
    def relation(sal_a, sal_b):
        """Return 1 if a>b, 0 if equal, -1 if a<b."""
        if sal_a > sal_b:
            return 1
        elif sal_a == sal_b:
            return 0
        else:
            return -1

    label_rel = relation(label_sal[e1], label_sal[e2])
    pred_rel  = relation(pred_sal[e1],  pred_sal[e2])

    return label_rel == pred_rel


def compute_blemore_metrics(
    labels_dict: Dict[str, List[Dict]],
    preds_dict: Dict[str, List[Dict]],
) -> Dict:
    """
    Compute ACC_presence and ACC_salience over a dataset.

    Args:
        labels_dict: {filename -> blemore_label list}
        preds_dict:  {filename -> predicted label list}

    Returns:
        dict with:
            acc_presence: float
            acc_salience: float
            combined: float (sum)
            presence_correct: int
            presence_total: int
            salience_correct: int
            salience_total: int
    """
    presence_correct = 0
    presence_total = 0
    salience_correct = 0
    salience_total = 0

    for filename, label in labels_dict.items():
        if filename not in preds_dict:
            # Missing prediction counts as wrong
            presence_total += 1
            if len(label) == 2:
                salience_total += 1
            continue

        pred = preds_dict[filename]

        # Presence
        presence_total += 1
        p_correct = acc_presence_single(label, pred)
        if p_correct:
            presence_correct += 1

        # Salience (only for blended = 2 emotions in label)
        if len(label) == 2:
            salience_total += 1
            # Only count salience correct if presence is also correct and pred has 2
            if p_correct and len(pred) == 2:
                try:
                    s_correct = acc_salience_single(label, pred)
                    if s_correct:
                        salience_correct += 1
                except ValueError:
                    pass

    acc_presence = presence_correct / presence_total if presence_total > 0 else 0.0
    acc_salience = salience_correct / salience_total if salience_total > 0 else 0.0
    combined = acc_presence + acc_salience

    return {
        'acc_presence':     acc_presence,
        'acc_salience':     acc_salience,
        'combined':         combined,           # always present
        'presence_correct': presence_correct,
        'presence_total':   presence_total,
        'salience_correct': salience_correct,
        'salience_total':   salience_total,
    }