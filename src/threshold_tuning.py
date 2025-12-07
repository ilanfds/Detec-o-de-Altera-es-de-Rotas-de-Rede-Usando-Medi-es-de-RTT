"""Threshold tuning for imbalanced classification"""

import numpy as np
from sklearn.metrics import f1_score, precision_recall_curve


def find_optimal_threshold(y_true, y_pred_proba, metric='f1'):
    """
    Find optimal classification threshold for imbalanced data

    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities for positive class
        metric: Metric to optimize ('f1', 'recall', 'precision')

    Returns:
        Optimal threshold value
    """
    # Calculate precision-recall curve
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_proba)

    # Calculate F1 scores for each threshold
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)

    if metric == 'f1':
        # Find threshold that maximizes F1
        optimal_idx = np.argmax(f1_scores)
    elif metric == 'recall':
        # Find threshold that gives good recall (>0.8) with best precision
        recall_mask = recalls >= 0.8
        if recall_mask.any():
            masked_precisions = np.where(recall_mask, precisions, 0)
            optimal_idx = np.argmax(masked_precisions)
        else:
            optimal_idx = np.argmax(recalls)
    elif metric == 'precision':
        # Find threshold that gives good precision (>0.5) with best recall
        precision_mask = precisions >= 0.5
        if precision_mask.any():
            masked_recalls = np.where(precision_mask, recalls, 0)
            optimal_idx = np.argmax(masked_recalls)
        else:
            optimal_idx = np.argmax(precisions)
    else:
        optimal_idx = np.argmax(f1_scores)

    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else 0.5

    print(f"\nThreshold Tuning Results:")
    print(f"  Optimal threshold: {optimal_threshold:.3f}")
    print(f"  Expected Precision: {precisions[optimal_idx]:.3f}")
    print(f"  Expected Recall: {recalls[optimal_idx]:.3f}")
    print(f"  Expected F1: {f1_scores[optimal_idx]:.3f}")

    return optimal_threshold


def predict_with_threshold(model, X, threshold=0.5):
    """
    Predict using custom threshold

    Args:
        model: Trained model with predict_proba method
        X: Features
        threshold: Classification threshold

    Returns:
        Binary predictions
    """
    if hasattr(model, 'predict_proba'):
        y_pred_proba = model.predict_proba(X)[:, 1]
        return (y_pred_proba >= threshold).astype(int)
    else:
        # Fallback to regular predict
        return model.predict(X)
