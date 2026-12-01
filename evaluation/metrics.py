import numpy as np
from scipy.stats import pearsonr


def _check(truth, predicted):
    truth = np.asarray(truth, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if truth.shape != predicted.shape or truth.ndim != 3:
        raise ValueError("Both arrays must be aligned (targets, conditions, genes) tensors")
    if not np.isfinite(truth).all() or not np.isfinite(predicted).all():
        raise ValueError("Nonfinite observed/predicted LFC")
    return truth, predicted


def _pearson(x, y):
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")  # Undefined for constant vectors, not zero.
    return float(pearsonr(x, y).statistic)


def _rmse(y, yh):
    return float(np.sqrt(np.mean(np.square(y - yh))))


def evaluate_lfc(y_true, y_pred, *, se=None):
    """Macro-average target errors; report pooled gene-level correlation separately.

    Weighted RMSE uses normalized inverse-variance weights, clipped only if
    max_weight is explicitly specified in a future protocol. No implicit clipping.
    """
    y, yh = _check(y_true, y_pred)
    target_rmse = np.sqrt(np.mean((y - yh) ** 2, axis=(1, 2)))
    result = {"rmse": _rmse(y, yh),
              "target_rmse_mean": float(np.mean(target_rmse)),
              "target_rmse_sd": float(np.std(target_rmse, ddof=1)) if len(target_rmse)>1 else float('nan'),
              "pearson_pooled": _pearson(y, yh),
              "n_targets": len(y)}
    if se is not None:
        se = np.asarray(se, dtype=float)
        if se.shape != y.shape or not np.isfinite(se).all() or (se <= 0).any():
            raise ValueError("SE must have identical shape and be finite, positive")
        weights = 1 / np.square(se)
        result["weighted_rmse"] = float(np.sqrt(np.sum(weights * (y - yh)**2) / np.sum(weights)))
    return result


def evaluate_context_effects(y_true, y_pred, *, conditions=("Rest", "Stim8hr", "Stim48hr"), reference="Rest"):
    """Evaluate within-target condition contrasts versus reference.

    A model outputting the same prediction in all conditions predicts delta=0;
    Pearson is then NaN (undefined), while delta RMSE remains meaningful.
    """
    y, yh = _check(y_true, y_pred)
    if len(conditions) != y.shape[1] or len(set(conditions)) != len(conditions):
        raise ValueError("Condition IDs must uniquely match tensor's condition dimension")
    if reference not in conditions:
        raise ValueError("Reference condition is absent")
    ref = conditions.index(reference)
    output = {}
    for c, name in enumerate(conditions):
        if c == ref:
            continue
        d = y[:, c, :] - y[:, ref, :]
        dh = yh[:, c, :] - yh[:, ref, :]
        per_target = np.sqrt(np.mean((d-dh)**2,axis=1))
        output[name] = {
            "delta_rmse": _rmse(d, dh),
            "delta_target_rmse_mean": float(np.mean(per_target)),
            "delta_pearson_pooled": _pearson(d, dh),
            "delta_direction_accuracy_nonzero": float(np.mean(np.sign(dh[d!=0])==np.sign(d[d!=0]))) if np.any(d!=0) else float('nan'),
            "n_targets": len(y),
        }
    return output


def validate_prediction_ids(target_ids, conditions, gene_ids, benchmark):
    """Fail closed if arrays are not in the exact benchmark ID order."""
    if tuple(target_ids) != benchmark.target_ids or tuple(conditions) != benchmark.conditions or tuple(gene_ids) != benchmark.gene_ids:
        raise ValueError("Prediction IDs/order disagree with benchmark. Reindex by IDs before evaluating.")
