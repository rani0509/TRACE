"""Evaluation metrics.

The decision threshold is the one that maximises F1 on the validation split.
Test metrics are computed on a class-balanced test set (equal numbers of attack
and benign windows). TPR@x% FPR uses the threshold at the (1-x) quantile of the
benign validation scores.
"""
import numpy as np
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

METRICS = ["f1", "prec", "rec", "auroc", "fpr", "fnr", "tpr0.001", "tpr0.01"]


def best_threshold(y, s):
    s = np.nan_to_num(s)
    best_t, best_f = None, -1
    for t in np.quantile(s, np.linspace(.05, .95, 40)):
        f = f1_score(y, (s >= t).astype(int), zero_division=0)
        if f > best_f:
            best_f, best_t = f, t
    return best_t


def auroc(y, s):
    try:
        return roc_auc_score(y, np.nan_to_num(s))
    except ValueError:
        return 0.5


def all_metrics(s_val, y_val, s_att, s_nrm, fprs=(0.001, 0.01)):
    """s_val/y_val: validation scores and labels; s_att/s_nrm: test attack / benign scores."""
    s_val, s_att, s_nrm = np.nan_to_num(s_val), np.nan_to_num(s_att), np.nan_to_num(s_nrm)
    th = best_threshold(y_val, s_val)
    n = min(len(s_att), len(s_nrm))
    y = np.r_[np.ones(n), np.zeros(n)]
    s = np.r_[s_att[:n], s_nrm[:n]]
    pred = (s >= th).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out = {"f1": f1_score(y, pred, zero_division=0),
           "prec": precision_score(y, pred, zero_division=0),
           "rec": recall_score(y, pred, zero_division=0),
           "auroc": auroc(y, s),
           "fpr": fp / (fp + tn + 1e-9), "fnr": fn / (fn + tp + 1e-9)}
    val_nrm = s_val[np.asarray(y_val) == 0]
    for q in fprs:
        out[f"tpr{q}"] = float(np.mean(s_att >= np.quantile(val_nrm, 1 - q)))
    return out
