"""Metrics with bootstrap confidence intervals."""
import numpy as np
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score


def macro_f1(y, p, labels):
    return f1_score(y, p, labels=labels, average="macro", zero_division=0)


def boot_ci(y, p, fn, n=1000, seed=0):
    y, p = np.asarray(y), np.asarray(p)
    rng = np.random.default_rng(seed)
    vals = [fn(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def summary(y, p, labels, ci=True):
    out = dict(n=int(len(y)), accuracy=round(accuracy_score(y, p), 3),
               macro_f1=round(macro_f1(y, p, labels), 3),
               per_class_f1={l: round(v, 3) for l, v in zip(labels, f1_score(
                   y, p, labels=labels, average=None, zero_division=0))})
    if ci:
        lo, hi = boot_ci(y, p, lambda a, b: macro_f1(a, b, labels))
        out["macro_f1_95ci"] = [round(lo, 3), round(hi, 3)]
    return out


def kappa(a, b):
    return round(float(cohen_kappa_score(a, b)), 3)
