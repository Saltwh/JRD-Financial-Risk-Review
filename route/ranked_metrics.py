"""Rank metrics with explicit, label-independent expected allocation of boundary ties."""
from __future__ import annotations
import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


class RankedMetricCache:
    def __init__(self, score, y_true, y_blackbox, pred=None, covered=None):
        self.y = np.asarray(y_true, dtype=float)
        self.bb = np.asarray(y_blackbox, dtype=float)
        self.score = np.asarray(score, dtype=float)
        if not np.isfinite(self.score).all():
            raise ValueError('Scores must be finite')
        self.order = np.argsort(-self.score, kind='stable')
        self.starts = np.r_[0, np.flatnonzero(np.diff(self.score[self.order]) != 0) + 1]
        self.pred = np.zeros(len(self.y)) if pred is None else np.asarray(pred, dtype=float)
        self.covered = np.ones(len(self.y)) if covered is None else np.asarray(covered, dtype=float)

    def compute(self, weights=None):
        w = np.ones(len(self.y)) if weights is None else np.asarray(weights, dtype=float)
        count = np.add.reduceat(w[self.order], self.starts)
        pos = np.add.reduceat((w * self.y)[self.order], self.starts)
        bbpos = np.add.reduceat((w * self.bb)[self.order], self.starts)
        valid = count > 0
        count, pos, bbpos = count[valid], pos[valid], bbpos[valid]
        if len(count) == 0:
            return None
        cum = np.cumsum(count)
        n = float(cum[-1])

        def auc_ap(positive):
            p = float(positive.sum()); neg = n - p
            if p <= 0 or neg <= 0:
                return float('nan'), float('nan')
            tp = np.cumsum(positive)
            fp = cum - tp
            # Each tied score group receives half of its within-group pairs.
            auc = np.sum((tp + np.r_[0., tp[:-1]]) * np.diff(np.r_[0., fp])) / (2 * p * neg)
            ap = float(np.sum(positive * tp / cum) / p)
            return float(auc), ap

        auc, ap = auc_ap(pos)
        fidelity, _ = auc_ap(bbpos)
        tp = float(np.sum(w * self.pred * self.bb))
        fp = float(np.sum(w * self.pred * (1 - self.bb)))
        fn = float(np.sum(w * (1 - self.pred) * self.bb))
        tn = n - tp - fp - fn
        f1 = 2 * tp / max(2 * tp + fp + fn, 1e-15)
        nf1 = 2 * tn / max(2 * tn + fp + fn, 1e-15)
        out = {'fidelity_auc': fidelity, 'true_fraud_auc': auc, 'true_fraud_ap': ap,
               'fraud_fidelity_f1': f1, 'macro_f1': (f1 + nf1) / 2,
               'coverage': float(np.sum(w * self.covered) / n),
               'prevalence': float(pos.sum() / n), 'n': n, 'fraud_count': float(pos.sum())}
        for label, budget in [('top50', 50), ('top100', 100), ('top200', 200),
                              ('top1pct', max(1, int(np.ceil(n * .01))))]:
            k = min(float(budget), n)
            taken = np.minimum(count, np.maximum(0, k - np.r_[0., cum[:-1]]))
            hits = float(np.sum(taken * pos / count))
            out[label + '_expected_hits'] = hits
            out[label + '_precision'] = hits / k
            out[label + '_recall'] = hits / pos.sum() if pos.sum() else float('nan')
            out[label + '_lift'] = hits / k / out['prevalence'] if pos.sum() else float('nan')
        return out


def evaluate(y_true, y_blackbox, score, pred, covered):
    return RankedMetricCache(score, y_true, y_blackbox, pred, covered).compute()
