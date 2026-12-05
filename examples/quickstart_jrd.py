"""Minimal end-to-end demonstration of Budget-Constrained Joint Rule Distillation (JRD).

Trains a frozen depth-3 XGBoost teacher on synthetic financial-style tabular data,
extracts canonical interval rules, selects a rule library under triple hard budgets
(K, B, M) via cached Schur-complement updates, refits joint ridge weights, and verifies
exact linear audit rule card recomputation.
"""
import sys
from pathlib import Path

import numpy as np
import xgboost as xgb
from sklearn.datasets import make_classification
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from route.budget_algorithms import budget_greedy, deduplicate, prepare_stats
from route.models import logit, ridge_coef
from route.rules import boundaries, matches, readable, tree_pool


def main():
    # 1. Synthetic imbalanced tabular dataset (mimicking financial risk screening)
    X, y = make_classification(
        n_samples=2000,
        n_features=12,
        n_informative=6,
        n_redundant=3,
        weights=[0.92, 0.08],
        random_state=42,
    )
    features = [f"ratio_{i + 1}" for i in range(X.shape[1])]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.30, stratify=y, random_state=42)

    # 2. Fit and freeze a depth-3 XGBoost teacher
    teacher = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="logloss",
        random_state=42,
    )
    teacher.fit(X_tr, y_tr)
    p_tr = teacher.predict_proba(X_tr)[:, 1]
    p_te = teacher.predict_proba(X_te)[:, 1]
    t_tr = logit(p_tr)
    y_teacher_tr = (p_tr >= np.quantile(p_tr, 0.90)).astype(int)
    y_teacher_te = (p_te >= np.quantile(p_tr, 0.90)).astype(int)

    # 3. Extract canonical tree-path prefixes & leaves (depth <= 2) and deduplicate
    raw_rules, pool_meta = tree_pool(teacher.get_booster(), features, limit=2)
    Z_raw = matches(X_tr, raw_rules)
    support = Z_raw.mean(axis=0)
    keep_support = (Z_raw.sum(axis=0) >= 10) & (support >= 0.01)
    cand_rules = [r for r, ok in zip(raw_rules, keep_support) if ok]
    Z_cand = Z_raw[:, keep_support]
    keep_idx, _ = deduplicate(Z_cand, cand_rules)
    rules = [cand_rules[j] for j in keep_idx]
    Z_tr = Z_cand[:, keep_idx].astype(float)
    Z_te = matches(X_te, rules).astype(float)

    # 4. Triple hard budgets (K=50, B=10, M=20) with cached O(p^2) Schur updates
    K, B, M, alpha = 50, 10.0, 20, 10.0
    stats = prepare_stats(Z_tr, t_tr, y_teacher_tr, balance="uniform")
    b_counts = np.array([boundaries(r) for r in rules], dtype=float)
    selected, _ = budget_greedy(
        stats, Z_tr, budget=B, max_rules=K, max_active=M, alpha=alpha,
        mode="cost", boundaries=b_counts, boundary_cost=0.02,
    )

    # 5. Joint weighted ridge refitting on selected support
    support_mask = np.zeros(len(rules), dtype=bool)
    support_mask[selected] = True
    theta = ridge_coef(stats["gram"], stats["xty"], alpha, support_mask)
    beta = theta / stats["sd"]
    beta0 = stats["target_mean"] - float(stats["mu"] @ beta)

    g_tr = Z_tr[:, selected] @ beta[selected] + beta0
    g_te = Z_te[:, selected] @ beta[selected] + beta0

    # 6. Verify hard budgets, fidelity, and exact rule-card recomputation
    tr_hits = Z_tr[:, selected].sum(axis=1)
    te_hits = Z_te[:, selected].sum(axis=1)
    fid_auc = roc_auc_score(y_teacher_te, g_te)

    print(f"Extracted raw rules: {len(raw_rules)} -> Deduplicated pool: {len(rules)}")
    print(f"Selected rules |S|={len(selected)} (cap K={K})")
    print(f"Dev hits:  mean={tr_hits.mean():.2f} (<= {B}), max={int(tr_hits.max())} (<= {M})")
    print(f"Eval hits: mean={te_hits.mean():.2f}, max={int(te_hits.max())}")
    print(f"Eval Teacher Fidelity AUC: {fid_auc:.4f}")

    # Exact audit rule card check on highest-scoring evaluation record
    idx = int(np.argmax(g_te))
    contribs = Z_te[idx, selected] * beta[selected]
    active_pos = [k for k in np.argsort(-np.abs(contribs)) if Z_te[idx, selected[k]] > 0]
    top3 = active_pos[:3]
    rest = active_pos[3:]
    recomputed = beta0 + contribs[top3].sum() + contribs[rest].sum()
    assert abs(recomputed - g_te[idx]) < 1e-12
    print(f"\nAudit Rule Card (Top-scoring eval record #{idx}, {len(active_pos)} active rules):")
    for k in top3:
        print(f"  {readable(rules[selected[k]], features):45s}  contrib = {contribs[k]:+.4f}")
    print(f"  Residual ({len(rest)} remaining active rules)            contrib = {contribs[rest].sum():+.4f}")
    print(f"  Intercept = {beta0:+.4f}  ->  Exact Sum = {recomputed:+.4f} (diff = {abs(recomputed - g_te[idx]):.2e})")


if __name__ == "__main__":
    main()
