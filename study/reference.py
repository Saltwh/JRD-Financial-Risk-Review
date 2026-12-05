"""Rebuilt pure-rule RuleFit reference using only the current scope OOF."""
from pathlib import Path
import hashlib
import warnings
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.exceptions import ConvergenceWarning
from route.common import read, write, check, completed, finish, log
from route.rules import matches, readable, boundaries, length, key
from route.models import logit, threshold, complexity
from route.metrics import fidelity
from .bootstrap_imports import bootstrap_vendor
from .sources import frame_identity, payload_hash


def rulefit_candidates(cfg):
    bootstrap_vendor()
    from ers.models import candidate_configs
    return candidate_configs({"rulefit": cfg["rulefit"]}, "RULEFIT_RULES")


def _interval_rule(terms, features):
    names = {f: i for i, f in enumerate(features)}
    values = {}
    for term in terms:
        f = names[term["feature"]]
        lo, hi = values.get(f, (None, None))
        if term["op"] == ">":
            lo = float(term["value"]) if lo is None else max(lo, float(term["value"]))
        elif term["op"] == "<=":
            hi = float(term["value"]) if hi is None else min(hi, float(term["value"]))
        else:
            raise ValueError("Unsupported RuleFit native operator")
        check(lo is None or hi is None or lo < hi, "Contradictory native RuleFit interval")
        values[f] = (lo, hi)
    return {"input_dtype": "float64",
            "conditions": [[f, lo, hi, "right"] for f, (lo, hi) in sorted(values.items())]}


def predict_reference(model, x):
    matrix = matches(np.asarray(x), model["rules"])
    # Native RuleSet starts at zero, accumulates in rule order, then adds intercept.
    raw = np.zeros(len(matrix), dtype=float)
    for j, coefficient in enumerate(model["coefficients"]):
        raw[matrix[:, j].astype(bool)] += coefficient
    raw += model["intercept"]
    score = (raw-model["center"])/model["scale"]
    return {"raw_score": raw, "score": score,
            "pred": (score >= model["threshold"]).astype(np.uint8),
            "covered": matrix.any(1).astype(np.uint8), "active_count": matrix.sum(1)}, matrix


def _fit_member(x, p, y, features, params, seed, cid, xcheck=None):
    bootstrap_vendor()
    from ers.models import fit_native, from_native, native_score
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always")
        warnings.filterwarnings("error", category=ConvergenceWarning)
        estimator = fit_native("RULEFIT_RULES", params, np.asarray(x, dtype=float),
                               logit(p), int(seed), features)
        exported = from_native(estimator, "RULEFIT_RULES", features)
        model = {"rules": [_interval_rule(r["conditions"], features) for r in exported.rules],
                 "coefficients": [float(r["coefficient"]) for r in exported.rules],
                 "intercept": float(exported.meta["intercept"]), "center": 0., "scale": 1.,
                 "threshold": 0., "candidate": {"id": cid, "method": "RULEFIT_RULES", "params": params},
                 "accumulation": "rulefit_native", "score_is_probability": False,
                 "target": "teacher clipped probability logit",
                 "unconditional_terms": exported.meta["unconditional_terms"],
                 "fit_metadata": {"native_library": "bundled imodels 3.0.1 unchanged",
                                  "seed": int(seed), "include_linear": False,
                                  "native_zero_threshold_preserved": True,
                                  "native_zero_threshold": float(1e-6 / np.mean(abs(logit(p))))}}
        expected = np.asarray(native_score(estimator, "RULEFIT_RULES", np.asarray(x, dtype=float)), float)
        actual = predict_reference(model, x)[0]["raw_score"]
        check(np.allclose(expected, actual, atol=1e-8, rtol=1e-10),
              "Native RuleFit export mismatch on current-training rows")
        validation_error = 0.
        if xcheck is not None:
            native_check = np.asarray(native_score(estimator, "RULEFIT_RULES", np.asarray(xcheck, dtype=float)), float)
            exported_check = predict_reference(model, xcheck)[0]["raw_score"]
            check(np.allclose(native_check, exported_check, atol=1e-8, rtol=1e-10),
                  "Native RuleFit export mismatch on current-scope Validation")
            validation_error = float(np.max(abs(native_check-exported_check)))
    model["center"] = float(actual.mean())
    scale = float(actual.std())
    model["scale"] = scale if scale >= 1e-12 else 1.
    model["threshold"] = threshold(y, (actual-model["center"])/model["scale"])
    return model, {"max_native_export_error": float(np.max(abs(expected-actual))),
                   "max_native_validation_export_error": validation_error,
                   "atol": 1e-8, "rtol": 1e-10,
                   "warnings": [str(item.message) for item in notes],
                   "threshold_data": "member Discovery only"}


def _save_model(model, folder, features, xcheck):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write(folder / "model.json", model)
    reloaded = read(folder / "model.json")
    before, _ = predict_reference(model, xcheck)
    after, _ = predict_reference(reloaded, xcheck)
    check(np.allclose(before["raw_score"], after["raw_score"], atol=1e-8, rtol=1e-10),
          "Reloaded RuleFit scores changed")
    check(np.array_equal(before["pred"], after["pred"]), "Reloaded RuleFit classes changed")
    write(folder / "EXPORT_CHECK.json",
          {"max_raw_difference": float(np.max(abs(before["raw_score"]-after["raw_score"]))),
           "class_equal": True, "accumulation": "rulefit_native"})
    rows = [{"signature": key(r), "readable_rule": readable(r, features),
             "input_dtype": r["input_dtype"], "coefficient": c,
             "standardized_coefficient": c/model["scale"], "variables": length(r),
             "finite_boundaries": boundaries(r), "unit": "frozen input scale; units unverified"}
            for r, c in zip(model["rules"], model["coefficients"])]
    pd.DataFrame(rows, columns=["signature", "readable_rule", "input_dtype", "coefficient",
                               "standardized_coefficient", "variables", "finite_boundaries",
                               "unit"]).to_csv(folder / "rules.csv", index=False)


def _metrics(y, a, p):
    result = fidelity(y, a, p, logit(p))
    result["probability_rmse"] = float(np.sqrt(np.mean((expit(a["raw_score"])-p)**2)))
    result["probability_mae"] = float(np.mean(abs(expit(a["raw_score"])-p)))
    result["teacher_probability_rmse"] = result["probability_rmse"]
    result["teacher_probability_mae"] = result["probability_mae"]
    return result


def _audit_plans(plans, y, seeds, folds):
    check(plans, "RuleFit requires current-scope inner plans")
    expected = set(seeds)
    check(set(int(p["seed"]) for p in plans) == expected, "RuleFit plan Seeds changed")
    for seed in seeds:
        visits = np.zeros(len(y), dtype=int)
        labels = set()
        for plan in plans:
            if int(plan["seed"]) != seed:
                continue
            label = int(plan["split"])
            check(label not in labels, "Duplicate RuleFit split label")
            labels.add(label)
            tr = np.asarray(plan["train_indices"], dtype=int)
            va = np.asarray(plan["validation_indices"], dtype=int)
            check(len(tr) and len(va) and len(set(tr)) == len(tr) and len(set(va)) == len(va),
                  "Empty or duplicate RuleFit scope rows")
            check(np.all((tr >= 0) & (tr < len(y))) and np.all((va >= 0) & (va < len(y))),
                  "RuleFit plan index outside current scope")
            check(not set(tr) & set(va) and len(tr)+len(va) == len(y),
                  "RuleFit Discovery/Validation plan is not a current-scope partition")
            check(set(y[tr]) == {0, 1} and set(y[va]) == {0, 1}, "Teacher class absent in RuleFit split")
            visits[va] += 1
        check(len(labels) == folds, "RuleFit current-scope fold count changed")
        check(np.all(visits == 1), "RuleFit current-scope OOF coverage incomplete")


def _result_from_cache(out, selection):
    cid = selection["selected_candidate"]
    with np.load(out / "grid" / cid / "oof.npz", allow_pickle=False) as data:
        oof = {k: data[k].copy() for k in ["raw_score", "score", "pred", "covered", "active_count"]}
    members = {label: read(out / "grid" / cid / "members" / label / "model" / "model.json")
               for label in selection["member_labels"]}
    return {"model": read(out / "frozen" / "model.json"), "selected_candidate": cid,
            "seed_metrics": pd.read_csv(out / "selected_seed_metrics.csv"),
            "oof": oof, "member_models": members, "selection": selection}


def fit_reference(x, p, y, plans, features, cfg, out, run=None):
    """Rebuild all current-scope grid OOF and freeze the chosen pure-rule model."""
    out = Path(out)
    identity = frame_identity(x, features)
    p = np.asarray(p, float)
    y = np.asarray(y)
    check(p.shape == (len(x),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
          "RuleFit teacher probability alignment failed")
    check(y.shape == (len(x),) and np.isin(y, [0, 1]).all(), "RuleFit teacher hard alignment failed")
    y = y.astype(int)
    seeds = [int(v) for v in cfg["seeds"]]
    _audit_plans(plans, y, seeds, int(cfg["group_folds"]))
    candidates = rulefit_candidates(cfg)
    identity.update(teacher_probability_hash=hashlib.sha256(p.tobytes()).hexdigest(),
                    teacher_hard_hash=hashlib.sha256(y.tobytes()).hexdigest(),
                    plans=plans, rulefit_candidates=candidates, seeds=seeds,
                    full_fit_seed=int(cfg["full_fit_seed"]), tie_tolerance=cfg["tie_tolerance"],
                    smoke=cfg.get("mode") == "smoke")
    fingerprint = payload_hash(identity)
    if completed(out):
        selection = read(out / "SELECTION.json")
        check(selection["fingerprint"] == fingerprint, "RuleFit cache current-training identity changed")
        return _result_from_cache(out, selection)
    out.mkdir(parents=True, exist_ok=True)
    guard = out / "IDENTITY.json"
    if guard.exists():
        check(read(guard)["fingerprint"] == fingerprint, "Partial RuleFit cache identity changed")
    else:
        write(guard, {"fingerprint": fingerprint, "identity": identity})
    search, all_seed_rows, member_labels = [], [], []
    for cid, params in candidates.items():
        root = out / "grid" / cid
        root.mkdir(parents=True, exist_ok=True)
        arrays = {k: np.full((len(seeds), len(x)), np.nan) for k in
                  ["raw_score", "score", "pred", "covered", "active_count"]}
        member_rows = []
        for plan in plans:
            seed = int(plan["seed"])
            tr, va = np.asarray(plan["train_indices"]), np.asarray(plan["validation_indices"])
            label = "seed%d_split%d" % (seed, int(plan["split"]))
            if label not in member_labels:
                member_labels.append(label)
            dest = root / "members" / label
            if not completed(dest):
                if run is not None:
                    log(Path(run), "Rebuilt RuleFit %s %s" % (cid, label))
                model, audit = _fit_member(x.iloc[tr].to_numpy(), p[tr], y[tr], features, params, seed, cid,
                                          xcheck=x.iloc[va].to_numpy())
                _save_model(model, dest / "model", features, x.iloc[va].to_numpy())
                a, _ = predict_reference(model, x.iloc[va].to_numpy())
                np.savez_compressed(dest / "predictions.npz", row_index=va, **a)
                row = {"candidate": cid, "seed": seed, "split": int(plan["split"]),
                       **_metrics(y[va], a, p[va]), **complexity(model)}
                write(dest / "metrics.json", row)
                write(dest / "NATIVE_EXPORT_CHECK.json", audit)
                finish(dest, current_scope_only=True)
            member_rows.append(read(dest / "metrics.json"))
            with np.load(dest / "predictions.npz", allow_pickle=False) as data:
                check(np.array_equal(data["row_index"], va), "Rebuilt RuleFit cached OOF row order changed")
                for k in arrays:
                    arrays[k][seeds.index(seed), va] = data[k]
        check(all(np.isfinite(a).all() for a in arrays.values()), "Rebuilt RuleFit OOF incomplete")
        np.savez_compressed(root / "oof.npz", **arrays)
        for i, seed in enumerate(seeds):
            block = [r for r in member_rows if r["seed"] == seed]
            a = {k: v[i] for k, v in arrays.items()}
            all_seed_rows.append({"candidate": cid, "seed": seed, **_metrics(y, a, p),
                                  "maximum_member_rules": max(r["rule_count"] for r in block),
                                  "model_rule_count": float(np.mean([r["rule_count"] for r in block]))})
        block = [r for r in all_seed_rows if r["candidate"] == cid]
        search.append({"candidate": cid, "fidelity_auc": float(np.mean([r["fidelity_auc"] for r in block])),
                       "total_conditions": float(np.mean([r["total_conditions"] for r in member_rows])),
                       "nonzero_linear_terms": 0,
                       "rule_count": float(np.mean([r["rule_count"] for r in member_rows]))})
        pd.DataFrame(member_rows).to_csv(root / "member_metrics.csv", index=False)
    best = max(row["fidelity_auc"] for row in search)
    eligible = [r for r in search if best-r["fidelity_auc"] <= cfg["tie_tolerance"]]
    chosen = min(eligible, key=lambda r: (r["total_conditions"], r["nonzero_linear_terms"],
                                         r["rule_count"], r["candidate"]))
    cid = chosen["candidate"]
    with np.load(out / "grid" / cid / "oof.npz", allow_pickle=False) as data:
        final_threshold = threshold(y, data["score"].mean(0))
    model, audit = _fit_member(x.to_numpy(), p, y, features, candidates[cid],
                               cfg["full_fit_seed"], cid)
    model["threshold"] = float(final_threshold)
    audit["threshold_data"] = "selected current-scope mean standardized OOF; full-training threshold discarded"
    _save_model(model, out / "frozen", features, x.to_numpy())
    write(out / "frozen" / "NATIVE_EXPORT_CHECK.json", audit)
    selected_rows = pd.DataFrame([r for r in all_seed_rows if r["candidate"] == cid])
    selected_rows.to_csv(out / "selected_seed_metrics.csv", index=False)
    pd.DataFrame(all_seed_rows).to_csv(out / "all_seed_metrics.csv", index=False)
    pd.DataFrame(search).to_csv(out / "development_search.csv", index=False)
    selection = {"fingerprint": fingerprint, "identity": identity, "selected_candidate": cid,
                 "chosen": chosen, "params": candidates[cid], "threshold": float(final_threshold),
                 "threshold_data": "selected current-scope three-Seed mean standardized OOF",
                 "full_fit_seed": int(cfg["full_fit_seed"]), "member_labels": member_labels,
                 "historical_oof_used": False, "outcomes_read": False, "evaluation_used": False,
                 "smoke": cfg.get("mode") == "smoke"}
    write(out / "SELECTION.json", selection)
    finish(out, current_scope_only=True, historical_oof_used=False, smoke=cfg.get("mode") == "smoke")
    return _result_from_cache(out, selection)
