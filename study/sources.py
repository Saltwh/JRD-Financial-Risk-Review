"""Current-training-scope sources; no historical candidate caches."""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from route.common import read, write, check, completed, finish
from route.rules import tree_pool, screen, matches, key
from route.models import logit
from route.budget_algorithms import deduplicate
from .bootstrap_imports import cega_config


def payload_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def frame_identity(x, features):
    check(isinstance(x, pd.DataFrame), "Training features must be a DataFrame")
    check(list(x.columns) == list(features), "Training feature order changed")
    check(len(x) > 0 and x.index.is_unique, "Training row index must be nonempty and unique")
    check(np.isfinite(x.to_numpy(dtype=float)).all(), "Training features must be finite")
    row_ids = x.attrs.get("row_ids")
    if row_ids is not None:
        check(len(row_ids) == len(x), "Explicit training row IDs must match current scope")
        check(len(set(map(str, row_ids))) == len(x), "Explicit training row IDs must be unique")
        identity_source = "DataFrame.attrs.row_ids"
    else:
        row_ids = x.index.tolist()
        identity_source = "DataFrame.index"
    values = pd.util.hash_pandas_object(x, index=True).to_numpy().tobytes()
    return {"rows": len(x), "features": list(features),
            "train_row_id_hash": payload_hash(list(map(str, row_ids))),
            "row_identity_source": identity_source,
            "training_x_hash": hashlib.sha256(values).hexdigest()}


def teacher_hash(teacher):
    return hashlib.sha256(bytes(teacher.get_booster().save_raw())).hexdigest()


def _cega_rules(pool, intervals, features):
    names = {f: i for i, f in enumerate(features)}
    unique, source_rows = {}, []
    for row in pool.itertuples():
        terms = []
        for item in json.loads(row.conditions_json):
            name, bin_id = item.split("::bin=")
            interval = intervals[name][int(bin_id)]
            terms.append([names[name], interval["left"], interval["right"], "right"])
        rule = {"input_dtype": "float64", "conditions": sorted(terms)}
        signature = key(rule)
        unique.setdefault(signature, rule)
        source_rows.append({"signature": signature, "direction": row.class_label,
                            "candidate_idx": int(row.candidate_idx),
                            "conditions_json": row.conditions_json,
                            "direction_transaction_count": int(row.support_count),
                            "direction_transaction_frequency": float(row.support),
                            "shap_utility": float(row.weighted_support_own)})
    return list(unique.values()), source_rows


def prepare_source(teacher, x, p, cut, features, source, cfg, seed=17, out=None):
    """Return rules, float64 train matches, and current-scope audit metadata."""
    check(source in ("TREE_L2", "TREE_L3", "CEGA_L2"), "Unknown source " + source)
    identity = frame_identity(x, features)
    p = np.asarray(p, dtype=float)
    check(p.shape == (len(x),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all(),
          "Training teacher probabilities are invalid or misaligned")
    check(np.isfinite(cut) and 0 <= cut <= 1, "Invalid frozen teacher threshold")
    smoke = cfg.get("mode") == "smoke"
    identity.update(source=source, seed=int(seed), teacher_sha256=teacher_hash(teacher),
                    teacher_probability_hash=hashlib.sha256(p.tobytes()).hexdigest(),
                    teacher_cut=float(cut), candidate_screen=cfg["candidate_screen"],
                    cega=cfg["cega"] if source == "CEGA_L2" else None,
                    smoke=smoke, smoke_tree_raw_cap=cfg.get("smoke", {}).get("tree_raw_cap") if smoke else None)
    fingerprint = payload_hash(identity)
    out = Path(out) if out is not None else None
    if out is not None and completed(out):
        metadata = read(out / "metadata.json")
        check(metadata["fingerprint"] == fingerprint, "Source cache current-training identity changed")
        rules = read(out / "pool.json")
        return rules, matches(x.to_numpy(), rules).astype(np.float64), metadata
    source_rows, intervals, shap_audit = [], None, None
    if source.startswith("TREE_"):
        raw, generation = tree_pool(teacher.get_booster(), features, int(source[-1]))
        before = len(raw)
        if smoke:
            raw = raw[:int(cfg["smoke"]["tree_raw_cap"])]
        generation.update(raw_candidates_before_smoke_cap=before,
                          smoke_raw_cap_discarded=before-len(raw),
                          source_definition="frozen teacher raw path prefixes; current scope screening")
    else:
        import shap
        with cega_config(features, cfg["cega"]["shap_threshold"]):
            from core.weighting import prepare
            explainer = shap.TreeExplainer(teacher, feature_perturbation="tree_path_dependent", model_output="raw")
            values = explainer.shap_values(x, check_additivity=True)
            if isinstance(values, list):
                values = values[-1]
            values = np.asarray(values, dtype=float)
            check(values.shape == x.shape and np.isfinite(values).all(), "TreeSHAP shape or finiteness failed")
            base = float(np.asarray(explainer.expected_value).reshape(-1)[0])
            margin = np.asarray(teacher.predict(x, output_margin=True), dtype=float)
            error = values.sum(1) + base - margin
            check(np.allclose(values.sum(1) + base, margin, atol=1e-4, rtol=1e-5),
                  "Current-training TreeSHAP raw-margin addition mismatch")
            intervals, pool = prepare(x, p, values, cut, seed, cfg["cega"]["mining"])
        generated = len(pool)
        pool = pool.loc[pool.condition_count <= cfg["cega"]["max_variables"]].copy()
        raw, source_rows = _cega_rules(pool, intervals, features)
        generation = {"mined_source_rules_all_lengths": generated, "source_rules_length_eligible": len(pool),
                      "unique_logical_candidates": len(raw), "original_B25_pool_reproduced": False,
                      "source_definition": "all rebuilt current-train SHAP-CEGA L2 before common screen"}
        shap_audit = {"output": "raw margin", "feature_perturbation": explainer.feature_perturbation,
                      "background": "frozen tree training path counts; no data background fitted",
                      "expected_value": base, "max_abs_error": float(np.max(abs(error))),
                      "atol": 1e-4, "rtol": 1e-5, "shap_version": shap.__version__,
                      "train_row_id_hash": identity["train_row_id_hash"]}
        if out is not None:
            out.mkdir(parents=True, exist_ok=True)
            write(out / "intervals.json", intervals)
            write(out / "SHAP_AUDIT.json", shap_audit)
            np.savez_compressed(out / "shap_values.npz", shap_values=values)
            pool.to_csv(out / "mined_source_rules.csv", index=False)
    screened, screening, records = screen(x.to_numpy(), logit(p), raw, cfg["candidate_screen"], source)
    matrix = matches(x.to_numpy(), screened).astype(np.float64)
    keep, mapping = deduplicate(matrix, screened)
    check(len(keep) > 0, "No nonconstant current-training source representatives")
    rules, matrix = [screened[i] for i in keep], matrix[:, keep]
    metadata = {"fingerprint": fingerprint, "identity": identity, "source": source, "seed": int(seed),
                "generation": generation, "screening": screening,
                "empirical_representatives": len(rules), "empirical_removed": len(screened)-len(rules),
                "empirical_equivalence_is_not_logical_equivalence": True,
                "training_only": True, "outcomes_read": False, "evaluation_read": False, "smoke": smoke}
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        write(out / "pool.json", rules)
        write(out / "metadata.json", metadata)
        write(out / "empirical_redundancy_mapping.json", mapping)
        pd.DataFrame(records).to_csv(out / "screening.csv", index=False)
        pd.DataFrame(source_rows, columns=["signature", "direction", "candidate_idx", "conditions_json",
                                         "direction_transaction_count", "direction_transaction_frequency",
                                         "shap_utility"]).to_csv(out / "source_metadata.csv", index=False)
        finish(out, current_training_scope_only=True, smoke=smoke)
    return rules, matrix, metadata
