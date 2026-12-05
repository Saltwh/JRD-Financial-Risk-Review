"""Small synthetic/unit checks; these are not formal experimental results."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy.special import expit
from study.bootstrap_imports import bootstrap_vendor, cega_config
from study.sources import frame_identity, prepare_source, _cega_rules
from study.reference import (fit_reference, predict_reference, _fit_member,
                             _save_model, _interval_rule)
from route.models import threshold
from route.common import read

ROOT = Path(__file__).resolve().parents[1]


def config():
    return json.loads((ROOT / "configs" / "experiment.json").read_text(encoding="utf-8-sig"))


class FakeBooster:
    def save_raw(self):
        return b"toy-frozen-teacher"

    def get_dump(self, dump_format="json"):
        return [json.dumps({"nodeid": 0, "split": "f0", "split_condition": 0.,
                            "yes": 1, "no": 2, "missing": 1,
                            "children": [{"nodeid": 1, "leaf": -1.},
                                         {"nodeid": 2, "leaf": 1.}]})]


class FakeTeacher:
    def get_booster(self):
        return FakeBooster()


class SourceTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame({"f0": np.linspace(-2., 2., 80)}, index=["id%d" % i for i in range(80)])
        self.p = expit(self.x.f0.to_numpy())
        self.cfg = config()

    def test_row_and_value_hashes_distinguish_scopes(self):
        first = frame_identity(self.x, ["f0"])
        changed = self.x.copy()
        changed.index = ["other%d" % i for i in range(len(changed))]
        self.assertNotEqual(first["train_row_id_hash"], frame_identity(changed, ["f0"])["train_row_id_hash"])
        changed = self.x.copy()
        changed.iloc[0, 0] += 1e-5
        self.assertNotEqual(first["training_x_hash"], frame_identity(changed, ["f0"])["training_x_hash"])

    def test_tree_pool_cache_rejects_training_identity_change(self):
        with tempfile.TemporaryDirectory() as folder:
            rules, z, meta = prepare_source(FakeTeacher(), self.x, self.p, .5, ["f0"],
                                            "TREE_L2", self.cfg, out=Path(folder))
            self.assertEqual(z.dtype, np.float64)
            self.assertEqual(len(rules), 2)
            self.assertTrue(all(r["input_dtype"] == "float32" for r in rules))
            self.assertTrue(all(c[3] == "left" for r in rules for c in r["conditions"]))
            repeated = prepare_source(FakeTeacher(), self.x, self.p, .5, ["f0"],
                                      "TREE_L2", self.cfg, out=Path(folder))
            np.testing.assert_array_equal(repeated[1], z)
            self.assertEqual(repeated[2]["fingerprint"], meta["fingerprint"])
            changed = self.x.copy()
            changed.index = ["holdout%d" % i for i in range(len(changed))]
            with self.assertRaisesRegex(ValueError, "identity changed"):
                prepare_source(FakeTeacher(), changed, self.p, .5, ["f0"],
                               "TREE_L2", self.cfg, out=Path(folder))

    def test_smoke_raw_cap_is_labelled(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["mode"] = "smoke"
        cfg["smoke"]["tree_raw_cap"] = 1
        rules, z, meta = prepare_source(FakeTeacher(), self.x, self.p, .5, ["f0"], "TREE_L2", cfg)
        self.assertTrue(meta["smoke"])
        self.assertEqual(meta["generation"]["smoke_raw_cap_discarded"], 1)
        self.assertEqual(z.shape[1], len(rules))

    def test_cega_directions_merge_without_losing_source_metadata(self):
        rows = [{"class_label": label, "conditions_json": json.dumps(["f0::bin=0"]),
                 "support_count": 20, "support": .5, "weighted_support_own": .3,
                 "candidate_idx": i}
                for i, label in enumerate(["Fraud", "NonFraud"])]
        rules, sources = _cega_rules(pd.DataFrame(rows),
                                   {"f0": [{"left": None, "right": 0.}]}, ["f0"])
        self.assertEqual(len(rules), 1)
        self.assertEqual({r["direction"] for r in sources}, {"Fraud", "NonFraud"})
        self.assertEqual(rules[0]["conditions"], [[0, None, 0., "right"]])

    def test_cega_rebuilds_actual_train_shap_and_restores_cfg(self):
        bootstrap_vendor()
        from core.config_loader import CFG
        from xgboost import XGBClassifier
        old = list(CFG.RAW_FEATURES)
        rng = np.random.default_rng(13)
        x = pd.DataFrame({"f0": np.linspace(-2, 2, 220), "f1": rng.normal(size=220)},
                         index=["cega%d" % i for i in range(220)])
        teacher = XGBClassifier(n_estimators=4, max_depth=2, learning_rate=.5,
                                n_jobs=1, random_state=13, device="cpu")
        teacher.fit(x, (x.f0 > 0).astype(int))
        p = teacher.predict_proba(x)[:, 1]
        with tempfile.TemporaryDirectory() as folder:
            rules, matrix, meta = prepare_source(teacher, x, p, .5, list(x.columns),
                                                "CEGA_L2", self.cfg, out=Path(folder))
            self.assertGreater(len(rules), 0)
            self.assertEqual(matrix.shape, (len(x), len(rules)))
            self.assertTrue(all(r["input_dtype"] == "float64" for r in rules))
            self.assertTrue(all(c[3] == "right" for r in rules for c in r["conditions"]))
            self.assertFalse(meta["generation"]["original_B25_pool_reproduced"])
            self.assertLess(read(Path(folder) / "SHAP_AUDIT.json")["max_abs_error"], 1e-4)
            self.assertTrue((Path(folder) / "source_metadata.csv").exists())
        self.assertEqual(CFG.RAW_FEATURES, old)


class ReferenceTests(unittest.TestCase):
    def setUp(self):
        self.x = pd.DataFrame({"f0": np.linspace(-2., 2., 90)}, index=["scope%d" % i for i in range(90)])
        self.p = expit(self.x.f0.to_numpy())
        self.y = (self.p >= .5).astype(int)
        self.cfg = config()

    def test_interval_conversion_preserves_exact_right_closed_semantics(self):
        rule = _interval_rule([{"feature": "f0", "op": ">", "value": -1.},
                               {"feature": "f0", "op": ">", "value": 0.},
                               {"feature": "f0", "op": "<=", "value": 1.}], ["f0"])
        self.assertEqual(rule, {"input_dtype": "float64", "conditions": [[0, 0., 1., "right"]]})

    def test_native_accumulation_and_reload_preserve_threshold_classes(self):
        model = {"rules": [{"input_dtype": "float64", "conditions": [[0, 0., None, "right"]]}] * 3,
                 "coefficients": [1e16, 1., -1e16], "intercept": 1., "center": 0.,
                 "scale": 1., "threshold": 1., "accumulation": "rulefit_native"}
        x = np.array([[-1.], [1.]])
        before, _ = predict_reference(model, x)
        np.testing.assert_array_equal(before["raw_score"], np.array([1., 1.]))
        with tempfile.TemporaryDirectory() as folder:
            _save_model(model, Path(folder), ["f0"], x)
            after, _ = predict_reference(read(Path(folder) / "model.json"), x)
            np.testing.assert_array_equal(before["pred"], after["pred"])

    def test_tiny_native_fit_exports_unchanged_library_scores(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["rulefit"].update(tree_size=[4], alpha=[.02], n_estimators=2)
        from study.reference import rulefit_candidates
        params = rulefit_candidates(cfg)["c00"]
        model, audit = _fit_member(self.x.to_numpy(), self.p, self.y, ["f0"], params, 17, "c00",
                                   xcheck=np.array([[-10.], [0.], [10.]]))
        self.assertLessEqual(audit["max_native_export_error"], 1e-8)
        self.assertLessEqual(audit["max_native_validation_export_error"], 1e-8)
        self.assertTrue(model["fit_metadata"]["native_zero_threshold_preserved"])
        with tempfile.TemporaryDirectory() as folder:
            _save_model(model, Path(folder), ["f0"], self.x.to_numpy())
            self.assertTrue(read(Path(folder) / "EXPORT_CHECK.json")["class_equal"])

    def test_scope_oof_selection_threshold_and_cache_guard(self):
        cfg = copy.deepcopy(self.cfg)
        cfg["rulefit"]["tree_size"] = [4]
        cfg["rulefit"]["alpha"] = [.005, .02]
        plans = []
        for seed in cfg["seeds"]:
            for split in range(3):
                va = np.arange(split, len(self.x), 3)
                tr = np.setdiff1d(np.arange(len(self.x)), va)
                plans.append({"seed": seed, "split": split,
                              "train_indices": tr.tolist(), "validation_indices": va.tolist()})
        seen = []

        def fake_fit(x, p, y, features, params, seed, cid, xcheck=None):
            seen.append((len(x), set(np.asarray(x)[:, 0]), seed, cid))
            hit = (np.asarray(x)[:, 0] > 0).astype(float)
            scale = hit.std()
            model = {"rules": [{"input_dtype": "float64", "conditions": [[0, 0., None, "right"]]}],
                     "coefficients": [1.], "intercept": 0., "center": float(hit.mean()),
                     "scale": float(scale), "threshold": threshold(y, (hit-hit.mean())/scale),
                     "candidate": {"id": cid}, "accumulation": "rulefit_native"}
            return model, {"max_native_export_error": 0.}

        with tempfile.TemporaryDirectory() as folder, patch("study.reference._fit_member", side_effect=fake_fit):
            result = fit_reference(self.x, self.p, self.y, plans, ["f0"], cfg, Path(folder))
            self.assertEqual(len(seen), 2 * 9 + 1)
            self.assertTrue(all(v[0] == 60 for v in seen[:-1]))
            self.assertEqual(seen[-1][0], len(self.x))
            self.assertEqual(result["selected_candidate"], "c00")
            self.assertEqual(result["oof"]["score"].shape, (3, len(self.x)))
            self.assertEqual(len(result["member_models"]), 9)
            self.assertEqual(result["model"]["threshold"],
                             threshold(self.y, result["oof"]["score"].mean(0)))
            self.assertFalse(result["selection"]["historical_oof_used"])
            repeated = fit_reference(self.x, self.p, self.y, plans, ["f0"], cfg, Path(folder))
            self.assertEqual(len(seen), 19)
            np.testing.assert_array_equal(result["oof"]["pred"], repeated["oof"]["pred"])
            changed = self.x.copy()
            changed.iloc[0, 0] -= .01
            with self.assertRaisesRegex(ValueError, "identity changed"):
                fit_reference(changed, self.p, self.y, plans, ["f0"], cfg, Path(folder))

    def test_out_of_scope_plan_is_rejected_before_fit(self):
        plans = [{"seed": seed, "split": 0, "train_indices": [0, 999],
                  "validation_indices": list(range(1, len(self.x)))} for seed in self.cfg["seeds"]]
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, "outside current scope"):
                fit_reference(self.x, self.p, self.y, plans, ["f0"], self.cfg, Path(folder))


if __name__ == "__main__":
    unittest.main()
