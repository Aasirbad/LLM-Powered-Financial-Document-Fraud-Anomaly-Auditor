"""Calibrated LightGBM meta-fusion + SHAP (Ch. 3.3 stage 3)."""
from __future__ import annotations
import numpy as np, joblib
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import f1_score
from . import config as C
from .forensics import SYMBOLIC_COLS, VENDOR_COLS, OCR_COLS
from .llm_auditor import LLM_COLS

FEATURES = SYMBOLIC_COLS + VENDOR_COLS + OCR_COLS + LLM_COLS     # 10 + 4 + 4 + 4 = 22 signals


class MetaFusion:
    def __init__(self, seed=C.SEED, use_smote=True):
        self.seed, self.use_smote = seed, use_smote
        self.model = LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=10,
                                    subsample=0.9, subsample_freq=1, colsample_bytree=0.9, reg_lambda=1.0,
                                    random_state=seed, verbose=-1)
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
        self.threshold = C.FIXED_THRESHOLD

    def fit(self, X_tr, y_tr, X_val, y_val):
        Xb, yb = X_tr, y_tr
        if self.use_smote:        # SMOTE-Tomek ONLY on the training fold -> no leakage
            try:
                from imblearn.combine import SMOTETomek
                Xb, yb = SMOTETomek(random_state=self.seed).fit_resample(X_tr, y_tr)
            except ImportError:
                print("[warn] imbalanced-learn missing; using class weights instead")
                self.model.set_params(class_weight="balanced")
        self.model.fit(Xb, yb)
        self.iso.fit(self.model.predict_proba(X_val)[:, 1], y_val)   # isotonic calibration on real-prevalence val set
        if C.THRESHOLD_MODE == "tune":
            p = self.predict_proba(X_val)
            grid = np.linspace(0.05, 0.95, 91)
            f1s = [f1_score(y_val, p >= t, zero_division=0) for t in grid]
            best = np.array(f1s).max()
            self.threshold = float(np.mean(grid[np.array(f1s) >= best - 1e-9]))   # middle of the plateau
        else:
            self.threshold = C.FIXED_THRESHOLD
        return self

    def predict_proba(self, X):
        return self.iso.predict(self.model.predict_proba(X)[:, 1])

    def predict(self, X):
        return (self.predict_proba(X) >= self.threshold).astype(int)

    def shap_values(self, X):
        import shap
        sv = shap.TreeExplainer(self.model).shap_values(X)
        return sv[1] if isinstance(sv, list) else (sv[..., 1] if getattr(sv, "ndim", 2) == 3 else sv)

    def save(self, path=C.OUT_DIR / "meta_model.joblib"):
        joblib.dump(self, path)

    @staticmethod
    def load(path=C.OUT_DIR / "meta_model.joblib"):
        return joblib.load(path)
