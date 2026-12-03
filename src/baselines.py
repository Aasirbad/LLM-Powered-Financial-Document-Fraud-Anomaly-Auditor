"""Four baseline auditors for the benchmark (Ch. 6.3)."""
from __future__ import annotations
import numpy as np
from scipy.sparse import hstack, csr_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from . import config as C


def legacy_erp_rules(F):
    """3-way-match style hard rules: arithmetic, >5% price variance vs PO, duplicate ID, just-under-limit amounts."""
    return ((F.math_mismatch_flag == 1) | (F.max_price_over_pct > 0.05) | (F.duplicate_flag == 1) |
            (F.near_threshold_flag == 1) | (F.vendor_unverified_flag == 1) | (F.meta_tamper_flag == 1)).astype(int).values


class TfidfRF:
    """TF-IDF over the document text + a few raw numeric columns -> Random Forest."""
    def fit(self, docs_tr, y_tr):
        self.v = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=3000)
        T = self.v.fit_transform([self._text(d) for d in docs_tr])
        self.rf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample", n_jobs=-1,
                                         random_state=C.SEED, min_samples_leaf=2).fit(hstack([T, self._num(docs_tr)]).tocsr(), y_tr)
        return self
    @staticmethod
    def _text(d): return f"{d['doc_type']} {d['note']} " + " ".join(l["description"] for l in d["line_items"][:5])
    @staticmethod
    def _num(docs): return csr_matrix(np.array([[d["billed_total"] / 1e4, len(d["line_items"]) / 20] for d in docs]))
    def predict_proba(self, docs):
        return self.rf.predict_proba(hstack([self.v.transform([self._text(d) for d in docs]), self._num(docs)]).tocsr())[:, 1]
