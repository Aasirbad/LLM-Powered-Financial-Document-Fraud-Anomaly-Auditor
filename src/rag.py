"""Policy-grounded retrieval (Ch. 3.3 stage 1). Offline TF-IDF cosine retriever (swap in BGE/Qdrant in production)."""
from __future__ import annotations
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .policies import POLICY_CHUNKS
from . import config as C


class PolicyRetriever:
    def __init__(self, chunks=POLICY_CHUNKS, top_k=C.TOP_K):
        self.chunks, self.top_k = chunks, top_k
        self.vec = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        self.M = self.vec.fit_transform([c["title"] + " " + c["text"] for c in chunks])

    @staticmethod
    def doc_query(doc: dict) -> str:
        items = " ".join(l["description"] for l in doc["line_items"][:6])
        return f"{doc['doc_type']} {doc['note']} {items} vendor {doc['vendor_name']}"

    def retrieve(self, doc: dict):
        q = self.vec.transform([self.doc_query(doc)])
        sims = (self.M @ q.T).toarray().ravel()          # rows are L2-normalised -> cosine similarity
        idx = np.argsort(-sims)[: self.top_k]
        return [dict(self.chunks[i], score=float(sims[i])) for i in idx]
