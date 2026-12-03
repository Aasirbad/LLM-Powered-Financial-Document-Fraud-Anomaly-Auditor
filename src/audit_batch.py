"""Audit any uploaded batch of documents with the trained hybrid model (used by the web app and CLI)."""
from __future__ import annotations
import copy
import pandas as pd
from . import config as C
from .forensics import extract_symbolic_features
from .rag import PolicyRetriever
from .llm_auditor import SimulatedLLM, llm_feature_frame
from .meta_fusion import FEATURES

REQUIRED = ["doc_id", "doc_type", "vendor_id", "vendor_name", "vendor_tax_id", "vendor_iban", "vendor_address",
            "invoice_number", "date", "line_items", "tax", "billed_total", "note"]
LINE_REQUIRED = ["item_code", "description", "qty", "unit_price", "contract_price"]
DEFAULTS = dict(discount=0.0, vendor_iban_verified=True, vendor_in_registry=True, po_number="PO-000000",
                pdf_producer="SAP Crystal Reports", font_mismatch=False, mask_overlay=False, ocr_confidence=0.96,
                label=0, fraud_type="", leakage_usd=0.0)

FLAG_TEXT = {
    "math_mismatch_flag": "Line items + tax - discount do not equal the billed total",
    "split_invoice_flag": "Rolling 7-day vendor spend crosses the $5,000 approval limit (split invoicing)",
    "duplicate_flag": "Near-identical invoice number and amount already seen for this vendor",
    "near_threshold_flag": "Amount sits just below an approval threshold",
    "round_total_flag": "Exact round-sum total",
    "price_over_contract_flag": "Unit price more than 15% above the contracted rate",
    "payroll_match_flag": "Vendor bank account or address matches an employee record",
    "vendor_unverified_flag": "Vendor tax ID / bank account / registry check failed",
    "meta_tamper_flag": "PDF producer is an image/PDF editor (post-creation edit)",
    "font_mismatch_flag": "Font mismatch inside numeric columns",
    "mask_overlay_flag": "Opaque mask overlaid on the document",
}


def validate(docs) -> list[str]:
    errs = []
    if not isinstance(docs, list) or not docs:
        return ["Input must be a non-empty JSON list of document objects."]
    ids = set()
    for i, d in enumerate(docs):
        miss = [k for k in REQUIRED if k not in d]
        if miss: errs.append(f"Document #{i + 1} ({d.get('doc_id', '?')}): missing fields {miss}")
        elif not d["line_items"] or any(k not in l for l in d["line_items"] for k in LINE_REQUIRED):
            errs.append(f"Document {d['doc_id']}: each line item needs {LINE_REQUIRED}")
        if d.get("doc_id") in ids: errs.append(f"Duplicate doc_id {d.get('doc_id')}")
        ids.add(d.get("doc_id"))
    return errs


def triggered(row) -> list[str]:
    return [txt for k, txt in FLAG_TEXT.items() if row.get(k, 0) == 1]


def audit_documents(docs, master, mf, auditor=None) -> pd.DataFrame:
    docs = sorted((copy.deepcopy(d) for d in docs), key=lambda d: (d["date"], d["doc_id"]))
    for d in docs:
        for k, v in DEFAULTS.items(): d.setdefault(k, v)
        d["_truth"] = d.get("label", 0)
    auditor = auditor or SimulatedLLM(PolicyRetriever(), grounded=True)
    F = extract_symbolic_features(docs, master).merge(llm_feature_frame(docs, auditor), on="doc_id")
    F["p_fraud"] = mf.predict_proba(F[FEATURES])
    F["action"] = (F.p_fraud >= mf.threshold).map({True: "HOLD_FOR_AUDIT", False: "AUTO_APPROVE"})
    F["reasons"] = [" | ".join(triggered(r)) or "-" for r in F.to_dict("records")]
    F["vendor_name"] = [d["vendor_name"] for d in docs]
    F["note"] = [d["note"] for d in docs]
    return F
