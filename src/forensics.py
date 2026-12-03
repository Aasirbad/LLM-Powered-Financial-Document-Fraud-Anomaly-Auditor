"""Deterministic symbolic forensic layer (Ch. 3.2): arithmetic, duplicates/splits, metadata, vendor graph, Benford."""
from __future__ import annotations
import math, re, datetime as dt
from collections import defaultdict
import numpy as np
import pandas as pd
from . import config as C

BENFORD = np.array([math.log10(1 + 1 / d) for d in range(1, 10)])
TAMPER_TOKENS = ("photoshop", "canvas", "gimp", "free pdf editor")
TAX_RE = re.compile(r"^\d{2}-\d{7}$")


def levenshtein(a: str, b: str) -> int:
    if a == b: return 0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]

def similarity(a: str, b: str) -> float:
    return 1 - levenshtein(a, b) / max(len(a), len(b), 1)

def leading_digit(x: float) -> int:
    x = abs(x)
    if x <= 0: return 0
    return int(f"{x:.10e}"[0])

def benford_stats(amounts):
    digits = [leading_digit(a) for a in amounts if a > 0]
    n = len(digits)
    if n == 0: return dict(n=0, mad=0.0, chi2=0.0, obs=np.zeros(9))
    obs = np.array([digits.count(d) for d in range(1, 10)], dtype=float)
    exp = BENFORD * n
    return dict(n=n, mad=float(np.mean(np.abs(obs / n - BENFORD))), chi2=float(np.sum((obs - exp) ** 2 / exp)), obs=obs / n)

def doc_math(doc):
    sub = sum(l["qty"] * l["unit_price"] for l in doc["line_items"])
    expected = round(sub + doc["tax"] - doc.get("discount", 0.0), 2)
    return expected, abs(doc["billed_total"] - expected), sub


def extract_symbolic_features(docs: list[dict], master: dict) -> pd.DataFrame:
    """One pass over the chronologically sorted corpus; history only uses *earlier* documents."""
    emp_ibans = {e["iban"] for e in master["employees"]}
    emp_addrs = {e["address"] for e in master["employees"]}
    # vendor-level Benford statistics (label-free)
    by_vendor = defaultdict(list)
    for d in docs: by_vendor[d["vendor_id"]].append(d["billed_total"])
    vendor_mad = {v: (benford_stats(a)["mad"] if len(a) >= 10 else 0.0) for v, a in by_vendor.items()}
    hist = defaultdict(list)      # vendor -> [(date, amount, invoice_number)]
    rows = []
    for d in docs:
        date = dt.date.fromisoformat(d["date"]); h = hist[d["vendor_id"]]
        expected, err, sub = doc_math(d)
        recent = sum(a for (dd, a, _) in h if 0 <= (date - dd).days <= C.SPLIT_WINDOW_DAYS)
        has_recent = any(0 <= (date - dd).days <= C.SPLIT_WINDOW_DAYS for (dd, _, _) in h)
        total = d["billed_total"]
        split = int(has_recent and total < C.APPROVAL_LIMIT and recent + total >= C.APPROVAL_LIMIT)
        # duplicates: fuzzy invoice-id similarity on the same vendor (previous 120 days)
        max_sim, dup_amt = 0.0, 0
        for (dd, a, inv) in h:
            if (date - dd).days > 120: continue
            s = similarity(d["invoice_number"], inv)
            same_amt = abs(a - total) <= 0.01 * max(total, 1)
            if same_amt and s > max_sim: max_sim = s
            if same_amt and s >= 0.80 and d["invoice_number"] != inv: dup_amt = 1
            if same_amt and d["invoice_number"] == inv: dup_amt = 1; max_sim = 1.0
        over = [(l["unit_price"] - l["contract_price"]) / max(l["contract_price"], 0.01) for l in d["line_items"]]
        max_over = max(over) if over else 0.0
        tax_rate = d["tax"] / sub if sub > 0 else 0
        prod = d["pdf_producer"].lower()
        rows.append(dict(
            doc_id=d["doc_id"], label=d["label"], fraud_type=d["fraud_type"], doc_type=d["doc_type"], billed_total=total,
            n_lines=len(d["line_items"]), leakage_usd=d["leakage_usd"],
            # --- 10 symbolic / forensic signals ---
            math_mismatch_flag=int(err > C.MATH_TOLERANCE), math_err_usd=float(math.log1p(err)),
            split_invoice_flag=split, duplicate_flag=int(dup_amt), dup_max_similarity=max_sim,
            near_threshold_flag=int((0.95 * C.APPROVAL_LIMIT <= total < C.APPROVAL_LIMIT) or (0.89 * C.DIRECTOR_LIMIT <= total < C.DIRECTOR_LIMIT)),
            round_total_flag=int(total >= 1000 and abs(total - round(total, -2)) < 0.005),
            price_over_contract_flag=int(max_over > 0.15), max_price_over_pct=float(max_over),
            tax_rate_dev=float(abs(tax_rate - 0.0) if False else min(abs(tax_rate - round(tax_rate, 2)), 1.0)),
            # --- 4 vendor-graph / Benford statistics ---
            payroll_match_flag=int(d["vendor_iban"] in emp_ibans or d["vendor_address"] in emp_addrs),
            vendor_unverified_flag=int((not TAX_RE.match(d["vendor_tax_id"])) + (not d["vendor_iban_verified"]) + (not d["vendor_in_registry"]) > 0),
            vendor_benford_mad=vendor_mad[d["vendor_id"]],
            first_digit_benford_p=float(BENFORD[leading_digit(total) - 1]) if total > 0 else 0.0,
            # --- 4 OCR / metadata tamper metrics ---
            meta_tamper_flag=int(any(t in prod for t in TAMPER_TOKENS) or bool(d.get("meta_tamper", False))),
            font_mismatch_flag=int(d["font_mismatch"]), mask_overlay_flag=int(d["mask_overlay"]),
            ocr_confidence=d["ocr_confidence"],
        ))
        h.append((date, total, d["invoice_number"]))
    return pd.DataFrame(rows)

SYMBOLIC_COLS = ["math_mismatch_flag", "math_err_usd", "split_invoice_flag", "duplicate_flag", "dup_max_similarity",
                 "near_threshold_flag", "round_total_flag", "price_over_contract_flag", "max_price_over_pct", "tax_rate_dev"]
VENDOR_COLS = ["payroll_match_flag", "vendor_unverified_flag", "vendor_benford_mad", "first_digit_benford_p"]
OCR_COLS = ["meta_tamper_flag", "font_mismatch_flag", "mask_overlay_flag", "ocr_confidence"]
