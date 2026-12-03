"""Builds demo_data/: curated sample documents (with an answer key) to upload into the web app."""
import json, datetime as dt
from pathlib import Path
import numpy as np
from src import config as C
from src.generate_corpus import generate_corpus
from src.forensics import doc_math

OUT = Path(__file__).resolve().parent / "demo_data"; OUT.mkdir(exist_ok=True)
docs, master = generate_corpus(C.N_DOCS, C.SEED)          # same seed => same vendor/employee master data as the pipeline
rng = np.random.default_rng(7)
by_vendor = {}
for d in docs: by_vendor.setdefault(d["vendor_id"], []).append(d)

def pick(pred, k):
    pool = [d for d in docs if pred(d)]; rng.shuffle(pool); return pool[:k]

over = lambda d: max((l["unit_price"] - l["contract_price"]) / l["contract_price"] for l in d["line_items"])
groups = {
 "HONEST-normal": pick(lambda d: d["label"] == 0 and d["billed_total"] < 4000 and d["vendor_in_registry"] and not d["note"].startswith("Rush"), 8),
 "HONEST-hard (pre-approved rush/dinner/gift wording)": pick(lambda d: d["label"] == 0 and "pre-approved" in d["note"] or d["label"] == 0 and "within $" in d["note"], 2),
 "HONEST-hard (approved price change 8-14% over contract)": pick(lambda d: d["label"] == 0 and 0.08 < over(d) < 0.15, 2),
 "HONEST-hard (scanner font artefact)": pick(lambda d: d["label"] == 0 and d["font_mismatch"], 1),
}
for ft in ["F1", "F2", "F3", "F4", "F5", "F6"]:
    groups[f"FRAUD-{ft}"] = pick(lambda d, ft=ft: d["fraud_type"] == ft and not d.get("subtle"), 3)

chosen, role = {}, {}
for g, items in groups.items():
    for d in items: chosen[d["doc_id"]] = d; role[d["doc_id"]] = g
# add the vendor history that makes duplicate / split detection possible
for did, d in list(chosen.items()):
    if d["label"] == 1 and d["fraud_type"] == "F1":
        dd = dt.date.fromisoformat(d["date"])
        for h in by_vendor[d["vendor_id"]]:
            hd = dt.date.fromisoformat(h["date"])
            if h["doc_id"] != did and 0 <= (dd - hd).days <= 120 and abs(h["billed_total"] - d["billed_total"]) <= 0.01 * d["billed_total"] + 1 or \
               (h["fraud_type"] == "F1" and abs((dd - hd).days) <= 7 and h["doc_id"] != did):
                if h["doc_id"] not in chosen: chosen[h["doc_id"]] = h; role[h["doc_id"]] = "context (history for F1 detection)"

demo = sorted(chosen.values(), key=lambda d: (d["date"], d["doc_id"]))
demo_clean = [{k: v for k, v in d.items() if k not in ("subtle",)} for d in demo]
json.dump(demo_clean, open(OUT / "demo_documents.json", "w"), indent=1)

key = ["# Demo data answer key", "", f"`demo_documents.json` contains {len(demo)} documents. Upload it in the web app tab **Audit uploaded documents**.",
       "Documents are generated with the same seed (42) as the pipeline so vendor/payroll master data matches. Ground-truth `label` is included so the app can score itself.", "",
       "| doc_id | date | type | amount | role | ground truth |", "|---|---|---|---|---|---|"]
for d in demo:
    key.append(f"| {d['doc_id']} | {d['date']} | {d['doc_type']} | ${d['billed_total']:,.2f} | {role[d['doc_id']]} | {'FRAUD ' + d['fraud_type'] if d['label'] else 'honest'} |")
key += ["", "Notes: 'context' rows are earlier honest/related invoices from the same vendor; they are needed so duplicate and split-invoice checks have history.",
        "The model is statistical, so a hard-negative honest document may occasionally be held, and a subtle fraud may be missed. That is expected."]
(OUT / "ANSWER_KEY.md").write_text("\n".join(key))

# editable single-document template for hand-made tests
tpl = [{"doc_id": "MY-001", "doc_type": "Invoice", "vendor_id": "V0001", "vendor_name": "Test Vendor LLC", "vendor_tax_id": "12-3456789",
        "vendor_iban": "US00BANK123456789012", "vendor_address": "10 Oak St, Unit 5", "vendor_iban_verified": True, "vendor_in_registry": True,
        "invoice_number": "INV-2026-12345", "date": "2026-12-01", "po_number": "PO-100200",
        "line_items": [{"item_code": "IT-LIC", "description": "Software license annual seat", "qty": 10, "unit_price": 180.0, "contract_price": 178.0}],
        "tax": 144.0, "discount": 0.0, "billed_total": 1944.0, "note": "Per approved purchase order",
        "pdf_producer": "SAP Crystal Reports", "font_mismatch": False, "mask_overlay": False, "ocr_confidence": 0.97}]
json.dump(tpl, open(OUT / "blank_template.json", "w"), indent=1)
print(len(demo), "demo docs ->", OUT)
from collections import Counter; print(Counter(role.values()))
