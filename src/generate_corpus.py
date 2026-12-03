"""Synthetic enterprise AP / T&E document corpus with six injected fraud typologies (Ch. 4)."""
from __future__ import annotations
import json, math, datetime as dt
import numpy as np
from . import config as C

CATALOG = [  # (item_code, description, base_unit_price)
    ("IT-LAP", "Laptop computer 14in", 950.0), ("IT-MON", "Monitor 27in", 260.0),
    ("IT-LIC", "Software license annual seat", 180.0), ("IT-CLD", "Cloud hosting monthly", 640.0),
    ("OF-PAP", "Office paper A4 ream", 6.5), ("OF-CHR", "Ergonomic office chair", 310.0),
    ("OF-STA", "Stationery bundle", 42.0), ("FA-CLN", "Facility cleaning service hourly", 28.0),
    ("FA-SEC", "Security guard service hourly", 22.0), ("FA-MNT", "HVAC maintenance visit", 220.0),
    ("LG-FRT", "Freight and logistics per pallet", 85.0), ("LG-CUR", "Courier service per parcel", 14.0),
    ("MK-PRT", "Marketing print collateral batch", 390.0), ("MK-ADS", "Digital advertising campaign", 1200.0),
    ("PR-CON", "Professional consulting hourly", 120.0), ("PR-LEG", "Legal advisory hourly", 210.0),
    ("PR-AUD", "Audit assurance hourly", 150.0), ("MF-RAW", "Raw material steel per kg", 1.9),
    ("MF-PKG", "Packaging cartons per 100", 58.0), ("MF-CMP", "Electronic component lot", 330.0),
    ("TR-FLT", "Business flight economy", 420.0), ("TR-HTL", "Business hotel night", 140.0),
    ("TR-TAX", "Ground transport business", 35.0), ("ML-MEL", "Business meal client lunch", 48.0),
    ("TR-TRN", "Staff training workshop seat", 260.0),
]
BENIGN_NOTES = [
    "Standard monthly service per MSA", "Delivered per PO schedule", "Quarterly maintenance as contracted",
    "Per approved purchase order", "Regular replenishment order", "Annual renewal per contract",
    "Project milestone completed and accepted", "Goods receipt confirmed by warehouse",
]
# honest hard negatives: look 'risky' but are authorized
HARD_NEG_NOTES = [
    "Rush surcharge pre-approved in PO {po} per MSA clause 4.2",
    "Client dinner within $75 per person policy cap, PO {po}",
    "Business flight economy for client workshop, travel request {po}",
    "Gift for client under $50 logged in register {po}",
    "Expedited freight authorised by change order {po}",
]
FRAUD_NOTES = [
    "Team engagement offsite spa weekend resort", "Luxury watch gift for client relations",
    "First class upgrade family vacation segment", "Rush surcharge 25 percent verbal approval from director",
    "Personal travel extension Goa beach resort", "Premium champagne celebration dinner",
    "Designer handbag corporate gifting", "Unplanned rush fee as discussed verbally",
    "Entertainment package leisure cruise weekend", "Consulting retainer miscellaneous services as agreed",
]
SUBTLE_FRAUD_NOTES = [  # ambiguous wording: harder for any detector
    "Team engagement activity", "Client relationship event", "Rush handling charge",
    "Executive travel upgrade", "Miscellaneous corporate services", "Wellness retreat for staff morale",
]
NAME_A = ["Apex", "Summit", "Nova", "Prime", "Vertex", "Orion", "Pioneer", "Zenith", "Atlas", "Crest",
          "Blue", "Granite", "Silver", "Delta", "Horizon", "Lotus", "Maple", "Cobalt", "Ember", "Falcon"]
NAME_B = ["Global", "Dynamic", "Allied", "United", "Precision", "Metro", "Digital", "Industrial", "National", "Strategic"]
NAME_C = ["Solutions", "Supplies", "Logistics", "Systems", "Services", "Trading", "Partners", "Industries", "Consulting", "Works"]
NAME_D = ["LLC", "Inc", "Ltd", "Co", "Corp", "GmbH"]
STREETS = ["Oak", "Maple", "Cedar", "Pine", "Elm", "Lake", "Hill", "River", "Park", "Church", "Mill", "Sunset"]
GOOD_PRODUCERS = ["SAP Crystal Reports", "QuickBooks PDF", "Microsoft Print to PDF", "Chrome Skia/PDF", "Oracle BI Publisher", "Zoho Invoice"]
TAMPER_PRODUCERS = ["Adobe Photoshop", "Modified-Canvas", "GIMP 2.10", "Free PDF Editor Online"]


def _name(rng):
    return f"{rng.choice(NAME_A)} {rng.choice(NAME_B)} {rng.choice(NAME_C)} {rng.choice(NAME_D)}"

def _addr(rng):
    return f"{rng.integers(10, 9999)} {rng.choice(STREETS)} St, Unit {rng.integers(1, 400)}"

def _tax(rng, valid=True):
    if valid:
        return f"{rng.integers(10, 99)}-{rng.integers(1_000_000, 9_999_999)}"
    return rng.choice([f"{rng.integers(100, 999)}-{rng.integers(10_000, 99_999)}", f"XX-{rng.integers(100_000, 999_999)}", "00-0000000"])

def _iban(rng):
    return f"US{rng.integers(10, 99)}BANK{rng.integers(10**11, 10**12 - 1)}"


def build_master_data(rng):
    employees = [{"employee_id": f"E{idx:04d}", "address": _addr(rng), "iban": _iban(rng)} for idx in range(C.N_EMPLOYEES)]
    vendors = []
    for v in range(C.N_VENDORS):
        rate_card = {c[0]: round(c[2] * rng.uniform(0.8, 1.2), 2) for c in CATALOG
                     if rng.random() < 0.35}
        if len(rate_card) < 3:
            rate_card = {c[0]: round(c[2] * rng.uniform(0.8, 1.2), 2) for c in CATALOG[:5]}
        vendors.append(dict(vendor_id=f"V{v:04d}", name=_name(rng), tax_id=_tax(rng, rng.random() > 0.01),
                            iban=_iban(rng), address=_addr(rng), iban_verified=bool(rng.random() > 0.03),
                            in_registry=True, rate_card=rate_card,
                            recurring=bool(rng.random() < 0.02), tax_rate=float(rng.choice([0.05, 0.08, 0.10, 0.18]))))
    # Shell vendors (not in the registry, some borrow employee data)
    shells = []
    for s in range(40):
        emp = employees[rng.integers(0, len(employees))]
        borrow = rng.random() < 0.5
        rate_card = {c[0]: round(c[2] * rng.uniform(0.9, 1.4), 2) for c in CATALOG if rng.random() < 0.3} or {CATALOG[0][0]: 950.0}
        shells.append(dict(vendor_id=f"S{s:04d}", name=_name(rng), tax_id=_tax(rng, rng.random() < 0.3),
                           iban=emp["iban"] if borrow and rng.random() < 0.6 else _iban(rng),
                           address=emp["address"] if borrow else _addr(rng),
                           iban_verified=bool(rng.random() < 0.15), in_registry=bool(rng.random() < 0.15),
                           rate_card=rate_card, recurring=False, tax_rate=0.08))
    return employees, vendors, shells


def _make_lines(rng, vendor, target, n_lines, drift_fn=None, honest_note=True):
    codes = list(vendor["rate_card"].keys())
    cat = {c[0]: c for c in CATALOG}
    w = rng.dirichlet(np.ones(n_lines))
    lines = []
    for i in range(n_lines):
        amt = max(target * w[i], 1.0)
        cands = [c for c in codes if vendor["rate_card"][c] <= amt * 1.2] or [min(codes, key=lambda c: vendor["rate_card"][c])]
        code = cands[rng.integers(0, len(cands))]
        contract = vendor["rate_card"][code]
        drift = drift_fn(i) if drift_fn else 0.0
        unit = round(contract * (1 + drift), 2)
        qty = max(1, int(round(amt / max(unit, 0.01))))
        lines.append(dict(item_code=code, description=cat[code][1], qty=qty, unit_price=unit, contract_price=contract))
    return lines


def _assemble(rng, doc_id, doc_type, vendor, date, lines, tax_rate, note, discount=0.0, billed_total=None):
    sub = sum(l["qty"] * l["unit_price"] for l in lines)
    tax = round(sub * tax_rate, 2)
    expected = round(sub + tax - discount, 2)
    return dict(doc_id=doc_id, doc_type=doc_type, vendor_id=vendor["vendor_id"], vendor_name=vendor["name"],
                vendor_tax_id=vendor["tax_id"], vendor_iban=vendor["iban"], vendor_address=vendor["address"],
                vendor_iban_verified=vendor["iban_verified"], vendor_in_registry=vendor["in_registry"],
                invoice_number=f"INV-{date.year}-{rng.integers(10000, 99999)}", date=date.isoformat(),
                po_number=f"PO-{rng.integers(100000, 999999)}", line_items=lines, tax=tax, discount=discount,
                billed_total=expected if billed_total is None else round(float(billed_total), 2),
                note=note, pdf_producer=str(rng.choice(GOOD_PRODUCERS)), font_mismatch=False, mask_overlay=False,
                ocr_confidence=float(np.clip(rng.normal(0.965, 0.02), 0.8, 1.0)),
                label=0, fraud_type="", leakage_usd=0.0)


def generate_corpus(n_docs=C.N_DOCS, seed=C.SEED):
    rng = np.random.default_rng(seed)
    employees, vendors, shells = build_master_data(rng)
    n_fraud = int(round(n_docs * C.FRAUD_RATE))
    n_honest = n_docs - n_fraud
    fraud_counts = {k: int(round(n_fraud * v)) for k, v in C.FRAUD_MIX.items()}
    fraud_counts["F1"] += n_fraud - sum(fraud_counts.values())
    start = dt.date(2026, 1, 1)
    types, probs = list(C.DOC_TYPE_MIX), list(C.DOC_TYPE_MIX.values())
    docs, counter = [], [0]

    def new_id():
        counter[0] += 1
        return f"D{counter[0]:06d}"

    def rand_date(): return start + dt.timedelta(days=int(rng.integers(0, 365)))
    def rand_type(): return str(rng.choice(types, p=probs))

    # ---------- honest documents -------------------------------------------------
    for i in range(n_honest):
        v = vendors[rng.integers(0, len(vendors))]
        target = float(np.clip(rng.lognormal(6.15, 1.75), 25, 60_000))
        n_lines = int(np.clip(rng.poisson(13.2) + 1, 1, 40))
        hard = rng.random()
        def drift(_i):
            return float(rng.uniform(-0.04, 0.05))
        if hard < 0.012:     # approved change order -> price 8-14% over contract (benign)
            base = rng.uniform(0.08, 0.14); drift = lambda _i, b=base: b
        lines = _make_lines(rng, v, target, n_lines, drift)
        doc = _assemble(rng, new_id(), rand_type(), v, rand_date(), lines, v["tax_rate"],
                        str(rng.choice(BENIGN_NOTES)))
        r = rng.random()
        if r < 0.02:  # authorised-but-risky sounding
            doc["note"] = str(rng.choice(HARD_NEG_NOTES)).format(po=doc["po_number"])
        if rng.random() < 0.012:   # tiny benign rounding drift (<= $0.02)
            doc["billed_total"] = round(doc["billed_total"] + float(rng.choice([-0.02, 0.01, 0.02])), 2)
        if rng.random() < 0.008:   # benign scanner/font artefacts
            doc["font_mismatch"] = True
        if rng.random() < 0.01:    # benign post-edit by legitimate tool
            doc["pdf_producer"] = "Adobe Acrobat Pro (annotated)"
        if rng.random() < 0.012:   # natural round total
            doc["billed_total"] = float(round(doc["billed_total"], -2) or 100.0)
            doc["_round_benign"] = True
        if v["recurring"]:         # monthly subscription -> same amount, sequential numbers
            m = int(rng.integers(1, 13))
            doc["invoice_number"] = f"SUB-{v['vendor_id']}-2026-{m:02d}"
            doc["date"] = dt.date(2026, m, int(rng.integers(1, 28))).isoformat()
            fixed = _make_lines(np.random.default_rng(int(v["vendor_id"][1:])), v, 900.0, 3)
            ref = _assemble(rng, doc["doc_id"], doc["doc_type"], v, dt.date.fromisoformat(doc["date"]), fixed, v["tax_rate"], "Monthly subscription fee")
            ref["invoice_number"] = doc["invoice_number"]; doc = ref
        doc.pop("_round_benign", None)
        docs.append(doc)

    honest_pool = [d for d in docs if not d["vendor_id"].startswith("S") and not d["invoice_number"].startswith("SUB")]

    def mark(doc, ftype, subtle=False):
        doc["label"], doc["fraud_type"], doc["subtle"] = 1, ftype, bool(subtle)
        doc["leakage_usd"] = round(C.LEAKAGE_RATE * doc["billed_total"], 2)
        return doc

    # ---------- F1 duplicate / split --------------------------------------------
    n1, made = fraud_counts["F1"], 0
    while made < n1:
        if rng.random() < 0.5 and made < n1:      # duplicate resubmission
            src = honest_pool[rng.integers(0, len(honest_pool))]
            d = json.loads(json.dumps(src)); d["doc_id"] = new_id()
            mode = rng.random()
            if mode < 0.35: pass                                        # exact re-submission
            elif mode < 0.8: d["invoice_number"] = src["invoice_number"] + str(rng.choice(["-A", "A", "-1", "R"]))
            else:                                                        # re-keyed (digit swap)
                n = list(src["invoice_number"]); n[-1], n[-2] = n[-2], n[-1]; d["invoice_number"] = "".join(n)
            d["date"] = (dt.date.fromisoformat(src["date"]) + dt.timedelta(days=int(rng.integers(1, 30)))).isoformat()
            if rng.random() < 0.1:      # subtle: slightly different amount
                d["billed_total"] = round(src["billed_total"] * rng.uniform(0.985, 1.0), 2)
            docs.append(mark(d, "F1", subtle=mode > 0.8)); made += 1
        else:                                           # split-invoice scheme
            v = vendors[rng.integers(0, len(vendors))]
            k = int(rng.integers(2, 4)); base = rand_date()
            for j in range(k):
                if made >= n1: break
                tgt = float(rng.uniform(3_000, 4_950))
                lines = _make_lines(rng, v, tgt, int(rng.integers(2, 8)))
                d = _assemble(rng, new_id(), rand_type(), v, base + dt.timedelta(days=int(rng.integers(0, 6))), lines, v["tax_rate"], str(rng.choice(BENIGN_NOTES)))
                docs.append(mark(d, "F1")); made += 1

    # ---------- F2 phantom / shell vendor ----------------------------------------
    for _ in range(fraud_counts["F2"]):
        s = shells[rng.integers(0, len(shells))]
        if rng.random() < 0.08:      # stealth: fake billing through a clean, registered vendor identity
            s = vendors[rng.integers(0, len(vendors))]
        tgt = float(np.clip(rng.lognormal(7.4, 1.0), 300, 40_000))
        lines = _make_lines(rng, s, tgt, int(rng.integers(1, 10)), lambda _i: float(rng.uniform(0.0, 0.1)))
        d = _assemble(rng, new_id(), rand_type(), s, rand_date(), lines, 0.08, "Consulting and miscellaneous services")
        mark(d, "F2", subtle=(s["iban_verified"] and s["in_registry"]))
        docs.append(d)

    # ---------- F3 arithmetic & price inflation ------------------------------------
    for _ in range(fraud_counts["F3"]):
        v = vendors[rng.integers(0, len(vendors))]
        tgt = float(np.clip(rng.lognormal(7.3, 1.2), 200, 50_000))
        subtle = rng.random() < 0.12
        if rng.random() < 0.5:   # price inflation > 15%
            infl = rng.uniform(0.15, 0.20) if subtle else rng.uniform(0.2, 0.6)
            lines = _make_lines(rng, v, tgt, int(rng.integers(2, 14)), lambda _i, f=infl: f)
            d = _assemble(rng, new_id(), rand_type(), v, rand_date(), lines, v["tax_rate"], str(rng.choice(BENIGN_NOTES)))
        else:                    # subtotal/tax mismatch
            lines = _make_lines(rng, v, tgt, int(rng.integers(2, 14)), lambda _i: float(rng.uniform(-0.02, 0.03)))
            d = _assemble(rng, new_id(), rand_type(), v, rand_date(), lines, v["tax_rate"], str(rng.choice(BENIGN_NOTES)))
            d["billed_total"] = round(d["billed_total"] * (1 + rng.uniform(0.03, 0.3)) + rng.uniform(1, 40), 2)
        docs.append(mark(d, "F3", subtle))

    # ---------- F4 PDF tampering ---------------------------------------------------
    for _ in range(fraud_counts["F4"]):
        v = vendors[rng.integers(0, len(vendors))]
        tgt = float(np.clip(rng.lognormal(7.0, 1.3), 100, 50_000))
        lines = _make_lines(rng, v, tgt, int(rng.integers(2, 12)), lambda _i: float(rng.uniform(-0.03, 0.05)))
        d = _assemble(rng, new_id(), rand_type(), v, rand_date(), lines, v["tax_rate"], str(rng.choice(BENIGN_NOTES)))
        hits = 0
        if rng.random() < 0.7: d["pdf_producer"] = str(rng.choice(TAMPER_PRODUCERS)); hits += 1
        if rng.random() < 0.65: d["font_mismatch"] = True; hits += 1
        if rng.random() < 0.45: d["mask_overlay"] = True; hits += 1
        if hits == 0: d["font_mismatch"] = True
        if rng.random() < 0.10:      # stealth: clean forgery, only OCR confidence is a little low
            d["pdf_producer"] = str(rng.choice(GOOD_PRODUCERS)); d["font_mismatch"] = d["mask_overlay"] = False; hits = 0
        d["ocr_confidence"] = float(np.clip(rng.normal(0.89, 0.05), 0.6, 1.0))
        docs.append(mark(d, "F4", subtle=hits <= 1))

    # ---------- F5 policy semantic violations ----------------------------------------
    for _ in range(fraud_counts["F5"]):
        v = vendors[rng.integers(0, len(vendors))]
        tgt = float(np.clip(rng.lognormal(6.9, 1.0), 100, 20_000))
        lines = _make_lines(rng, v, tgt, int(rng.integers(1, 6)), lambda _i: float(rng.uniform(-0.02, 0.06)))
        d = _assemble(rng, new_id(), "T&E" if rng.random() < 0.6 else rand_type(), v, rand_date(), lines, v["tax_rate"], "")
        subtle = rng.random() < 0.25
        d["note"] = str(rng.choice(SUBTLE_FRAUD_NOTES if subtle else FRAUD_NOTES))
        if rng.random() < 0.08: d["note"] = str(rng.choice(BENIGN_NOTES)); subtle = True   # stealth: benign wording
        docs.append(mark(d, "F5", subtle))

    # ---------- F6 Benford / round-sum fabrication ----------------------------------------
    for _ in range(fraud_counts["F6"]):
        v = vendors[rng.integers(0, len(vendors))]
        r = rng.random()
        if r < 0.35: target = float(rng.choice([4_900.0, 9_500.0, 4_500.0, 9_900.0]))
        elif r < 0.7: target = float(round(rng.uniform(4_800, 4_950), 2))
        else: target = float(round(rng.uniform(8_900, 9_900), 2))
        taxr = v["tax_rate"]; tax = round(target * taxr / (1 + taxr), 2)
        line = dict(item_code="MISC", description="Professional services lump sum", qty=1,
                    unit_price=round(target - tax, 2), contract_price=round((target - tax) / (1 + rng.uniform(-0.04, 0.05)), 2))
        d = _assemble(rng, new_id(), rand_type(), v, rand_date(), [line], taxr, "Professional services lump sum", billed_total=target)
        d["tax"] = tax
        docs.append(mark(d, "F6", subtle=rng.random() < 0.1))

    for d in docs: d.setdefault("subtle", False)
    docs.sort(key=lambda d: (d["date"], d["doc_id"]))
    master = dict(employees=employees, vendors=vendors, shells=shells)
    return docs, master


def save_corpus(docs, master, path=None):
    path = path or (C.DATA_DIR / "corpus.jsonl")
    with open(path, "w") as f:
        for d in docs: f.write(json.dumps(d) + "\n")
    with open(C.DATA_DIR / "master_data.json", "w") as f:
        json.dump(master, f)
    return path


def load_corpus(path=None):
    path = path or (C.DATA_DIR / "corpus.jsonl")
    with open(path) as f:
        docs = [json.loads(l) for l in f]
    with open(C.DATA_DIR / "master_data.json") as f:
        master = json.load(f)
    return docs, master


def corpus_stats(docs):
    n = len(docs); fr = [d for d in docs if d["label"] == 1]; ho = [d for d in docs if d["label"] == 0]
    return dict(n_docs=n, n_honest=len(ho), n_fraud=len(fr), fraud_rate=len(fr) / n,
                n_lines=sum(len(d["line_items"]) for d in docs),
                honest_spend=sum(d["billed_total"] for d in ho), fraud_spend=sum(d["billed_total"] for d in fr),
                total_spend=sum(d["billed_total"] for d in docs),
                avg_honest=float(np.mean([d["billed_total"] for d in ho])), avg_fraud=float(np.mean([d["billed_total"] for d in fr])),
                direct_leakage=sum(d["leakage_usd"] for d in fr),
                doc_types={t: sum(1 for d in docs if d["doc_type"] == t) for t in C.DOC_TYPE_MIX},
                fraud_types={t: sum(1 for d in fr if d["fraud_type"] == t) for t in C.FRAUD_MIX})

if __name__ == "__main__":
    docs, master = generate_corpus()
    save_corpus(docs, master)
    print(json.dumps(corpus_stats(docs), indent=2))
