"""Turn the raw text/tables of a PDF or Word file into the invoice schema the auditor expects.

Rule-based and transparent: every field records where it came from (found / assumed / missing) so the
report can tell the reviewer exactly what was read from the file and what had to be guessed.
"""
from __future__ import annotations
import re, zlib, datetime as dt
from .ingest import RawDoc
from .generate_corpus import CATALOG

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
DAY_FIRST = True            # 03/04/2026 -> 3 April (set False for US-style month/day files)
TAX_ID_RE = re.compile(r"\b\d{2}-\d{7}\b")
IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{8,30}\b")
CODE_BY_DESC = {c[1].lower(): c[0] for c in CATALOG}
STOP_LABEL = re.compile(r"^\s*[A-Za-z][A-Za-z #/&.]{1,28}\s*:")


# ------------------------------------------------------------------ small parsers
def parse_amount(s) -> float | None:
    if s is None: return None
    t = str(s).strip()
    neg = t.startswith("(") and t.endswith(")") or t.startswith("-")
    t = re.sub(r"[^\d.,]", "", t)
    if not t or not re.search(r"\d", t): return None
    if re.search(r"\d\.\d{3},\d{1,2}$", t) or (t.count(",") == 1 and t.count(".") == 0 and re.search(r",\d{1,2}$", t)):
        t = t.replace(".", "").replace(",", ".")            # European 1.234,56
    else:
        t = t.replace(",", "")
    try: v = float(t)
    except ValueError: return None
    return -v if neg else v


def amounts_in(line: str) -> list[float]:
    s = re.sub(r"\d+(?:\.\d+)?\s*%", " ", line)
    out = []
    for m in re.finditer(r"(?<![\w-])(\(?-?[$€£₹]?\s?\d[\d,]*(?:\.\d{1,4})?\)?)(?![\w-])", s):
        v = parse_amount(m.group(1))
        if v is not None: out.append(v)
    return out


def parse_date(text: str) -> str | None:
    pats = [(r"\b(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})\b", "ymd"), (r"\b(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})\b", "dmy"),
            (r"\b(\d{1,2})(?:st|nd|rd|th)?\s+([A-Za-z]{3})[a-z]*\.?,?\s+(\d{4})\b", "d_mon_y"),
            (r"\b([A-Za-z]{3})[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", "mon_d_y")]
    for pat, kind in pats:
        m = re.search(pat, text)
        if not m: continue
        try:
            if kind == "ymd": y, mo, d = map(int, m.groups())
            elif kind == "dmy":
                a, b, y = map(int, m.groups())
                d, mo = (a, b) if (DAY_FIRST or b > 12) and a <= 31 and b <= 12 else (b, a)
                if mo > 12: d, mo = b, a
            elif kind == "d_mon_y": d, y = int(m.group(1)), int(m.group(3)); mo = MONTHS.get(m.group(2).lower())
            else: mo, d, y = MONTHS.get(m.group(1).lower()), int(m.group(2)), int(m.group(3))
            if mo: return dt.date(y, mo, d).isoformat()
        except (ValueError, TypeError):
            continue
    return None


def _labeled(lines, label_re, value_re=r"(.+?)\s*$", skip_re=None):
    """Find 'Label: value' (value may be on the next line). Returns (value, line_index) or (None, -1)."""
    rx = re.compile(rf"^\W*(?:{label_re})\b[^\S\n]*(?:no\.?|number|#|id)?[^\S\n]*[:\-#]?[^\S\n]*" + value_re, re.I)
    for i, l in enumerate(lines):
        if skip_re and re.search(skip_re, l, re.I): continue
        m = rx.match(l)
        if m and m.group(1).strip(): return m.group(1).strip(), i
        if re.match(rf"^\W*(?:{label_re})\b[^\S\n]*[:\-]\s*$", l, re.I) and i + 1 < len(lines):
            return lines[i + 1].strip(), i + 1
    return None, -1


# ------------------------------------------------------------------ line items
COLS = [("contract", r"contract.*|msa.*|agreed.*|rate\s*card|po\s*(price|rate)"),
        ("idx", r"#|no\.?|s\.?\s*no\.?|sr\.?\s*no\.?|sl\.?\s*no\.?"),
        ("code", r"item\s*code|sku|part\s*(no\.?|number)|code|item\s*(no\.?|number|id)"),
        ("qty", r"qty\.?|quantity|units?|hours|hrs"),
        ("unit", r"unit\s*(price|cost|rate)|price|rate|cost|price\s*per\s*unit"),
        ("amount", r"amount|total|line\s*total|extended(\s*price)?|ext\.?\s*(price|amount)|net\s*amount|value|line\s*amount"),
        ("desc", r"description|desc\.?|details|particulars|item|service|product|goods|item\s*description|description\s*of\s*(goods|services)")]
SUMMARY_ROW = re.compile(r"^\W*(sub\s*-?\s*total|total|tax|vat|gst|cgst|sgst|igst|discount|grand|balance|amount\s*due|shipping)", re.I)


def _map_header(row):
    m = {}
    for j, cell in enumerate(row):
        c = re.sub(r"\(.*?\)|[$€£₹:]", "", cell.lower()).strip()
        for key, pat in COLS:
            if re.fullmatch(pat, c) and key not in m.values(): m[j] = key; break
    return m


def _lines_from_tables(tables):
    for rows in tables:
        for h in range(min(3, len(rows))):
            m = _map_header(rows[h])
            keys = set(m.values()) - {"idx"}
            if ("desc" in keys or "code" in keys) and keys & {"qty", "unit", "amount"} and len(keys) >= 3:
                items = []
                for r in rows[h + 1:]:
                    first = next((c for c in r if c), "")
                    if SUMMARY_ROW.match(first) and not any(m.get(j) == "qty" and parse_amount(c) for j, c in enumerate(r)): break
                    v = {m[j]: c for j, c in enumerate(r) if j in m}
                    qty, unit, amt, con = (parse_amount(v.get(k)) for k in ("qty", "unit", "amount", "contract"))
                    if sum(x is not None for x in (qty, unit, amt)) < 2: continue
                    if qty is None and unit and amt is not None: qty = round(amt / unit, 4) if unit else 1
                    if unit is None and qty and amt is not None: unit = round(amt / qty, 4)
                    items.append(dict(item_code=(v.get("code") or "").strip(), description=(v.get("desc") or "").strip(), qty=qty, unit_price=unit,
                                      contract_price=con, line_amount=amt))
                if items: return items, "table"
    return [], ""


LINE_RX = re.compile(r"^(?:(?P<code>[A-Z]{2,4}-[A-Z0-9]{2,5})\s+)?(?P<desc>.*?[A-Za-z].*?)\s+(?P<qty>\d+(?:\.\d+)?)\s+[$€£₹]?\s?(?P<unit>[\d,]+\.\d{2})\s+[$€£₹]?\s?(?P<amt>[\d,]+\.\d{2})\s*$")


def _lines_from_text(lines):
    items = []
    for l in lines:
        m = LINE_RX.match(l.strip())
        if not m or SUMMARY_ROW.match(m.group("desc")): continue
        q, u, a = float(m.group("qty")), parse_amount(m.group("unit")), parse_amount(m.group("amt"))
        if u:
            items.append(dict(item_code=m.group("code") or "", description=m.group("desc").strip(), qty=q, unit_price=u, contract_price=None, line_amount=a))
    return items, ("text" if items else "")


# ------------------------------------------------------------------ vendor / master data
def _norm(s): return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _find_vendor(master, name, tax_id, iban):
    vs = (master or {}).get("vendors", []) + (master or {}).get("shells", [])
    if tax_id:
        for v in vs:
            if v["tax_id"] == tax_id: return v
    if name:
        for v in vs:
            if _norm(v["name"]) == _norm(name): return v
    if iban:
        for v in vs:
            if v["iban"] == iban: return v
    return None


# ------------------------------------------------------------------ main entry
def parse_document(raw: RawDoc, master=None, strict=False, doc_id=None):
    """Return (doc dict in audit schema, extraction report dict)."""
    L = raw.lines
    text = raw.text
    fields, notes = [], []

    def rec(name, value, status, source=""):
        fields.append(dict(field=name, value="" if value is None else str(value), status=status, source=source))

    # --- document type
    head = " ".join(L[:8]).lower()
    probe = head if re.search(r"invoice|purchase order|statement|expense|reimburs", head) else text.lower()[:1500]
    doc_type = ("PO" if "purchase order" in probe else "Statement" if re.search(r"statement of account|account statement|\bstatement\b", probe)
                else "T&E" if re.search(r"expense|reimburs|t&e", probe) else "Invoice")
    rec("doc_type", doc_type, "found" if re.search(r"invoice|purchase order|statement|expense|reimburs", probe) else "assumed", "title keywords")

    # --- invoice number
    inv, _ = _labeled(L, r"invoice|inv|bill|document|reference|ref", r"([A-Z0-9][A-Z0-9\-/]{3,})", skip_re=r"date|to:|bill\s*to")
    if not inv:
        m = re.search(r"\b(INV[-/ ]?[A-Z0-9][A-Z0-9\-/]{3,})\b", text, re.I); inv = m.group(1) if m else None
    rec("invoice_number", inv, "found" if inv else "assumed", "label/regex")
    if not inv: inv = re.sub(r"\.[^.]+$", "", raw.filename)

    # --- date
    dtxt, _ = _labeled(L, r"invoice\s*date|date\s*of\s*(?:issue|invoice)|issue\s*date|bill\s*date|document\s*date|date", r"(.+)", skip_re=r"due|delivery|ship|valid|expiry")
    date = parse_date(dtxt or "") or parse_date(" ".join(L[:25]))
    rec("date", date, "found" if date else "assumed", "label/regex")
    if not date:
        date = dt.date.today().isoformat(); notes.append("No invoice date found - today's date was used, which can distort split/duplicate history checks.")

    # --- vendor
    vname, vi = _labeled(L, r"vendor|supplier|seller|issued\s*by|payee|remit\s*to|billed\s*by|from|company", r"(.+)", skip_re=r"address|tax|iban|bank|id\b")
    if not vname:
        for l in L[:8]:
            if len(re.findall(r"[A-Za-z]", l)) >= 4 and not re.search(r"invoice|purchase order|statement|expense|page|date|bill to|^\d", l, re.I) and not STOP_LABEL.match(l):
                vname = l.strip(); break
    rec("vendor_name", vname, "found" if vname else "missing", "label/letterhead")
    vname = vname or "Unknown vendor"

    # --- tax id / iban / address / PO
    tid, _ = _labeled(L, r"tax\s*id|tin|ein|vat(?:\s*(?:no|number|reg\w*))?|gstin|pan|tax\s*reg\w*", r"([A-Z0-9][A-Z0-9\-]{4,19})")
    if not tid:
        m = TAX_ID_RE.search(text); tid = m.group(0) if m else None
    rec("vendor_tax_id", tid, "found" if tid else "missing", "label/regex")
    ib, _ = _labeled(L, r"iban|bank\s*account|account\s*(?:no|number)|a/c", r"([A-Z]{2}\d{2}[A-Z0-9]{8,30})")
    if not ib:
        m = IBAN_RE.search(text); ib = m.group(0) if m else None
    rec("vendor_iban", ib, "found" if ib else "missing", "label/regex")
    addr = None
    for l in L:
        if re.search(r"bill\s*to|ship\s*to|customer|buyer|sold\s*to", l, re.I): break
        m = re.match(r"^\W*address\b[^\S\n]*[:\-]?[^\S\n]*(.+)$", l, re.I)
        if m: addr = m.group(1).strip(); break
    if not addr:
        for l in L[:12]:
            if re.match(r"^\d{1,5}\s+\w+.*\b(St|Street|Ave|Avenue|Road|Rd|Lane|Ln|Blvd|Drive|Dr)\b", l.strip(), re.I): addr = l.strip(); break
    rec("vendor_address", addr, "found" if addr else "missing", "label/regex")
    po = re.search(r"\bPO[-\s#:]*\d{4,}\b", text, re.I)
    rec("po_number", po.group(0) if po else None, "found" if po else "assumed", "regex")

    # --- amounts (summary lines carry at most 2 numbers; line-item rows carry 3+)
    def summary(label_re, exclude=None):
        out = []
        for l in L:
            if re.match(rf"^\W*(?:{label_re})\b", l, re.I) and not (exclude and re.search(exclude, l, re.I)):
                a = amounts_in(l)
                if a and len(a) <= 2: out.append((l, a[-1]))
        return out

    subs = summary(r"sub\s*-?\s*total|net\s*amount|total\s*before\s*tax|taxable\s*(?:amount|value)|amount\s*before\s*tax")
    taxes = summary(r"total\s+tax|sales\s+tax|service\s+tax|tax|vat|gst|cgst|sgst|igst", exclude=r"tax\s*(id|no\b|number|reg|invoice|rate)|vat\s*(no|number|reg)")
    discs = summary(r"total\s+discount|discount|rebate|less")
    totals = [(l, a[-1]) for l in L if re.search(r"grand\s*total|total\s*due|amount\s*due|balance\s*due|total\s*payable|invoice\s*total|net\s*payable|amount\s*payable", l, re.I)
              for a in [amounts_in(l)] if a]
    if not totals:
        totals = [(l, a[-1]) for l in L if re.match(r"^\W*total(\s*amount)?\b", l, re.I) and not re.search(r"sub|tax|vat|gst|discount|before|qty", l, re.I)
                  for a in [amounts_in(l)] if a and len(a) <= 2]
    subtotal = subs[-1][1] if subs else None
    if taxes and any(re.search(r"cgst|sgst|igst", l, re.I) for l, _ in taxes):
        tax = sum(a for l, a in taxes if re.search(r"cgst|sgst|igst", l, re.I))
    else:
        tax = taxes[-1][1] if taxes else None
    discount = abs(sum(a for _, a in discs)) if discs else None
    total = totals[-1][1] if totals else None
    rec("subtotal", subtotal, "found" if subtotal is not None else "missing", "summary line")
    rec("tax", tax, "found" if tax is not None else "assumed", "summary line")
    rec("discount", discount, "found" if discount is not None else "assumed", "summary line")
    rec("billed_total", total, "found" if total is not None else "missing", "summary line")

    # --- line items
    items, src = _lines_from_tables(raw.tables)
    if not items: items, src = _lines_from_text(L)
    if not items:
        base = subtotal if subtotal is not None else (None if total is None else round(total - (tax or 0) + (discount or 0), 2))
        if base is not None:
            items, src = [dict(item_code="UNSPEC", description="(no line items found in file)", qty=1, unit_price=base, contract_price=None, line_amount=base)], "synthetic"
            notes.append("No line-item table could be read, so one summary line was built from the totals. Arithmetic and price checks are limited.")
        else:
            notes.append("No line items and no totals could be read - this file may not be an invoice, or it is an image.")
    rec("line_items", f"{len(items)} row(s)" if items else "", "found" if src in ("table", "text") else "missing", src or "-")

    if total is None and items:
        sub = sum(i["qty"] * i["unit_price"] for i in items)
        total = round(sub + (tax or 0) - (discount or 0), 2)
        notes.append("No grand total found - it was computed from the line items, so the total-reconciliation check cannot detect a mismatch.")
    if tax is None: tax = 0.0
    if discount is None: discount = 0.0

    # --- note / justification
    note, ni = _labeled(L, r"notes?|remarks?|memo|comments?|justification|purpose|business\s*purpose|reason|description\s*of\s*(?:services|charges)", r"(.+)")
    note_src = "label"
    if note:
        j = ni + 1
        while j < len(L) and j < ni + 4 and not STOP_LABEL.match(L[j]) and not amounts_in(L[j]): note += " " + L[j].strip(); j += 1
    else:
        free = [l for l in L if len(l.split()) >= 4 and not amounts_in(l) and not STOP_LABEL.match(l) and l.strip() != (vname or "")
                and not re.search(r"invoice|bill to|payment|thank", l, re.I)]
        note, note_src = " ".join(free)[:300], "free text"
    rec("note", (note or "")[:80] + ("..." if note and len(note) > 80 else ""), "found" if note and note_src == "label" else ("assumed" if note else "missing"), note_src)

    # --- vendor master-data lookup
    v = _find_vendor(master, vname, tid, ib)
    mismatch = []
    if v:
        vendor_id, in_reg, ib_ok = v["vendor_id"], v["in_registry"], v["iban_verified"]
        if ib and ib != v["iban"]: ib_ok = False; mismatch.append(f"bank account {ib} differs from the vendor master record ({v['iban']})")
        if tid and tid != v["tax_id"]: ib_ok = False; mismatch.append(f"tax ID {tid} differs from the vendor master record ({v['tax_id']})")
        rec("vendor_master_match", f"{v['vendor_id']} - {v['name']}", "found", "vendor master")
    else:
        vendor_id = "EXT-%06X" % (zlib.crc32(_norm(vname).encode()) & 0xFFFFFF)
        in_reg = ib_ok = not strict
        rec("vendor_master_match", "not in vendor master", "assumed" if not strict else "missing",
            "strict mode: treated as unregistered" if strict else "lenient mode: not penalised")
        if not strict: notes.append("Vendor is not in the vendor master data, so registry and bank checks could not be applied (lenient mode).")
    for m_ in mismatch: notes.append("Vendor master mismatch: " + m_ + ".")

    # --- contract prices from the master rate card
    rate = (v or {}).get("rate_card", {}) if v else {}
    for it in items:
        if not it["item_code"] or it["item_code"] not in rate:
            code = CODE_BY_DESC.get(it["description"].lower())
            if not it["item_code"]: it["item_code"] = code or "UNK"
        if it["contract_price"] is None:
            it["contract_price"] = rate.get(it["item_code"]); it["_contract_known"] = it["contract_price"] is not None
        else: it["_contract_known"] = True
        if it["contract_price"] is None: it["contract_price"] = it["unit_price"]
    known = sum(1 for i in items if i.get("_contract_known"))
    if items and known < len(items):
        notes.append(f"Contract prices were available for {known} of {len(items)} line(s); price-over-contract can only be checked on those.")
    items = [{k: (round(x, 4) if isinstance(x, float) else x) for k, x in i.items()} for i in items]

    sig = raw.signals
    ocr_conf = float(sig["ocr_confidence"]) if "ocr_confidence" in sig else 0.97
    core = ["invoice_number", "date", "vendor_name", "billed_total", "line_items"]
    got = sum(1 for f in fields if f["field"] in core and f["status"] == "found")
    doc = dict(doc_id=doc_id or re.sub(r"[^\w.-]+", "_", re.sub(r"\.[^.]+$", "", raw.filename)), doc_type=doc_type, vendor_id=vendor_id, vendor_name=vname,
               vendor_tax_id=tid or "", vendor_iban=ib or "", vendor_address=addr or "", vendor_iban_verified=bool(ib_ok), vendor_in_registry=bool(in_reg),
               invoice_number=inv, date=date, po_number=(po.group(0) if po else "PO-000000"), line_items=items, tax=round(tax, 2), discount=round(discount, 2),
               billed_total=round(total if total is not None else 0.0, 2), note=note or "", pdf_producer=raw.meta.get("pdf_producer", "Unknown"),
               font_mismatch=bool(sig.get("font_mismatch")), mask_overlay=bool(sig.get("mask_overlay")), meta_tamper=bool(sig.get("tamper")),
               ocr_confidence=round(ocr_conf, 3), _source=raw.filename)
    report = dict(filename=raw.filename, kind=raw.kind, fields=fields, notes=notes + raw.warnings, observations=raw.observations,
                  confidence=got / len(core), auditable=bool(items) and total is not None and total > 0, line_source=src,
                  signals={k: v_ for k, v_ in sig.items()}, pages=raw.pages, preview="\n".join(L[:60]), meta=raw.meta)
    return doc, report
