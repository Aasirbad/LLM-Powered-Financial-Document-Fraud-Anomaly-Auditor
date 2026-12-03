"""Plain-language audit explanations, charts and a self-contained HTML report.

`build_findings` turns the numbers behind every forensic flag into sentences a reviewer can act on
("billed 418.40 but the lines add up to 399.20, difference 19.20") instead of just a flag name.
Charts use one consistent palette (blue = normal, orange = caution, red = problem).
"""
from __future__ import annotations
import base64, datetime as dt, html, io
from dataclasses import dataclass, asdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from . import config as C
from .forensics import doc_math, similarity, benford_stats, BENFORD
from .policies import POLICY_CHUNKS

POLICY = {p["id"]: p for p in POLICY_CHUNKS}
BLUE, ORANGE, RED, GREEN, GREY, INK = "#257de0", "#f47230", "#ec4647", "#008a17", "#9c9c9c", "#191919"
CHART_TEXT = INK
CHART_DARK = False
SEV_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}
SEV_COLOR = {"high": RED, "medium": ORANGE, "low": "#f2a600", "info": BLUE}
FRIENDLY = {
    "math_mismatch_flag": "Total does not match lines", "math_err_usd": "Size of arithmetic error", "split_invoice_flag": "Split invoicing",
    "duplicate_flag": "Duplicate invoice", "dup_max_similarity": "Similarity to earlier invoice", "near_threshold_flag": "Just below approval limit",
    "round_total_flag": "Round-sum total", "price_over_contract_flag": "Price above contract", "max_price_over_pct": "Largest price overrun %",
    "tax_rate_dev": "Odd tax rate", "payroll_match_flag": "Vendor matches an employee", "vendor_unverified_flag": "Vendor not verified",
    "vendor_benford_mad": "Vendor Benford deviation", "first_digit_benford_p": "Leading-digit rarity", "meta_tamper_flag": "Edited after creation",
    "font_mismatch_flag": "Mixed fonts in amounts", "mask_overlay_flag": "Text hidden / covered", "ocr_confidence": "OCR confidence",
    "llm_policy_violation": "AI: policy violation", "llm_price_deviation": "AI: price deviation", "llm_vendor_plausibility": "AI: vendor implausible",
    "llm_justification_consistency": "AI: weak justification"}


@dataclass
class Finding:
    severity: str            # high | medium | low | info
    title: str
    detail: str
    evidence: str = ""
    policy: str = ""         # e.g. "POL-6.1"
    check: str = ""          # forensic flag name


def usd(x): return f"${x:,.2f}"


# ------------------------------------------------------------------ findings
def build_findings(doc: dict, row: dict, batch_docs: list[dict], master: dict | None, report: dict | None = None) -> list[dict]:
    F: list[Finding] = []
    expected, err, sub = doc_math(doc)
    billed = doc["billed_total"]
    if row.get("math_mismatch_flag"):
        direction = "more" if billed > expected else "less"
        F.append(Finding("high", "The total does not match the line items",
                         f"The invoice bills {usd(billed)} but its lines, tax and discount add up to {usd(expected)} - the vendor charged {usd(err)} {direction} than the lines support.",
                         f"Subtotal {usd(sub)} + tax {usd(doc['tax'])} - discount {usd(doc.get('discount', 0))} = {usd(expected)}; billed {usd(billed)}.", "POL-6.1", "math_mismatch_flag"))
    bad = [l for l in doc["line_items"] if l.get("line_amount") is not None and abs(l["line_amount"] - l["qty"] * l["unit_price"]) > 0.02]
    if bad:
        F.append(Finding("high", f"{len(bad)} line(s) where qty x price differs from the printed amount",
                         "The amount printed on the line is not quantity times unit price, so the line itself is mis-added or edited.",
                         "; ".join(f"{l['description'][:30]}: {l['qty']:g} x {l['unit_price']:,.2f} = {l['qty'] * l['unit_price']:,.2f}, printed {l['line_amount']:,.2f}" for l in bad[:4]), "POL-6.1", "math_mismatch_flag"))

    same_vendor = [d for d in batch_docs if d["vendor_id"] == doc["vendor_id"] and d["doc_id"] != doc["doc_id"]]
    date = dt.date.fromisoformat(doc["date"])
    if row.get("split_invoice_flag"):
        near = [d for d in same_vendor if 0 <= (date - dt.date.fromisoformat(d["date"])).days <= C.SPLIT_WINDOW_DAYS]
        tot = billed + sum(d["billed_total"] for d in near)
        F.append(Finding("high", "Possible split invoicing to avoid approval",
                         f"This invoice ({usd(billed)}) is under the {usd(C.APPROVAL_LIMIT)} manager-approval limit, but together with {len(near)} other invoice(s) from the same vendor in the previous {C.SPLIT_WINDOW_DAYS} days the spend is {usd(tot)}.",
                         "; ".join(f"{d['doc_id']} on {d['date']} {usd(d['billed_total'])}" for d in near), "POL-1.2", "split_invoice_flag"))
    if row.get("duplicate_flag"):
        dups = [d for d in same_vendor if 0 <= (date - dt.date.fromisoformat(d["date"])).days <= 120 and abs(d["billed_total"] - billed) <= 0.01 * max(billed, 1)
                and (similarity(doc["invoice_number"], d["invoice_number"]) >= 0.8)]
        F.append(Finding("high", "Looks like a duplicate of an earlier invoice",
                         "Another invoice from the same vendor has (almost) the same invoice number and the same amount - a classic double-billing pattern.",
                         "; ".join(f"{d['doc_id']} ({d['invoice_number']}, {usd(d['billed_total'])}, {d['date']})" for d in dups[:3]) or "matching invoice in the history", "POL-2.1", "duplicate_flag"))
    if row.get("near_threshold_flag"):
        lim = C.DIRECTOR_LIMIT if billed >= 0.89 * C.DIRECTOR_LIMIT else C.APPROVAL_LIMIT
        F.append(Finding("medium", "Amount sits just below an approval limit",
                         f"{usd(billed)} is {billed / lim:.0%} of the {usd(lim)} approval limit. Amounts engineered to stay under a limit are a common sign of threshold avoidance.", "", "POL-7.1", "near_threshold_flag"))
    if row.get("round_total_flag"):
        F.append(Finding("medium", "Exact round-sum total", f"The total {usd(billed)} is an exact multiple of 100. Genuine invoices built from unit prices and tax rarely land on round figures.", "", "POL-7.1", "round_total_flag"))
    if row.get("price_over_contract_flag"):
        over = [(l, (l["unit_price"] - l["contract_price"]) / max(l["contract_price"], 0.01)) for l in doc["line_items"]]
        over = [(l, p) for l, p in over if p > 0.15]
        excess = sum((l["unit_price"] - l["contract_price"]) * l["qty"] for l, _ in over)
        F.append(Finding("high", f"{len(over)} line(s) priced more than 15% above the contract rate",
                         f"Estimated overcharge on these lines: {usd(excess)}. Contracted rates must be honoured unless a signed change order exists.",
                         "; ".join(f"{l['item_code']} {l['unit_price']:,.2f} vs contract {l['contract_price']:,.2f} (+{p:.0%})" for l, p in over[:4]), "POL-4.1", "price_over_contract_flag"))
    if row.get("payroll_match_flag") and master:
        ib = {e["iban"]: e["employee_id"] for e in master["employees"]}; ad = {e["address"]: e["employee_id"] for e in master["employees"]}
        hits = ([f"bank account matches employee {ib[doc['vendor_iban']]}"] if doc["vendor_iban"] in ib else []) + ([f"address matches employee {ad[doc['vendor_address']]}"] if doc["vendor_address"] in ad else [])
        F.append(Finding("high", "Vendor shares bank account or address with an employee", "This is a conflict of interest and a typical shell-vendor red flag.", "; ".join(hits), "POL-3.1", "payroll_match_flag"))
    if row.get("vendor_unverified_flag"):
        why = []
        if not doc["vendor_in_registry"]: why.append("vendor is not in the vendor registry")
        if not doc["vendor_iban_verified"]: why.append("bank account is not verified or differs from the vendor master record")
        import re as _re
        if not _re.match(r"^\d{2}-\d{7}$", doc["vendor_tax_id"]): why.append(f"tax ID '{doc['vendor_tax_id'] or 'missing'}' is not in the expected NN-NNNNNNN format")
        F.append(Finding("high" if not doc["vendor_in_registry"] else "medium", "Vendor could not be verified", "Vendors need to be in the registry with a valid tax ID and verified bank account before payment.", "; ".join(why), "POL-3.1", "vendor_unverified_flag"))
    if row.get("meta_tamper_flag"):
        ev = (report or {}).get("signals", {}).get("tamper_evidence") or f"File producer: {doc['pdf_producer']}."
        F.append(Finding("high", "The file was edited after it was created", "System-generated invoices are not produced by image or PDF editors. Editing is how amounts, dates or bank details get altered.", ev, "POL-6.2", "meta_tamper_flag"))
    if row.get("font_mismatch_flag"):
        ev = (report or {}).get("signals", {}).get("font_mismatch_evidence") or "A different font was detected inside the numeric columns."
        F.append(Finding("medium", "Amounts use inconsistent fonts", "When one number is in a different font from the rest, it was often typed in later. (A scanner can also cause this - verify against the original.)", ev, "POL-6.2", "font_mismatch_flag"))
    if row.get("mask_overlay_flag"):
        ev = (report or {}).get("signals", {}).get("mask_overlay_evidence") or "An opaque box or overlapping text was found over the document."
        F.append(Finding("high", "Text is hidden or covered", "Something was drawn over the original content, so what you see may differ from what was originally issued.", ev, "POL-6.2", "mask_overlay_flag"))
    if float(row.get("vendor_benford_mad", 0)) > 0.015:
        F.append(Finding("low", "Vendor's amounts deviate from Benford's law", f"Across this vendor's invoices the leading-digit pattern differs from natural data (MAD {row['vendor_benford_mad']:.3f}; above 0.015 is non-conforming). This hints at made-up amounts.", "", "POL-7.1", ""))

    # ---- AI semantic layer
    cites = [c for c in str(row.get("llm_citations", "")).split(",") if c in POLICY]
    cite_txt = "; ".join(f"{c} {POLICY[c]['title']}" for c in cites)
    if row.get("llm_policy_violation", 0) > 0.5:
        F.append(Finding("high" if row["llm_policy_violation"] > 0.75 else "medium", "The stated purpose conflicts with spending policy",
                         f"The note on the document reads: \"{doc['note'][:160]}\". The AI auditor judged this to be outside what the travel/expense or rush-charge policy allows.", cite_txt, "POL-5.1", ""))
    if row.get("llm_justification_consistency", 0) > 0.5 and row.get("llm_policy_violation", 0) <= 0.5:
        F.append(Finding("medium", "Business justification is vague or unsupported", "Non-standard charges need a written reason that cites a purchase order or approval record.", f"Note: \"{doc['note'][:160]}\"", "POL-8.1", ""))

    # ---- extraction transparency (files only)
    if report:
        for n in report.get("notes", []): F.append(Finding("low" if "OCR" in n or "No " in n else "info", "Reading the file", n))
        for o in report.get("observations", []): F.append(Finding("info", "File metadata observation", o))
    F.sort(key=lambda f: SEV_ORDER[f.severity])
    return [asdict(f) for f in F]


def passed_checks(row: dict) -> list[str]:
    names = {"math_mismatch_flag": "Total reconciles with line items", "split_invoice_flag": "No split-invoice pattern", "duplicate_flag": "No duplicate found",
             "near_threshold_flag": "Not just below an approval limit", "round_total_flag": "Total is not a round sum", "price_over_contract_flag": "Prices within 15% of contract",
             "payroll_match_flag": "Vendor does not match an employee", "vendor_unverified_flag": "Vendor verified", "meta_tamper_flag": "File producer looks normal",
             "font_mismatch_flag": "Fonts consistent", "mask_overlay_flag": "No hidden or covered text"}
    return [t for k, t in names.items() if not row.get(k, 0)]


def estimated_exposure(doc: dict, row: dict) -> float:
    """Money that looks unsupported: overbilling vs lines + price overruns above contract."""
    expected, err, _ = doc_math(doc)
    ex = max(0.0, doc["billed_total"] - expected)
    ex += sum(max(0.0, (l["unit_price"] - l["contract_price"]) * l["qty"]) for l in doc["line_items"] if (l["unit_price"] - l["contract_price"]) / max(l["contract_price"], 0.01) > 0.15)
    return round(ex, 2)


def top_drivers(contrib: pd.Series, n=3) -> list[str]:
    pos = contrib[contrib > 0].sort_values(ascending=False).head(n)
    return [FRIENDLY.get(k, k) for k in pos.index]


def summary_text(doc: dict, row: dict, findings: list[dict], threshold: float, drivers: list[str] | None = None) -> str:
    p, held = float(row["p_fraud"]), row["action"] == "HOLD_FOR_AUDIT"
    sev = [f for f in findings if f["severity"] in ("high", "medium")]
    head = (f"{doc['doc_id']} ({doc['vendor_name']}, {usd(doc['billed_total'])}) is {'HELD FOR AUDIT' if held else 'AUTO-APPROVED'}: the model puts the chance of fraud or serious error at {p:.0%}, "
            f"{'above' if held else 'below'} the {threshold:.0%} decision threshold.")
    if not sev:
        return head + " No forensic check fired and the AI reviewer found no material concerns."
    body = " The main problems: " + "; ".join(f"({i}) {f['title'].lower()}" for i, f in enumerate(sev[:4], 1)) + "."
    if drivers: body += " The score is driven mostly by: " + ", ".join(drivers) + "."
    ex = estimated_exposure(doc, row)
    if ex > 0: body += f" Estimated unsupported amount: {usd(ex)}."
    if not held: body += " Although the score is under the threshold, the issues above are still worth a look."
    return head + body


# ------------------------------------------------------------------ charts
def set_chart_theme(dark: bool) -> None:
    global CHART_TEXT, CHART_DARK
    CHART_DARK = dark
    CHART_TEXT = "#e6edf5" if dark else INK
    background = "#181f29" if dark else "#ffffff"
    muted = "#a5b1c2" if dark else "#555555"
    matplotlib.rcParams.update({
        "figure.facecolor": background,
        "axes.facecolor": background,
        "savefig.facecolor": background,
        "text.color": CHART_TEXT,
        "axes.labelcolor": muted,
        "xtick.color": muted,
        "ytick.color": muted,
        "axes.edgecolor": "#475466" if dark else "#bbbbbb",
    })


def _style(ax):
    for s in ("top", "right"): ax.spines[s].set_visible(False)
    for s in ("left", "bottom"): ax.spines[s].set_color("#475466" if CHART_DARK else "#bbbbbb")
    muted = "#a5b1c2" if CHART_DARK else "#555555"
    ax.tick_params(colors=muted, labelsize=8); ax.xaxis.label.set_color(muted)


def _png(fig) -> bytes:
    background = "#181f29" if CHART_DARK else "#ffffff"
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=130, bbox_inches="tight", facecolor=background); plt.close(fig); return b.getvalue()


def fig_risk(p, thr):
    fig, ax = plt.subplots(figsize=(6, 1.5))
    ax.barh([0], [thr], color="#d6e6f9", height=.5); ax.barh([0], [1 - thr], left=thr, color="#fbd9d9", height=.5)
    ax.barh([0], [p], color=RED if p >= thr else BLUE, height=.22)
    ax.axvline(thr, color=CHART_TEXT, lw=1.2, ls="--"); ax.text(thr + .01, -.42, f"threshold {thr:.0%}", ha="left", fontsize=8, color=CHART_TEXT)
    ax.text(min(p + .015, .93), 0, f"{p:.0%}", va="center", fontsize=11, fontweight="bold", color=CHART_TEXT)
    ax.set_xlim(0, 1); ax.set_ylim(-.55, .4); ax.set_yticks([]); ax.set_xticks([0, .25, .5, .75, 1]); ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title("Probability of fraud / serious error", loc="left", fontsize=10); _style(ax); ax.spines["left"].set_visible(False)
    return _png(fig)


def fig_reconciliation(doc):
    expected, err, sub = doc_math(doc)
    labels = ["Lines\nsubtotal", "+ Tax", "- Discount", "Expected\ntotal", "Billed\ntotal"]
    vals = [sub, doc["tax"], -abs(doc.get("discount", 0.0)), expected, doc["billed_total"]]
    cols = [BLUE, BLUE, BLUE, GREEN, RED if err > C.MATH_TOLERANCE else GREEN]
    fig, ax = plt.subplots(figsize=(6, 3))
    b = ax.bar(labels, vals, color=cols, width=.55)
    for r, v in zip(b, vals): ax.text(r.get_x() + r.get_width() / 2, v + (max(vals) * .02 if v >= 0 else -max(vals) * .06), f"{v:,.2f}", ha="center", fontsize=8, color=CHART_TEXT)
    ax.set_title("Does the total reconcile?" + (f"  Gap {usd(err)}" if err > C.MATH_TOLERANCE else "  Yes"), loc="left", fontsize=10)
    ax.set_ylabel("USD"); _style(ax)
    return _png(fig)


def fig_prices(doc, max_lines=10):
    groups = {}
    for l in doc["line_items"]:
        if not (l.get("_contract_known", True) or abs(l["unit_price"] - l["contract_price"]) > 1e-9): continue
        k = (l["item_code"], l["description"], round(l["unit_price"], 2), round(l["contract_price"], 2))
        g = groups.setdefault(k, dict(code=l["item_code"], desc=l["description"], unit=l["unit_price"], con=l["contract_price"], n=0)); g["n"] += 1
    if not groups: return None
    G = sorted(groups.values(), key=lambda g: -((g["unit"] - g["con"]) / max(g["con"], .01)))[:max_lines][::-1]
    y = np.arange(len(G)); over = [(g["unit"] - g["con"]) / max(g["con"], .01) for g in G]
    fig, ax = plt.subplots(figsize=(6.4, 0.5 * len(G) + 1.5))
    ax.barh(y + .18, [g["con"] for g in G], height=.34, color="#bcd7f6", label="Contract price")
    ax.barh(y - .18, [g["unit"] for g in G], height=.34, color=[RED if o > .15 else BLUE for o in over], label="Billed unit price")
    xmax = max(max(g["unit"], g["con"]) for g in G)
    for i, (g, o) in enumerate(zip(G, over)): ax.text(max(g["unit"], g["con"]) + xmax * .02, i, f"{o:+.0%}" + (f"  (x{g['n']} lines)" if g["n"] > 1 else ""), va="center", fontsize=8, color=RED if o > .15 else "#555555")
    ax.set_xlim(0, xmax * 1.3)
    ax.set_yticks(y); ax.set_yticklabels([f"{g['code']} {g['desc']}"[:36] for g in G], fontsize=7)
    ax.set_title("Billed price vs contract price (red = over the 15% tolerance)", loc="left", fontsize=10)
    ax.legend(fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(.5, -.12), ncol=2); _style(ax)
    return _png(fig)


def fig_signals(row):
    ks = ["llm_policy_violation", "llm_price_deviation", "llm_vendor_plausibility", "llm_justification_consistency"]
    v = [float(row.get(k, 0)) for k in ks]
    fig, ax = plt.subplots(figsize=(6, 2.2))
    ax.barh([FRIENDLY[k].replace("AI: ", "") for k in ks][::-1], v[::-1], color=[RED if x > .5 else BLUE for x in v[::-1]], height=.5)
    ax.axvline(.5, color=CHART_TEXT, lw=1, ls="--"); ax.set_xlim(0, 1); ax.set_title("AI reviewer scores (dashed = concern level)", loc="left", fontsize=10); _style(ax)
    return _png(fig)


def fig_shap(mf, row_df, features):
    try:
        sv = mf.shap_values(row_df[features])[0]
    except Exception:
        return None, None
    s = pd.Series(sv, index=features)
    top = s.sort_values(key=abs, ascending=False).head(8)[::-1]
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.barh([FRIENDLY.get(k, k) for k in top.index], top.values, color=[RED if v > 0 else BLUE for v in top.values], height=.6)
    ax.axvline(0, color="#888888", lw=.8); ax.set_title("What pushed the score (red = raises risk, blue = lowers it)", loc="left", fontsize=10); _style(ax)
    return _png(fig), s


def fig_batch_ranking(R, thr, top=20):
    d = R.sort_values("p_fraud", ascending=False).head(top)[::-1]
    fig, ax = plt.subplots(figsize=(7, 0.32 * len(d) + 1.2))
    ax.barh(d.doc_id.astype(str).str[:28], d.p_fraud, color=[RED if p >= thr else BLUE for p in d.p_fraud], height=.6)
    ax.axvline(thr, color=CHART_TEXT, ls="--", lw=1); ax.text(thr, len(d) - .4, f" threshold {thr:.0%}", fontsize=8, va="bottom")
    ax.set_xlim(0, 1.02); ax.set_xlabel("Probability of fraud / serious error"); ax.set_title("Documents ranked by risk (red = held for audit)", loc="left", fontsize=10); _style(ax)
    return _png(fig)


HEAT_COLS = {"math_mismatch_flag": "Math", "split_invoice_flag": "Split", "duplicate_flag": "Duplicate", "near_threshold_flag": "Near limit", "round_total_flag": "Round sum",
             "price_over_contract_flag": "Price>contract", "payroll_match_flag": "Employee match", "vendor_unverified_flag": "Vendor", "meta_tamper_flag": "Edited file",
             "font_mismatch_flag": "Fonts", "mask_overlay_flag": "Hidden text", "ai_policy_flag": "AI: policy"}


def fig_batch_heatmap(R, max_docs=30):
    d = R.sort_values("p_fraud", ascending=False).head(max_docs).copy()
    d["ai_policy_flag"] = (d.llm_policy_violation > 0.5).astype(int)
    cols = [c for c in HEAT_COLS if c in d.columns]
    M = d[cols].astype(float).values
    if M.sum() == 0: return None
    fig, ax = plt.subplots(figsize=(7.2, 0.3 * len(d) + 1.6))
    empty_cell = "#2a3442" if CHART_DARK else "#f1f3f5"
    grid_color = "#475466" if CHART_DARK else "white"
    ax.imshow(M, aspect="auto", cmap=matplotlib.colors.ListedColormap([empty_cell, RED]))
    ax.set_xticks(range(len(cols))); ax.set_xticklabels([HEAT_COLS[c] for c in cols], rotation=40, ha="right", fontsize=8)
    ax.set_yticks(range(len(d))); ax.set_yticklabels(d.doc_id.astype(str).str[:26], fontsize=7)
    ax.set_xticks(np.arange(-.5, len(cols)), minor=True); ax.set_yticks(np.arange(-.5, len(d)), minor=True); ax.grid(which="minor", color=grid_color, lw=1.5); ax.tick_params(which="minor", length=0)
    ax.set_title("Which checks fired on which document", loc="left", fontsize=10)
    for s in ax.spines.values(): s.set_visible(False)
    return _png(fig)


def fig_flag_counts(R):
    R = R.assign(ai_policy_flag=(R.llm_policy_violation > 0.5).astype(int))
    cols = [c for c in HEAT_COLS if c in R.columns]
    cnt = R[cols].sum().astype(int).rename(index=HEAT_COLS).sort_values()
    cnt = cnt[cnt > 0]
    if cnt.empty: return None
    fig, ax = plt.subplots(figsize=(6, 0.34 * len(cnt) + 1.1))
    ax.barh(cnt.index, cnt.values, color=ORANGE, height=.6)
    for i, v in enumerate(cnt.values): ax.text(v + .05, i, str(v), va="center", fontsize=8)
    ax.set_title("How many documents tripped each check", loc="left", fontsize=10); _style(ax); ax.xaxis.get_major_locator().set_params(integer=True)
    return _png(fig)


def fig_benford(docs):
    amounts = [d["billed_total"] for d in docs if d["billed_total"] > 0] + [l["qty"] * l["unit_price"] for d in docs for l in d["line_items"] if l["qty"] * l["unit_price"] > 0]
    st = benford_stats(amounts)
    if st["n"] < 30: return None
    fig, ax = plt.subplots(figsize=(6, 3))
    x = np.arange(1, 10)
    ax.bar(x, st["obs"], color="#bcd7f6", width=.6, label="Observed (these files)"); ax.plot(x, BENFORD, color=RED, marker="o", lw=2, label="Expected (Benford)")
    ax.set_xticks(x); ax.set_xlabel("Leading digit"); ax.set_ylabel("Share"); ax.legend(frameon=False, fontsize=8)
    ax.set_title(f"Leading-digit test on {st['n']} amounts (MAD {st['mad']:.3f})", loc="left", fontsize=10); _style(ax)
    return _png(fig)


# ------------------------------------------------------------------ HTML report
def _img(b): return f'<img src="data:image/png;base64,{base64.b64encode(b).decode()}" style="max-width:100%">' if b else ""


def build_html_report(R: pd.DataFrame, docs: list[dict], findings: dict, summaries: dict, reports: dict, thr: float, mf=None, features=None, max_detail=25) -> str:
    docs_by = {d["doc_id"]: d for d in docs}
    e = html.escape
    out = [f"""<!doctype html><meta charset="utf-8"><title>Fraud audit report</title><style>
body{{font:14px/1.5 system-ui,Segoe UI,Arial;margin:0;background:#f6f7f9;color:#191919}}main{{max-width:980px;margin:auto;padding:24px}}
.card{{background:#fff;border:1px solid #e3e5e8;border-radius:10px;padding:16px 20px;margin:16px 0}}h1{{margin:0 0 4px}}h2{{margin:0 0 8px;font-size:18px}}
.kpi{{display:flex;gap:12px;flex-wrap:wrap}}.kpi div{{flex:1;min-width:150px;background:#fff;border:1px solid #e3e5e8;border-radius:10px;padding:12px}}.kpi b{{font-size:24px;display:block}}
.pill{{display:inline-block;padding:2px 10px;border-radius:99px;color:#fff;font-size:12px}}table{{border-collapse:collapse;width:100%;font-size:13px}}td,th{{border-bottom:1px solid #eee;padding:6px 8px;text-align:left}}
.f{{border-left:5px solid #ccc;padding:6px 12px;margin:8px 0;background:#fafafa}}small{{color:#666}}</style><main>
<h1>Document fraud &amp; anomaly audit</h1><small>Generated {dt.datetime.now():%Y-%m-%d %H:%M} &middot; decision threshold {thr:.0%} &middot; automated risk prioritisation only - payment decisions need a certified human auditor.</small>"""]
    held = R[R.action == "HOLD_FOR_AUDIT"]
    out.append(f'<div class="kpi"><div><b>{len(R)}</b>documents audited</div><div><b style="color:{RED}">{len(held)}</b>held for audit</div>'
               f'<div><b style="color:{GREEN}">{len(R) - len(held)}</b>auto-approved</div><div><b>{usd(held.billed_total.sum())}</b>spend on hold</div></div>')
    out.append('<div class="card"><h2>Batch overview</h2>' + _img(fig_batch_ranking(R, thr)) + _img(fig_batch_heatmap(R)) + _img(fig_flag_counts(R)) + _img(fig_benford(docs)) + "</div>")
    out.append('<div class="card"><h2>Results</h2><table><tr><th>Document</th><th>Vendor</th><th>Total</th><th>P(fraud)</th><th>Decision</th><th>Top problem</th></tr>')
    for _, r in R.sort_values("p_fraud", ascending=False).iterrows():
        fs = [f for f in findings[r.doc_id] if f["severity"] in ("high", "medium")]
        col = RED if r.action == "HOLD_FOR_AUDIT" else GREEN
        out.append(f"<tr><td>{e(str(r.doc_id))}</td><td>{e(r.vendor_name)}</td><td>{usd(r.billed_total)}</td><td>{r.p_fraud:.0%}</td><td><span class='pill' style='background:{col}'>{r.action.replace('_', ' ')}</span></td><td>{e(fs[0]['title']) if fs else '-'}</td></tr>")
    out.append("</table></div>")
    for n, (_, r) in enumerate(R.sort_values("p_fraud", ascending=False).iterrows()):
        if n >= max_detail: out.append(f"<p><small>Detailed pages are shown for the {max_detail} highest-risk documents.</small></p>"); break
        d = docs_by[r.doc_id]; rep = reports.get(r.doc_id)
        out.append(f'<div class="card"><h2>{e(str(r.doc_id))} - {e(d["vendor_name"])}</h2><p>{e(summaries[r.doc_id])}</p>')
        out.append(_img(fig_risk(float(r.p_fraud), thr)))
        for f in findings[r.doc_id]:
            out.append(f'<div class="f" style="border-color:{SEV_COLOR[f["severity"]]}"><b>[{f["severity"].upper()}] {e(f["title"])}</b>'
                       + (f' <small>{e(f["policy"])}</small>' if f["policy"] else "") + f'<br>{e(f["detail"])}' + (f'<br><small>Evidence: {e(f["evidence"])}</small>' if f["evidence"] else "") + "</div>")
        out.append(_img(fig_reconciliation(d)) + _img(fig_prices(d)) + _img(fig_signals(r.to_dict())))
        if mf is not None:
            b, _ = fig_shap(mf, R[R.doc_id == r.doc_id], features); out.append(_img(b))
        if rep:
            out.append("<details><summary>What was read from the file</summary><table><tr><th>Field</th><th>Value</th><th>Status</th></tr>" +
                       "".join(f"<tr><td>{e(x['field'])}</td><td>{e(x['value'])}</td><td>{x['status']}</td></tr>" for x in rep["fields"]) + "</table></details>")
        out.append("</div>")
    return "".join(out) + "</main>"
