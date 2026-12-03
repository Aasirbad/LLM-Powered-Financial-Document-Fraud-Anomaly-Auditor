"""Builds demo_data/sample_files/: realistic PDF and Word invoices (some honest, some tampered) to upload into the web app.

Run:  python make_sample_files.py        (needs reportlab + python-docx + pypdf, all in requirements.txt)
Each file is rendered from a record in demo_data/demo_documents.json; the tampered ones carry REAL tamper artefacts
(editor metadata, a different font on one amount, text hidden under a box, tracked changes) so the detectors have something to find.
"""
import copy, io, json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "demo_data" / "sample_files"


def _label(doc):
    return {"PO": "PURCHASE ORDER", "Statement": "STATEMENT OF ACCOUNT", "T&E": "EXPENSE REPORT"}.get(doc["doc_type"], "INVOICE")


def render_pdf(doc, path, producer="Microsoft Print to PDF", courier_row=None, hidden_old_total=None):
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    from reportlab.platypus import Table, TableStyle
    from reportlab.lib import colors
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4); W, H = A4
    c.setTitle(doc["invoice_number"])
    y = H - 60
    c.setFont("Helvetica-Bold", 16); c.drawString(50, y, doc["vendor_name"]); y -= 16
    c.setFont("Helvetica", 9); c.drawString(50, y, doc["vendor_address"]); y -= 28
    c.setFont("Helvetica-Bold", 20); c.drawString(50, y, _label(doc)); y -= 26
    c.setFont("Helvetica", 10)
    meta = [f"Invoice No: {doc['invoice_number']}", f"Date: {doc['date']}", f"PO Number: {doc['po_number']}",
            f"Vendor: {doc['vendor_name']}", f"Tax ID: {doc['vendor_tax_id']}", f"IBAN: {doc['vendor_iban']}"]
    for m in meta: c.drawString(50, y, m); y -= 14
    y -= 8
    rows = [["Item Code", "Description", "Qty", "Unit Price", "Amount"]]
    for l in doc["line_items"]:
        rows.append([l["item_code"], l["description"][:38], f"{l['qty']:g}", f"{l['unit_price']:,.2f}", f"{l['qty'] * l['unit_price']:,.2f}"])
    t = Table(rows, colWidths=[62, 230, 40, 70, 70])
    st = [("FONT", (0, 0), (-1, 0), "Helvetica-Bold", 9), ("FONT", (0, 1), (-1, -1), "Helvetica", 9), ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
          ("ALIGN", (2, 0), (-1, -1), "RIGHT"), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#EEEEEE"))]
    if courier_row is not None: st.append(("FONT", (4, courier_row), (4, courier_row), "Courier", 9))
    t.setStyle(TableStyle(st))
    tw, th = t.wrapOn(c, W, H); t.drawOn(c, 50, y - th); y -= th + 22
    sub = sum(l["qty"] * l["unit_price"] for l in doc["line_items"])
    x = 400
    for lab, val in [("Subtotal:", sub), ("Tax:", doc["tax"])] + ([("Discount:", -doc["discount"])] if doc["discount"] else []):
        c.setFont("Helvetica", 10); c.drawString(x, y, lab); c.drawRightString(W - 50, y, f"{val:,.2f}"); y -= 14
    c.setFont("Helvetica-Bold", 11); c.drawString(x, y, "Total Due:")
    if hidden_old_total is not None:        # the original amount stays in the file underneath a white box
        c.drawRightString(W - 50, y, f"{hidden_old_total:,.2f}")
        c.setFillColor(colors.white); c.setStrokeColor(colors.white); c.rect(W - 130, y - 3, 82, 14, fill=1, stroke=0); c.setFillColor(colors.black)
    c.drawRightString(W - 50, y, f"{doc['billed_total']:,.2f}"); y -= 30
    c.setFont("Helvetica", 10); c.drawString(50, y, f"Notes: {doc['note']}")
    c.showPage(); c.save()
    from pypdf import PdfReader, PdfWriter
    w = PdfWriter(); [w.add_page(p) for p in PdfReader(io.BytesIO(buf.getvalue())).pages]
    w.add_metadata({"/Producer": producer, "/Creator": producer}); w.write(path)


def render_docx(doc, path, tracked_delete=None, author="AP Clerk", last_by=None):
    import docx
    from docx.shared import Pt
    d = docx.Document()
    d.core_properties.author = author; d.core_properties.last_modified_by = last_by or author
    d.add_heading(doc["vendor_name"], 1); d.add_paragraph(doc["vendor_address"])
    d.add_heading(_label(doc).title(), 2)
    for m in [f"Invoice No: {doc['invoice_number']}", f"Date: {doc['date']}", f"PO Number: {doc['po_number']}",
              f"Vendor: {doc['vendor_name']}", f"Tax ID: {doc['vendor_tax_id']}", f"IBAN: {doc['vendor_iban']}"]:
        d.add_paragraph(m)
    t = d.add_table(rows=1, cols=5); t.style = "Table Grid"
    for i, h in enumerate(["Item Code", "Description", "Qty", "Unit Price", "Amount"]): t.rows[0].cells[i].text = h
    for l in doc["line_items"]:
        r = t.add_row().cells
        for i, v in enumerate([l["item_code"], l["description"], f"{l['qty']:g}", f"{l['unit_price']:,.2f}", f"{l['qty'] * l['unit_price']:,.2f}"]): r[i].text = v
    sub = sum(l["qty"] * l["unit_price"] for l in doc["line_items"])
    d.add_paragraph(f"Subtotal: {sub:,.2f}"); d.add_paragraph(f"Tax: {doc['tax']:,.2f}")
    p = d.add_paragraph(); p.add_run(f"Total Due: {doc['billed_total']:,.2f}").bold = True
    d.add_paragraph(f"Notes: {doc['note']}")
    d.save(path)
    if tracked_delete:                      # inject a tracked deletion of the original amount next to the total
        import zipfile, shutil
        tmp = str(path) + ".tmp"
        with zipfile.ZipFile(path) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
            for it in zi.infolist():
                data = zi.read(it.filename)
                if it.filename == "word/document.xml":
                    s = data.decode("utf8")
                    ins = ('<w:p><w:del w:id="901" w:author="Unknown" w:date="2026-01-05T10:00:00Z"><w:r><w:delText>' + tracked_delete +
                           '</w:delText></w:r></w:del></w:p>')
                    s = s.replace("<w:sectPr", ins + "<w:sectPr", 1)
                    data = s.encode("utf8")
                zo.writestr(it, data)
        shutil.move(tmp, path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    docs = {d["doc_id"]: d for d in json.load(open(ROOT / "demo_data" / "demo_documents.json"))}
    g = lambda i: copy.deepcopy(docs[i])
    # 1. clean, system generated
    render_pdf(g("D006927"), OUT / "01_clean_invoice.pdf", producer="QuickBooks PDF")
    # 2. price inflation: unit prices above the contracted rate card
    render_pdf(g("D009681"), OUT / "02_price_above_contract.pdf", producer="Zoho Invoice")
    # 3. policy-violating spend note (spa resort)
    render_pdf(g("D009901"), OUT / "03_spa_resort_expense.pdf", producer="Microsoft Print to PDF")
    # 4. phantom vendor (not in registry, bank unverified)
    render_pdf(g("D009573"), OUT / "04_phantom_vendor.pdf", producer="Zoho Invoice")
    # 5. just below approval limit, round sum
    render_pdf(g("D009997"), OUT / "05_round_amount.pdf", producer="Oracle BI Publisher")
    # 6. edited in Photoshop, one amount in a different font
    render_pdf(g("D009849"), OUT / "06_edited_in_photoshop.pdf", producer="Adobe Photoshop", courier_row=2)
    # 7. original total hidden under a white box
    d7 = g("D009422"); render_pdf(d7, OUT / "07_hidden_amount_under_box.pdf", producer="Free PDF Editor Online", hidden_old_total=round(d7["billed_total"] - 1350.0, 2))
    # 8-9. split invoicing: two invoices from the same vendor within a week (upload both together)
    render_pdf(g("D009421"), OUT / "08_split_part1.pdf", producer="Microsoft Print to PDF")
    render_pdf(g("D009423"), OUT / "09_split_part2.pdf", producer="QuickBooks PDF")
    # 10-11. Word files
    render_docx(g("D007853"), OUT / "10_clean_invoice.docx")
    render_docx(g("D006482"), OUT / "11_tracked_changes.docx", tracked_delete="252.94", author="Vendor Billing", last_by="J. Smith")
    # 12. total inflated: the billed total is 480 higher than the lines, tax and discount support
    d12 = g("D002542"); d12["billed_total"] = round(d12["billed_total"] + 480.0, 2); d12["invoice_number"] = "INV-2026-90017"
    render_pdf(d12, OUT / "12_total_does_not_add_up.pdf", producer="QuickBooks PDF")
    print("Sample files written to", OUT)


if __name__ == "__main__":
    main()
