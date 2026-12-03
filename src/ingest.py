"""Read PDF and Word (.docx) files into raw text, tables, metadata and tamper signals.

Nothing here decides whether a document is fraudulent. It only extracts what is in the file
(text, tables, producer metadata, fonts, overlays, tracked changes) so that `parse_invoice.py`
can turn it into the audit schema and the forensic layer can score it.

Optional OCR for scanned PDFs uses the `tesseract` command-line program if it is installed
(no extra Python package needed). Without it, scanned PDFs are reported as "no text layer".
"""
from __future__ import annotations
import io, os, re, shutil, subprocess, tempfile, zipfile
from dataclasses import dataclass, field

MAX_PAGES = 15
MONEY_WORD = re.compile(r"^[$€£₹]?\(?-?\d{1,3}(?:,\d{3})+(?:\.\d{2})?\)?$|^[$€£₹]?\(?-?\d+\.\d{2}\)?$")
BLACKS = ((0,), (0, 0, 0), (0.0,), (0.0, 0.0, 0.0), 0, 0.0)


@dataclass
class RawDoc:
    filename: str
    kind: str                       # "pdf" | "docx"
    text: str = ""
    lines: list = field(default_factory=list)
    tables: list = field(default_factory=list)       # list of tables; table = list of rows; row = list of cell strings
    meta: dict = field(default_factory=dict)         # producer, creator, author, created, modified ...
    signals: dict = field(default_factory=dict)      # font_mismatch, mask_overlay, tamper (bool) + *_evidence strings
    observations: list = field(default_factory=list)  # informational notes (not fed to the model)
    warnings: list = field(default_factory=list)
    pages: int = 1


# --------------------------------------------------------------------------- helpers
def _font_family(name: str) -> str:
    n = re.sub(r"^[A-Z]{6}\+", "", name or "")                       # subset prefix ABCDEF+
    n = re.sub(r"[-,]?(Bold|Italic|Oblique|Regular|Roman|Light|Medium|Semibold|BoldItalic|MT|PS)+", "", n, flags=re.I)
    return n.replace("-", "").replace(" ", "").lower() or "unknown"


def _font_outliers(items):
    """items: [(text, family)] for money-like tokens. Returns (flag, evidence)."""
    if len(items) < 4: return False, ""
    fams = {}
    for _, f in items: fams[f] = fams.get(f, 0) + 1
    dom, n_dom = max(fams.items(), key=lambda kv: kv[1])
    odd = [(t, f) for t, f in items if f != dom]
    if odd and n_dom / len(items) >= 0.7 and len(odd) <= 0.3 * len(items):
        ex = ", ".join(f"'{t}' in {f}" for t, f in odd[:4])
        return True, f"Most amounts use font '{dom}', but {len(odd)} use another font: {ex}."
    return False, ""


def _iou_min(a, b):
    x0, x1 = max(a["x0"], b["x0"]), min(a["x1"], b["x1"]); y0, y1 = max(a["top"], b["top"]), min(a["bottom"], b["bottom"])
    if x1 <= x0 or y1 <= y0: return 0.0
    inter = (x1 - x0) * (y1 - y0)
    return inter / max(1e-6, min((a["x1"] - a["x0"]) * (a["bottom"] - a["top"]), (b["x1"] - b["x0"]) * (b["bottom"] - b["top"])))


def _ocr_image(img):
    """OCR one PIL image with the tesseract CLI -> (text, mean confidence 0-1)."""
    exe = shutil.which("tesseract")
    if not exe: return "", 0.0
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "page.png"); img.save(p)
        out = subprocess.run([exe, p, "stdout", "--psm", "6", "tsv"], capture_output=True, text=True, timeout=180).stdout
    lines, confs, key = {}, [], None
    for row in out.splitlines()[1:]:
        c = row.split("\t")
        if len(c) < 12 or not c[11].strip(): continue
        try: conf = float(c[10])
        except ValueError: continue
        if conf < 0: continue
        confs.append(conf); lines.setdefault((c[2], c[3], c[4]), []).append(c[11].strip())
    text = "\n".join(" ".join(w) for _, w in sorted(lines.items(), key=lambda kv: tuple(int(x) for x in kv[0])))
    return text, (sum(confs) / len(confs) / 100 if confs else 0.0)


# --------------------------------------------------------------------------- PDF
def read_pdf(data: bytes, filename: str = "file.pdf") -> RawDoc:
    import pypdf, pdfplumber
    raw = RawDoc(filename, "pdf")
    reader = pypdf.PdfReader(io.BytesIO(data))
    if reader.is_encrypted:
        try: ok = reader.decrypt("")
        except Exception: ok = 0
        if not ok: raise ValueError("The PDF is password-protected. Remove the password and upload again.")
    info = reader.metadata or {}
    producer, creator = str(info.get("/Producer") or "").strip(), str(info.get("/Creator") or "").strip()
    raw.meta = dict(producer=producer, creator=creator, author=str(info.get("/Author") or ""), title=str(info.get("/Title") or ""))
    try:
        c, m = info.creation_date, info.modification_date
        raw.meta["created"], raw.meta["modified"] = (str(c) if c else ""), (str(m) if m else "")
        if c and m and (m - c).total_seconds() > 86400:
            raw.observations.append(f"The PDF was modified {(m - c).days} day(s) after it was created ({c:%Y-%m-%d} -> {m:%Y-%m-%d}).")
    except Exception:
        pass
    if creator and producer and _font_family(creator) != _font_family(producer) and not any(k in (creator + producer).lower() for k in ("word", "excel", "libreoffice", "skia", "cairo")):
        raw.observations.append(f"Creator ('{creator}') and producer ('{producer}') differ - the file may have been re-saved in another tool.")
    raw.meta["pdf_producer"] = " / ".join(x for x in (creator, producer) if x) or "Unknown"

    texts, money_fonts, overprint, black_masks = [], [], [], []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        raw.pages = len(pdf.pages)
        if raw.pages > MAX_PAGES: raw.warnings.append(f"Only the first {MAX_PAGES} of {raw.pages} pages were analysed.")
        pages = pdf.pages[:MAX_PAGES]
        for pno, page in enumerate(pages, 1):
            texts.append(page.extract_text() or "")
            try:
                for t in page.extract_tables():
                    rows = [[(c or "").replace("\n", " ").strip() for c in r] for r in t if r and any(c for c in r)]
                    if len(rows) >= 2: raw.tables.append(rows)
            except Exception:
                pass
            try:
                words = page.extract_words(extra_attrs=["fontname"], keep_blank_chars=False, use_text_flow=True)
            except Exception:
                words = []
            nums = [w for w in words if any(ch.isdigit() for ch in w["text"])]
            for w in nums:
                if MONEY_WORD.match(w["text"]): money_fonts.append((w["text"], _font_family(w.get("fontname", ""))))
            if len(nums) <= 600:
                for i in range(len(nums)):
                    for j in range(i + 1, len(nums)):
                        if nums[i]["text"] != nums[j]["text"] and _iou_min(nums[i], nums[j]) > 0.5:
                            overprint.append(f"p{pno}: '{nums[j]['text']}' is printed on top of '{nums[i]['text']}' (the earlier amount is still in the file underneath)")
            for r in page.rects:
                col = r.get("non_stroking_color")
                if r.get("fill") and (col in BLACKS) and (r["x1"] - r["x0"]) > 8 and (r["bottom"] - r["top"]) > 4:
                    for w in nums:
                        if MONEY_WORD.match(w["text"]) and _iou_min(w, dict(x0=r["x0"], x1=r["x1"], top=r["top"], bottom=r["bottom"])) > 0.6:
                            black_masks.append(f"p{pno}: a solid black box covers the amount '{w['text']}'")

        text = "\n".join(texts)
        if overprint:               # overlapping text garbles normal extraction; re-read in drawing order so the visible amount wins
            try: text = "\n".join(p.extract_text(use_text_flow=True) or "" for p in pages)
            except Exception: pass
        if len(text.strip()) < 40:                       # scanned / image-only PDF
            raw.signals["ocr_used"] = True
            if shutil.which("tesseract"):
                ocr_texts, confs = [], []
                for page in pages[:5]:
                    try:
                        t, c = _ocr_image(page.to_image(resolution=200).original)
                        ocr_texts.append(t); confs.append(c)
                    except Exception as e:
                        raw.warnings.append(f"OCR failed on a page: {e}")
                text = "\n".join(ocr_texts)
                raw.signals["ocr_confidence"] = sum(confs) / len(confs) if confs else 0.0
                raw.warnings.append("This PDF has no text layer; text was read with OCR, so fonts and overlays cannot be inspected "
                                    f"and numbers may be misread (mean OCR confidence {raw.signals['ocr_confidence']:.0%}).")
            else:
                raw.signals["ocr_confidence"] = 0.0
                raw.warnings.append("This PDF has no text layer (it looks scanned) and OCR is not available. Install Tesseract "
                                    "(https://github.com/tesseract-ocr/tesseract) to read scanned files.")

    flag, ev = _font_outliers(money_fonts)
    raw.signals["font_mismatch"], raw.signals["font_mismatch_evidence"] = flag, ev
    masks = overprint + black_masks
    raw.signals["mask_overlay"], raw.signals["mask_overlay_evidence"] = bool(masks), "; ".join(masks[:4])
    raw.text, raw.lines = text, [l.rstrip() for l in text.splitlines() if l.strip()]
    return raw


# --------------------------------------------------------------------------- DOCX
def read_docx(data: bytes, filename: str = "file.docx") -> RawDoc:
    import docx
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    raw = RawDoc(filename, "docx")
    try:
        d = docx.Document(io.BytesIO(data))
    except Exception as e:
        raise ValueError(f"Could not open the Word file (is it a real .docx?): {e}")
    lines, runs_money = [], []

    def add_par(p):
        t = p.text.strip()
        if t: lines.append(t)
        for r in p.runs:
            if MONEY_WORD.match(r.text.strip()) and r.font.name:
                runs_money.append((r.text.strip(), _font_family(r.font.name)))

    for s in d.sections:                                   # letterhead often lives in the header
        for p in s.header.paragraphs: add_par(p)
    for child in d.element.body.iterchildren():
        tag = child.tag.rsplit("}", 1)[-1]
        if tag == "p":
            add_par(Paragraph(child, d))
        elif tag == "tbl":
            t = Table(child, d); rows = []
            for row in t.rows:
                seen, cells = set(), []
                for c in row.cells:
                    if id(c._tc) in seen: continue            # merged cell repeats
                    seen.add(id(c._tc)); cells.append(c.text.replace("\n", " ").strip())
                    for p in c.paragraphs:
                        for r in p.runs:
                            if r.font.name and MONEY_WORD.match(r.text.strip()):
                                runs_money.append((r.text.strip(), _font_family(r.font.name)))
                if any(cells): rows.append(cells)
            if rows:
                raw.tables.append(rows)
                lines.extend("  ".join(c for c in r if c) for r in rows)
    for s in d.sections:
        for p in s.footer.paragraphs:
            if p.text.strip(): lines.append(p.text.strip())

    cp = d.core_properties
    app = ""
    xml = ""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            xml = z.read("word/document.xml").decode("utf8", "ignore")
            if "docProps/app.xml" in z.namelist():
                m = re.search(r"<Application>(.*?)</Application>", z.read("docProps/app.xml").decode("utf8", "ignore"))
                app = m.group(1) if m else ""
            has_comments = "word/comments.xml" in z.namelist()
    except Exception:
        has_comments = False
    raw.meta = dict(author=cp.author or "", last_modified_by=cp.last_modified_by or "", created=str(cp.created or ""),
                    modified=str(cp.modified or ""), revision=cp.revision, application=app, title=cp.title or "")
    raw.meta["pdf_producer"] = app or "Unknown"

    ins, dele = len(re.findall(r"<w:ins\b", xml)), len(re.findall(r"<w:del\b", xml))
    del_txt = [t for t in re.findall(r"<w:delText[^>]*>(.*?)</w:delText>", xml, flags=re.S) if re.search(r"\d", t)]
    hidden = len(re.findall(r"<w:vanish\b", xml))
    tamper_bits = []
    if ins or dele:
        tamper_bits.append(f"{ins} tracked insertion(s) and {dele} tracked deletion(s)" + (f"; deleted text with numbers: {', '.join(t.strip()[:20] for t in del_txt[:4])}" if del_txt else ""))
    if hidden: tamper_bits.append(f"{hidden} run(s) of hidden text")
    raw.signals["tamper"] = bool(tamper_bits)
    raw.signals["tamper_evidence"] = "Word file contains " + " and ".join(tamper_bits) + "." if tamper_bits else ""
    flag, ev = _font_outliers(runs_money)
    raw.signals["font_mismatch"], raw.signals["font_mismatch_evidence"] = flag, ev
    raw.signals["mask_overlay"], raw.signals["mask_overlay_evidence"] = False, ""

    if cp.author and cp.last_modified_by and cp.author != cp.last_modified_by:
        raw.observations.append(f"Created by '{cp.author}' but last saved by '{cp.last_modified_by}'.")
    try:
        if cp.created and cp.modified and (cp.modified - cp.created).days >= 1:
            raw.observations.append(f"The Word file was last saved {(cp.modified - cp.created).days} day(s) after it was created.")
    except Exception:
        pass
    if has_comments: raw.observations.append("The Word file contains reviewer comments.")
    raw.observations.append("Word files are freely editable, so they carry weaker tamper evidence than system-generated PDFs.")
    raw.lines, raw.text = lines, "\n".join(lines)
    return raw


def read_any(filename: str, data: bytes) -> RawDoc:
    ext = os.path.splitext(filename)[1].lower()
    if ext == ".pdf": return read_pdf(data, filename)
    if ext == ".docx": return read_docx(data, filename)
    if ext == ".doc": raise ValueError("Old .doc files are not supported. Open it in Word and use Save As -> .docx.")
    raise ValueError(f"Unsupported file type: {ext}")
