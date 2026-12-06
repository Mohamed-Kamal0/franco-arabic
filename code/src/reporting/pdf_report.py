"""Automatic Academic PDF Report Generator with proper Arabic RTL shaping and embedded charts.

Generates Franco_Arabic_Complete_Project_Report.pdf automatically from:
- Cleaning reports (cleaning_report.json)
- Completed experiment outputs (comparison_summary.json, metrics.json, error_analysis.json)
- Preserved historical workspace results (historical_results.json)
Clearly distinguishes measured results, historical results, and pending Kaggle experiments.
Never fabricates metrics or conclusions.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from xml.sax.saxutils import escape as xml_escape

from .charts import (
    draw_architecture_comparison_diagram,
    draw_cleaning_pipeline_diagram,
    plot_cleaning_charts,
)

ARABIC_RANGE_RX = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")


def shape_arabic(text: str) -> str:
    """Shape and reorder Arabic text for right-to-left rendering in ReportLab PDFs."""
    if not text or not ARABIC_RANGE_RX.search(text):
        return text
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display

        reshaped = arabic_reshaper.reshape(text)
        return get_display(reshaped)
    except ImportError as exc:
        raise RuntimeError("Arabic PDF output requires arabic-reshaper and python-bidi (see requirements.txt).") from exc


Tuple_Font = Tuple[Optional[str], Optional[str]]


def _discover_unicode_font() -> Tuple_Font:
    """Find a system TrueType font with full Latin + Arabic Unicode coverage across Linux/Kaggle/Windows."""
    candidates = [
        # Linux / Kaggle standard Arabic-capable fonts
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/freefont/FreeSans.ttf", "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"),
        ("/usr/share/fonts/truetype/noto/NotoNaskhArabic-Regular.ttf", "/usr/share/fonts/truetype/noto/NotoNaskhArabic-Bold.ttf"),
        ("/usr/share/fonts/truetype/amiri/Amiri-Regular.ttf", "/usr/share/fonts/truetype/amiri/Amiri-Bold.ttf"),
        # Windows standard Arabic-capable fonts
        ("C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/arialbd.ttf"),
        ("C:/Windows/Fonts/tahoma.ttf", "C:/Windows/Fonts/tahomabd.ttf"),
        ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/segoeuib.ttf"),
        ("C:/Windows/Fonts/calibri.ttf", "C:/Windows/Fonts/calibrib.ttf"),
    ]
    for reg, bold in candidates:
        if Path(reg).is_file():
            return reg, (bold if Path(bold).is_file() else reg)
    return None, None


def _fmt_pct(val: Optional[float], fallback: str = "Pending") -> str:
    return f"{val * 100:.2f}%" if val is not None else fallback


def generate_academic_pdf(
    output_pdf: Path | str,
    *,
    cleaning_report_path: Optional[Path | str] = None,
    comparison_summary_path: Optional[Path | str] = None,
    historical_path: Optional[Path | str] = None,
    local_panel_metrics=None,
    assets_dir: Optional[Path | str] = None,
) -> Path:
    """Build the complete Franco_Arabic_Complete_Project_Report.pdf automatically."""
    from reportlab.lib import colors
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
    from reportlab.lib.units import cm
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        Image,
        PageBreak,
        Paragraph,
        SimpleDocTemplate,
        Spacer,
        Table,
        TableStyle,
    )

    out_pdf = Path(output_pdf).resolve()
    out_pdf.parent.mkdir(parents=True, exist_ok=True)
    work_assets = Path(assets_dir).resolve() if assets_dir else (out_pdf.parent / "_pdf_assets")
    work_assets.mkdir(parents=True, exist_ok=True)

    # Register Unicode Arabic-capable font
    reg_ttf, bold_ttf = _discover_unicode_font()
    font_reg = "Helvetica"
    font_bold = "Helvetica-Bold"
    if not reg_ttf:
        raise RuntimeError("Install an Arabic-capable TrueType font such as DejaVu Sans.")
    if reg_ttf:
        pdfmetrics.registerFont(TTFont("UniSans", reg_ttf))
        pdfmetrics.registerFont(TTFont("UniSansBold", bold_ttf or reg_ttf))
        pdfmetrics.registerFontFamily(
            "UniSans",
            normal="UniSans",
            bold="UniSansBold",
            italic="UniSans",
            boldItalic="UniSansBold",
        )
        font_reg = "UniSans"
        font_bold = "UniSansBold"

    cleaning = json.loads(Path(cleaning_report_path).read_text(encoding="utf-8")) if (cleaning_report_path and Path(cleaning_report_path).is_file()) else None
    comp = json.loads(Path(comparison_summary_path).read_text(encoding="utf-8")) if (comparison_summary_path and Path(comparison_summary_path).is_file()) else None
    hist = json.loads(Path(historical_path).read_text(encoding="utf-8")) if (historical_path and Path(historical_path).is_file()) else None

    leaderboard = (comp or {}).get("leaderboard", [])
    if leaderboard and cleaning_report_path:
        fingerprint_path = Path(cleaning_report_path).parent / "dataset_fingerprint.json"
        if fingerprint_path.exists():
            snapshot = json.loads(fingerprint_path.read_text(encoding="utf-8"))
            if leaderboard[0]["dataset_fingerprint"] != snapshot["dataset_fingerprint"]:
                raise ValueError("Cleaning report and ranked experiments refer to different datasets")
    best_model = ((comp or {}).get("highlights") or {}).get("best_overall")

    # Render architectural & pipeline diagrams
    pipe_img = draw_cleaning_pipeline_diagram(work_assets / "cleaning_pipeline.png")
    arch_img = draw_architecture_comparison_diagram(work_assets / "architectures.png")
    clean_charts = plot_cleaning_charts(cleaning, work_assets) if cleaning else {}
    comp_charts = (comp or {}).get("charts", {})

    # Styles
    base_styles = getSampleStyleSheet()
    st_title = ParagraphStyle("TitleCustom", parent=base_styles["Title"], fontName=font_bold, fontSize=20, leading=25, textColor=colors.HexColor("#0F172A"), alignment=TA_CENTER, spaceAfter=10)
    st_sub = ParagraphStyle("SubCustom", parent=base_styles["Normal"], fontName=font_reg, fontSize=11, leading=15, textColor=colors.HexColor("#475569"), alignment=TA_CENTER, spaceAfter=18)
    st_h1 = ParagraphStyle("H1Custom", parent=base_styles["Heading1"], fontName=font_bold, fontSize=13.5, leading=18, textColor=colors.HexColor("#1D4ED8"), spaceBefore=14, spaceAfter=6)
    st_h2 = ParagraphStyle("H2Custom", parent=base_styles["Heading2"], fontName=font_bold, fontSize=11, leading=15, textColor=colors.HexColor("#0F766E"), spaceBefore=8, spaceAfter=4)
    st_body = ParagraphStyle("BodyCustom", parent=base_styles["Normal"], fontName=font_reg, fontSize=9.6, leading=14.2, alignment=TA_JUSTIFY, spaceAfter=6)
    st_eq = ParagraphStyle("EqCustom", parent=base_styles["Normal"], fontName=font_reg, fontSize=9.4, leading=13.5, leftIndent=18, backColor=colors.HexColor("#F8FAFC"), borderPadding=5, spaceBefore=4, spaceAfter=6)
    st_note = ParagraphStyle("NoteCustom", parent=base_styles["Normal"], fontName=font_bold, fontSize=9.2, leading=13.5, backColor=colors.HexColor("#FEF3C7"), textColor=colors.HexColor("#92400E"), borderPadding=6, spaceAfter=8)
    st_cell = ParagraphStyle("CellCustom", parent=base_styles["Normal"], fontName=font_reg, fontSize=8.4, leading=11.5, alignment=TA_LEFT)
    st_cell_hdr = ParagraphStyle("CellHdr", parent=base_styles["Normal"], fontName=font_bold, fontSize=8.5, leading=11.5, textColor=colors.white)

    story: List[Any] = []

    def _rl_text(text: Any) -> str:
        return xml_escape(shape_arabic(str(text)))

    def add_h1(num: int, title: str) -> None:
        story.append(Paragraph(_rl_text(f"{num}. {title}"), st_h1))

    def add_h2(title: str) -> None:
        story.append(Paragraph(_rl_text(title), st_h2))

    def add_p(text: str) -> None:
        story.append(Paragraph(_rl_text(text), st_body))

    def add_eq(text: str) -> None:
        story.append(Paragraph(_rl_text(text), st_eq))

    def add_table(headers: Sequence[str], rows: Sequence[Sequence[str]], col_widths: Optional[Sequence[float]] = None) -> None:
        data = [[Paragraph(_rl_text(h), st_cell_hdr) for h in headers]]
        from reportlab.pdfbase.pdfmetrics import stringWidth
        from reportlab.lib.enums import TA_RIGHT
        rtl = ParagraphStyle("ArabicTableCell", parent=st_cell, alignment=TA_RIGHT)
        for row in rows:
            cells = []
            for i, value in enumerate(row):
                value = str(value)
                if not ARABIC_RANGE_RX.search(value):
                    cells.append(Paragraph(_rl_text(value), st_cell))
                    continue
                lines = []
                for paragraph in value.splitlines():
                    line = ""
                    for word in paragraph.split():
                        combined = (line + " " + word).strip()
                        if line and stringWidth(shape_arabic(combined), rtl.fontName, rtl.fontSize) > col_widths[i] - 12:
                            lines.append(_rl_text(line))
                            line = word
                        else:
                            line = combined
                    lines.append(_rl_text(line))
                cells.append(Paragraph("<br/>".join(lines), rtl))
            data.append(cells)
        tbl = Table(data, colWidths=col_widths, repeatRows=1)
        tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1E3A8A")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 5),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(tbl)
        story.append(Spacer(1, 8))

    def add_img(img_path: Optional[str], width_cm: float = 16.5, caption: Optional[str] = None) -> None:
        if not img_path or not Path(img_path).is_file():
            return
        from PIL import Image as PILImage
        with PILImage.open(img_path) as im:
            w, h = im.size
        target_w = width_cm * cm
        target_h = target_w * (h / max(w, 1))
        if target_h > 11.5 * cm:
            target_h = 11.5 * cm
            target_w = target_h * (w / max(h, 1))
        story.append(Image(img_path, width=target_w, height=target_h))
        if caption:
            story.append(Paragraph(f"<i>{_rl_text(caption)}</i>", ParagraphStyle("Cap", parent=st_sub, fontSize=8.5, spaceAfter=8)))
        else:
            story.append(Spacer(1, 6))

    story.append(Paragraph("Egyptian Franco-to-Arabic transliteration", st_title))
    story.append(Paragraph("Cairo University · Computer Engineering · Natural Language Processing · Fall 2026", st_sub))
    add_h1(1, "Research question and evaluation contract")
    add_p("Given a Franco document, generate the same spoken words in Egyptian Arabic script. English loanwords retain their pronunciation. The course PDF gives four examples, requires a student-created development split, at least three feature representations and two trained models, and prohibits external datasets. Its competition metric is CER. Our scoring convention counts every Unicode code point including punctuation, spaces and newlines. The hidden grader implementation is unavailable.")
    add_table(["Source", "Expected output", "Origin"], [
        ["ana 3ayz aroo7 el gam3a", "أنا عايز أروح الجامعة", "Course example"],
        ["momken tesa3edny?", "ممكن تساعدني؟", "Course example"],
        ["ana 3andy meeting", "أنا عندي ميتينج", "Project pronunciation probe"],
        ["good morning", "جود مورنينج", "Project pronunciation probe"]], [5.6*cm,5.6*cm,5.3*cm])
    add_eq("CER = Σ character edits / Σ reference characters.   WER = Σ word edits / Σ reference words.")
    add_eq("Exact match = number of identical document pairs / number of documents.")
    add_p("Levenshtein distance uses unit insertions, deletions and substitutions. One error in documents of length 1 and 99 gives 1% corpus CER if the longer document is exact. An output with many insertions can exceed 100% CER. WER tokenizes on whitespace. The target is below 6% CER, with 4% as a stretch target.")
    add_h1(2, "Corpus, grouping and cleaning")
    add_img(pipe_img, caption="Source groups are reserved before fitting. Current labeled evaluation panels retain accepted cleaned segments.")
    add_p("The original CSV contains quoted multiline ID, Franco and Egyptian fields. Documents can contain shifted paragraphs, untranslated Latin acronyms, genuine numbers and Arabizi digits in the same line. A source-only document hash freezes the panels before fitting any learned component. Exact keys, consonant-family keys, and bounded word-deletion signatures detect overlap at document, line and segment level. These heuristics cannot certify independence against every possible rewrite.")
    if cleaning:
        raw = cleaning["raw_corpus_audit"]
        stages = cleaning["staging_counts"]
        add_table(["Snapshot statistic", "Count"], [
            ["Raw documents supplied to this cleaning run", str(raw["total_raw_documents"])],
            ["Training documents processed after sampling", str(stages.get("train_docs_processed",0))],
            ["Aligned segments staged", str(stages.get("staged_segments",0))],
            *[[k.title(), str(v)] for k,v in cleaning["tier_counts"].items()],
            ["Retained repairs", str(cleaning["exported_counts"].get("repaired_retained",0))],
            ["Statistical training seeds", str(cleaning["statistical_phonetics_summary"]["trained_pairs"])],
        ],[12*cm,4.5*cm])
        for k,path in clean_charts.items():
            add_img(path, width_cm=14, caption=k.replace("_"," "))
    else:
        add_p("Cleaning statistics are pending the attachment of a versioned snapshot.")
    add_p("Line and sentence alignment uses a monotonic dynamic program with skips. The word aligner allows splits, joins and gaps. A second alignment assigns Arabic emissions, including empty emissions, to source units such as sh and 3'. The alignments use fixed linguistic costs. Context and unigram counts estimated on training seeds are smoothed and used to score new pairs.")
    add_eq("D(i,j) = min over allowed moves (a,b) of D(i−a,j−b) + cost(source span, target span).")
    add_eq("Estimated P(emission | unit) = (count + α) / (total + α × number of outcomes).")
    add_p("The quality score combines rule alignment (0.36), aligned coverage (0.18), reverse n-gram similarity (0.16), held-fold prediction (0.15), consonant skeleton (0.10) and target trigram support (0.05), followed by penalties. Thresholds of 0.88, 0.72 and 0.55 assign Gold, Silver and Bronze. These are heuristic scores. Rare spellings and locally paraphrased labels require human inspection. The default disables lexical repair following an ambiguous training-corpus repair. The repair switch requires independent document-fold votes, phonetic agreement and rescoring.")
    add_h1(3, "Model designs and mathematical assumptions")
    add_table(["Kaggle notebook", "Phonetic embeddings and emission prior", "Convolution bank"],
              [["03  Character", "Off", "Off"], ["04  Character + phonetic (archive)", "On", "Off"],
               ["05  Character + CNN", "Off", "On"], ["06  Character + phonetic + CNN", "On", "On"]],
              [6.6*cm,6.2*cm,3.7*cm])
    add_p("These independent notebooks call the same training and scoring code. Match their mode, training variant, seed, accelerator count and cleaned snapshot. The CPU baselines run in 01. The local matched study shortlisted 05, 06 and 03 for Kaggle. Archived 04 remains independently runnable for replication. Notebook 08 selects the architecture for 07 by measured full-panel validation CER, then compares the optimized challenger with all original runs.")
    add_img(arch_img, caption="Neural model families share source-only inference and a common evaluation protocol.")
    add_p("The fixed rule baseline applies ordered multigraph rules and a small Egyptian lexicon. The statistical baseline reuses frozen training word priors and context-dependent unit emissions, backing off to the fixed rules when evidence is missing. Its additional inference cost is small. Its word decisions have limited sentence context.")
    add_p("The bidirectional LSTM encodes the source in both directions. The decoder consumes the previous target character and attention vector. Bahdanau attention scores encoder states against the decoder state, then computes a weighted context. Padding is excluded before softmax. Recurrence models order explicitly and limits parallel training.")
    add_eq("a(t,j) = softmax_j [vᵀ tanh(Ws·h(j) + Wt·s(t))],    context(t) = Σ a(t,j) h(j).")
    add_p("The character Transformer uses source and target embeddings, rotary self-attention, sinusoidal positions, pre-normalization, gated SwiGLU feed-forward blocks and a tied output projection. Masked self-attention sees only the target prefix. Cross-attention sees non-padding source positions. A trainable soft diagonal bias favors roughly monotonic alignments without forcing a single alignment.")
    add_eq("Attention(Q,K,V) = softmax(QKᵀ / √d + padding mask + position bias) V.")
    add_p("The CNN variant uses parallel kernels of widths 2–5 for local patterns. The phonetic variant embeds character type, digit context, word boundary and digraph role. Its training-only emission table supplies an expected Arabic embedding for a known source unit. All lookup keys at inference come from the Franco input. The hybrid combines these features through residual sigmoid gates. Character-derived word pooling and BPE are optional research controls. Vocabulary fragmentation on unseen Franco spellings motivates the character default.")
    add_eq("Phonetic prior(u) = Σ P(e | u) × mean target embedding(e). Empty emissions contribute zero.")
    add_h1(4, "Optimization, decoding and compute")
    add_p("Training uses shifted target characters, AdamW, warmup and cosine decay, gradient clipping and length-bucketed batches. Optional confidence weights scale valid tokens. Distributed ranks sum valid-token weight before gradient normalization. Validation ranks receive disjoint documents and sum integer edit counts. On supported GPUs the trainer uses mixed precision. P100 uses FP32. The local audit exercised CPU, two Gloo processes and a single GTX 1650. A dual-T4 NCCL run remains pending.")
    add_eq("Token loss = Σ w(i) CE(y(i,t), logits(i,t)) / Σ valid-token weights.")
    add_p("An auxiliary CTC head learns a monotonic encoder path by summing probabilities of label paths whose repeat-and-blank collapse equals the target. The alignment pilot compares its greedy collapsed path against the autoregressive decoder on the same selected checkpoint. Beam search keeps high-scoring prefixes, applies a length penalty and may rerank by phonetic consistency. Repetition guards and maximum lengths can truncate genuine repetitions. Training-loss curves and teacher-forced validation loss describe optimization; checkpoint selection uses decoded CER.")
    add_p("The optimized challenger can fine-tune on Gold, compare a top-checkpoint weight average, and search decoding parameters on validation. Rank-zero checkpoints include optimizer, scheduler, scaler, per-rank RNG, epoch, batch cursor and EMA weights. Kaggle users must persist output versions before relying on cross-session recovery.")
    add_h1(5, "Observed validation results")
    if local_panel_metrics:
        scores = json.loads(Path(local_panel_metrics).read_text(encoding="utf-8"))
        add_p("Three fixed Character + CNN checkpoints were evaluated on 114 cleaned validation documents. Cleaning retained 1,534 of 2,240 validation segments. The held-out test panel contains 115 documents. Full Kaggle performance is pending.")
        entries = [("Optimized", "optimized"), ("Original training cleaner", "original_training"), ("Fast training cleaner", "fast_training")]
        add_table(["Checkpoint", "Character edits", "Reference characters", "CER", "WER"],
                  [[label, str(r["char_edits"]), str(r["ref_chars"]), _fmt_pct(r["CER"]), _fmt_pct(r["WER"])]
                   for label,key in entries for r in [scores[key+"_cleaned_all_splits"]]], [5*cm,3*cm,3.5*cm,2.5*cm,2.5*cm])
        add_p("The optimized checkpoint scored 21.75% before evaluation cleaning. Changes in the retained examples and reference lengths explain the difference with fixed model weights.")
    elif leaderboard:
        add_p(f"Dataset {comp['canonical_dataset_fingerprint']}. The table ranks {len(leaderboard)} compatible runs. Complete frozen validation panel: {best_model['full_panel']}. Full-course model training and official hidden-test scoring are pending unless separately recorded.")
        add_table(["Experiment", "Rows trained", "CER", "WER", "Exact", "Trainable parameters"], [
            [r["experiment_id"], str(r["training_rows"]), _fmt_pct(r["val_cer"]), _fmt_pct(r["val_wer"]),
             _fmt_pct(r["val_exact_match"]), f"{r['trainable_params']:,}"] for r in leaderboard],
            [5.3*cm,2.1*cm,2*cm,2*cm,2*cm,3.1*cm])
        add_table(["Experiment", "Train (s)", "Inference (chars/s)", "Peak GPU allocation (MiB)"],
                  [[r["experiment_id"],str(round(r["training_time_seconds"],1)),str(r["inference_chars_per_second"]),str(r["peak_gpu_memory_mb"])] for r in leaderboard],
                  [6*cm,3*cm,3.5*cm,4*cm])
        uncertainty = [r for r in leaderboard if "cer_difference_to_leader" in r]
        if uncertainty:
            add_h2("Paired uncertainty on the validation documents")
            add_p("Each row compares a model to the selected leader. Differences and percentile limits use percentage points and 2,000 paired document resamples. They condition on the fitted checkpoints and selection panel.")
            add_table(["Model", "CER difference", "95% interval"],
                      [[r["experiment_id"], f"{100*r['cer_difference_to_leader']['difference']:+.2f}",
                        f"{100*r['cer_difference_to_leader']['ci_low']:+.2f} to {100*r['cer_difference_to_leader']['ci_high']:+.2f}"]
                       for r in uncertainty], [8*cm,4*cm,4.5*cm])
        for key,path in comp_charts.items():
            add_img(path, width_cm=15, caption=key.replace("_"," "))
        for r in leaderboard:
            trials = r.get("decoding_trials",[])
            if len(trials)>1:
                add_h2(r["experiment_id"] + " decoding trials")
                add_table(["Decoder", "Beam", "Length exponent", "Phonetic weight", "Validation CER"],
                          [[t.get("strategy","autoregressive"),str(t["beam_size"]),str(t["length_penalty"]),str(t["phonetic_rerank_weight"]),_fmt_pct(t["val_cer"])] for t in trials],
                          [5*cm,2*cm,3*cm,3*cm,3.5*cm])
    else:
        add_p("No compatible experiment results were supplied. Model ranking, validation metrics and held-out performance are pending.")
    add_h1(6, "Ablations and error analysis")
    fac=(comp or {}).get("transformer_factorial_comparison",{})
    for v in fac.get("variants",[]):
        delta=v.get("delta_vs_char_tf")
        add_p(v["variant"] + " — " + (_fmt_pct(v.get("val_cer"))) + (f", difference from character control {100*delta:+.2f} percentage points." if delta is not None else ". Matched comparison pending."))
    cleaning_delta=((comp or {}).get("highlights") or {}).get("cleaning_cer_delta")
    add_p("Matched advanced versus basic training CER difference: " + ("Pending." if cleaning_delta is None else f"{100*cleaning_delta:+.2f} percentage points."))
    for ex in (comp or {}).get("side_by_side_predictions",[])[:3]:
        rows=[["Franco",ex["source"][:80]],["Reference",ex["reference"][:80]]]
        rows.extend([name,txt[:80]] for name,txt in ex["predictions"].items())
        add_table(["Document "+str(ex["ID"]), "First 80 characters"],rows,[5*cm,11.5*cm])
    if best_model:
        add_p("Lowest measured validation CER belongs to " + best_model["experiment_id"] + ". Its exact-match and word scores describe whole documents. Model selection remains provisional until the planned training budgets are completed.")
        for name,value in best_model.get("edit_categories",{}).items():
            add_p(f"{name.replace('_',' ')}: {value} edits.")
        add_p("Diagnostic categories overlap. They describe spelling differences, and cannot independently establish whether a semantic or dialectal change occurred. Inspect the saved source, prediction and reference together.")
        add_p("Locked internal test CER: " + _fmt_pct(best_model.get("test_cer")) + ".")
    add_h1(7, "Historical evidence, limitations and next experiments")
    if hist:
        for track in hist.get("historical_tracks",[]):
            add_h2(track["track_id"])
            add_p(track["description"])
            add_table(["Recorded system", "Validation CER", "Internal test CER"],
                      [[m["name"],_fmt_pct(m.get("val_cer")),_fmt_pct(m.get("test_cer"))] for m in track["models"]],
                      [9.5*cm,3.5*cm,3.5*cm])
    add_p("Historical figures are transcribed from the preserved results ledger. The original predictions and weights for those runs are unavailable in this checkout. Selected Franco-only or mixed-language slices cannot be compared to whole-document CER.")
    add_p("Inspect disagreements across Gold and Silver, English loanwords and missing or extra words. Increase the training budget on the same frozen panels. Compare character and phonetic controls at equal compute. Check paired document uncertainty and multiple seeds before attributing a gain to cleaning, feature fusion or decoding. Hidden-test labels remain outside selection.")
    doc = SimpleDocTemplate(
        str(out_pdf),
        pagesize=A4,
        leftMargin=1.9 * cm,
        rightMargin=1.9 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
        title="Franco-to-Arabic Phonetic Transliteration — Complete Project Report",
        author="Cairo University NLP Project Team",
    )

    def _page_footer(canvas, doc_obj) -> None:
        canvas.saveState()
        canvas.setFont(font_reg, 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(1.9 * cm, 1.1 * cm, "Franco-to-Arabic Phonetic Transliteration — Academic Report")
        canvas.drawRightString(A4[0] - 1.9 * cm, 1.1 * cm, f"Page {doc_obj.page}")
        canvas.restoreState()

    doc.build(story, onFirstPage=_page_footer, onLaterPages=_page_footer)
    return out_pdf
