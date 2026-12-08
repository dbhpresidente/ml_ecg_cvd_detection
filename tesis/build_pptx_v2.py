"""
build_pptx_v2.py — Comité Tutorial 7mo Semestre
Replicates original Google Slides style + embeds real generated figures.
Run: python build_pptx_v2.py
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import os

# ── Paths ───────────────────────────────────────────────────────────────────
ROOT   = r"F:\dbh\repos\ml_ecg_cvd_detection"
FIGS   = os.path.join(ROOT, "paper", "figures")
IMG    = os.path.join(ROOT, "tesis", "img")

def fig(name): return os.path.join(FIGS, name)
def img(name): return os.path.join(IMG,  name)

# ── Palette ─────────────────────────────────────────────────────────────────
NAVY    = RGBColor(0x1A, 0x3A, 0x5C)
NAVY2   = RGBColor(0x0D, 0x20, 0x36)
GOLD    = RGBColor(0xD4, 0xA0, 0x17)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
LGRAY   = RGBColor(0xF5, 0xF7, 0xFA)
TBLALT  = RGBColor(0xE8, 0xF0, 0xF8)
GREEN   = RGBColor(0x27, 0x7A, 0x4A)
AMBER   = RGBColor(0xD4, 0x7A, 0x00)
LTNAVY  = RGBColor(0x2D, 0x5F, 0x8A)
MIDBLUE = RGBColor(0x4A, 0x90, 0xD9)
DTEXT   = RGBColor(0x1A, 0x2A, 0x3A)
LGRAYB  = RGBColor(0xDC, 0xE9, 0xF5)
RED2    = RGBColor(0xC0, 0x39, 0x2B)

W, H = Inches(10), Inches(5.625)
SEMESTER = "7mo Semestre"


# ── Low-level helpers ────────────────────────────────────────────────────────
def new_prs():
    prs = Presentation()
    prs.slide_width  = W
    prs.slide_height = H
    return prs

def blank(prs):
    return prs.slides.add_slide(prs.slide_layouts[6])

def rect(slide, x, y, w, h, fill, border_color=None, border_w=0):
    shp = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill
    if border_color:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_w)
    else:
        shp.line.fill.background()
    return shp

def txt(slide, text, x, y, w, h, size=13, bold=False, color=DTEXT,
        align=PP_ALIGN.LEFT, italic=False):
    txb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    txb.word_wrap = True
    tf = txb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size  = Pt(size)
    run.font.bold  = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return txb

def add_image(slide, path, x, y, w, h):
    if os.path.exists(path):
        slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
    else:
        # Placeholder if file missing
        rect(slide, x, y, w, h, LGRAY, MIDBLUE, 1)
        txt(slide, f"[Fig: {os.path.basename(path)}]",
            x+0.1, y+h/2-0.15, w-0.2, 0.3, size=9, color=LTNAVY, align=PP_ALIGN.CENTER)


# ── Standard header (matches original slide style) ───────────────────────────
def header(slide, title_text, section="", slide_num=None, dark=False):
    """
    Navy header bar with gold accent strip.
    Section + semester label on the right.
    """
    bg = NAVY if not dark else NAVY2
    rect(slide, 0, 0, 10, 0.62, bg)
    rect(slide, 0, 0, 0.14, 0.62, GOLD)   # gold accent
    # Title
    txt(slide, title_text, 0.26, 0.05, 7.60, 0.52,
        size=20, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    # Semester + section right
    label = f"{SEMESTER}  ·  {section}" if section else SEMESTER
    if slide_num:
        label += f"  |  {slide_num}"
    txt(slide, label, 7.90, 0.08, 1.95, 0.46,
        size=9, bold=False, color=RGBColor(0xAA, 0xC8, 0xE8),
        align=PP_ALIGN.RIGHT)
    footer_bar(slide, slide_num)

def footer_bar(slide, num=None):
    rect(slide, 0, 5.30, 10, 0.325, NAVY2)
    txt(slide, "CICATA Legaria — IPN  |  Doctorado en Tecnología Avanzada  |  Daniel Barrera Hernández",
        0.15, 5.33, 8.6, 0.26, size=8.5, color=RGBColor(0xAA, 0xC8, 0xE8))
    if num:
        txt(slide, str(num), 9.5, 5.33, 0.4, 0.26,
            size=9, bold=True, color=GOLD, align=PP_ALIGN.RIGHT)


# ── Table helpers ────────────────────────────────────────────────────────────
def tbl_hdr(cells, texts, bg=NAVY, fg=WHITE, size=10):
    for cell, t in zip(cells, texts):
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = t; r.font.bold = True
        r.font.size = Pt(size); r.font.color.rgb = fg

def tbl_row(cells, texts, bg=WHITE, fg=DTEXT, size=9.5,
            highlight_col=None, hl_color=NAVY, hl_fg=WHITE):
    for i, (cell, t) in enumerate(zip(cells, texts)):
        is_hl = (highlight_col is not None and i == highlight_col)
        cell.fill.solid()
        cell.fill.fore_color.rgb = hl_color if is_hl else bg
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run()
        r.text = t
        r.font.size = Pt(size)
        r.font.bold = is_hl
        r.font.color.rgb = hl_fg if is_hl else fg

def info_box(slide, x, y, w, h, title, body, accent=NAVY, tbg=TBLALT):
    rect(slide, x, y, w, h, tbg)
    rect(slide, x, y, 0.08, h, accent)
    txt(slide, title, x+0.18, y+0.06, w-0.26, 0.28, size=10.5, bold=True, color=NAVY)
    txt(slide, body,  x+0.18, y+0.36, w-0.26, h-0.44, size=10, color=DTEXT)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 1 — Title
# ════════════════════════════════════════════════════════════════════════════
def slide1(prs):
    sl = blank(prs)
    sl.background.fill.solid()
    sl.background.fill.fore_color.rgb = NAVY
    # top gold strip
    rect(sl, 0, 0, 10, 0.20, GOLD)
    rect(sl, 0, 0.20, 10, 0.06, LTNAVY)
    # ECG-like decorative dashes
    for i in range(50):
        x = 0.2 * i
        rect(sl, x, 0.21, 0.12, 0.04, RGBColor(0x2D, 0x6F, 0xAA) if i%3!=0 else GOLD)
    # Main title
    txt(sl, "Pre-diagnóstico Cardiovascular con IA:",
        0.5, 0.42, 9.0, 0.72, size=28, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    txt(sl, "Ensamble Heterogéneo sobre ECG y Clasificador Web de 6 Derivaciones",
        0.5, 1.10, 9.0, 0.60, size=19, color=GOLD, align=PP_ALIGN.CENTER)
    # Separator
    rect(sl, 2.5, 1.84, 5.0, 0.04, GOLD)
    txt(sl, "Comité Tutorial — Reporte de Avance",
        0.5, 1.98, 9.0, 0.44, size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    # Author block
    for i, (t, sz, b) in enumerate([
        ("Daniel Barrera Hernández",  16, True),
        ("CICATA Legaria — IPN  |  Doctorado en Tecnología Avanzada", 12, False),
        ("7mo Semestre", 14, True),
        ("Directores: Dr. Ricardo García Salcedo  |  Dr. Isidro Gomez Vargas", 11, False),
    ]):
        txt(sl, t, 0.5, 2.60+i*0.48, 9.0, 0.44, size=sz, bold=b,
            color=WHITE if i!=2 else GOLD, align=PP_ALIGN.CENTER)
    rect(sl, 0, 5.30, 10, 0.325, NAVY2)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 2 — Agenda
# ════════════════════════════════════════════════════════════════════════════
def slide2(prs):
    sl = blank(prs)
    header(sl, "Contenido", "Agenda", 2)
    items = [
        ("1",  "Contexto y Problemática"),
        ("2",  "Visión General — Dos Líneas Complementarias"),
        ("3",  "Track A: Clasificador 2D sobre Imágenes ECG (Kardia)"),
        ("4",  "Track B: Benchmark 1D sobre PTB-XL (Señales)"),
        ("5",  "Resultados Comparativos vs. Estado del Arte"),
        ("6",  "Interpretabilidad Clínica"),
        ("7",  "Prueba de Concepto: Clasificador Web"),
        ("8",  "Estado de Tesis y Artículo JBHI"),
        ("9",  "Próximos Pasos"),
        ("10", "Conclusiones"),
    ]
    left, right = items[:5], items[5:]
    for col, group in [(0, left), (1, right)]:
        xo = 0.3 + col*4.9
        for i, (num, item) in enumerate(group):
            y = 0.75 + i*0.86
            rect(sl, xo, y, 4.55, 0.74, TBLALT if i%2==0 else WHITE,
                 LGRAYB, 0.5)
            rect(sl, xo, y, 0.44, 0.74, NAVY)
            txt(sl, num, xo, y+0.14, 0.44, 0.44, size=16, bold=True,
                color=GOLD, align=PP_ALIGN.CENTER)
            txt(sl, item, xo+0.52, y+0.18, 3.90, 0.50, size=12, color=DTEXT)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 3 — Context
# ════════════════════════════════════════════════════════════════════════════
def slide3(prs):
    sl = blank(prs)
    header(sl, "Contexto: Enfermedades Cardiovasculares como Prioridad Global",
           "Contexto", 3)
    # stat cards
    for i, (num, lab, src) in enumerate([
        ("17.9M", "muertes/año\n(32% global)", "WHO"),
        (">200K", "muertes México\n2022", "INEGI"),
        ("50%",  "reducción con\ndiagnóstico temprano", ""),
    ]):
        x = 0.25 + i*3.26
        rect(sl, x, 0.72, 3.10, 1.60, NAVY)
        txt(sl, num, x, 0.80, 3.10, 0.65, size=32, bold=True,
            color=GOLD, align=PP_ALIGN.CENTER)
        txt(sl, lab, x, 1.42, 3.10, 0.60, size=11.5,
            color=WHITE, align=PP_ALIGN.CENTER)
        if src:
            txt(sl, "— " + src, x, 1.98, 3.10, 0.26, size=9,
                color=RGBColor(0xAA,0xCC,0xEE), align=PP_ALIGN.CENTER)
    # bullets
    txb = sl.shapes.add_textbox(Inches(0.3), Inches(2.48), Inches(9.4), Inches(2.68))
    txb.word_wrap = True
    tf = txb.text_frame; tf.word_wrap = True
    for i, b in enumerate([
        "El ECG es el método de screening más económico y no invasivo para cardiopatías",
        "Su interpretación correcta requiere cardiólogo especializado — recurso escaso en regiones rurales",
        "Dispositivos como Kardia 6-lead democratizan la captura → se requiere IA para interpretar a tiempo",
        "La IA como apoyo diagnóstico puede reducir tiempos de atención y ampliar cobertura en zonas rurales",
    ]):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(4); p.space_after = Pt(4)
        r = p.add_run()
        r.text = "▸  " + b
        r.font.size = Pt(12.5); r.font.color.rgb = DTEXT


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 4 — Research Question & Objectives
# ════════════════════════════════════════════════════════════════════════════
def slide4(prs):
    sl = blank(prs)
    header(sl, "Pregunta de Investigación, Hipótesis y Objetivos",
           "Metodología", 4)
    # Research question
    rect(sl, 0.3, 0.72, 9.4, 1.08, TBLALT)
    rect(sl, 0.3, 0.72, 0.10, 1.08, GOLD)
    txt(sl, "Pregunta de Investigación:", 0.52, 0.76, 9.0, 0.28,
        size=11, bold=True, color=NAVY)
    txt(sl,
        "¿Es posible construir un sistema de clasificación multi-etiqueta de ECG, basado en el ajuste "
        "fino eficiente de modelos de fundación y en el ensamble heterogéneo de redes convolucionales, "
        "que alcance o supere el rendimiento del estado del arte en PTB-XL, y desplegarlo como herramienta clínica accesible?",
        0.52, 1.02, 9.0, 0.72, size=11.5, color=DTEXT)
    # Hypothesis
    rect(sl, 0.3, 1.90, 9.4, 0.46, RGBColor(0xFF,0xF8,0xE6))
    rect(sl, 0.3, 1.90, 0.10, 0.46, AMBER)
    txt(sl, "Hipótesis:  Ensamble heterogéneo ECGFounder-LoRA + XResNet1D ≥ AUC 0.920 en PTB-XL  "
        "✓  VERIFICADA (test AUC = 0.9243)",
        0.52, 1.96, 9.0, 0.34, size=11.5, bold=True, color=RGBColor(0x7A,0x40,0x00))
    # Objectives
    txt(sl, "Objetivos Específicos:", 0.3, 2.46, 9.4, 0.28,
        size=11, bold=True, color=NAVY)
    left_obj = [
        "✅  PTB-XL benchmark con arquitecturas CNN 1D (XResNet1D-50/101)",
        "✅  Fine-tuning eficiente de modelo de fundación (ECGFounder + LoRA)",
        "✅  Ensamble heterogéneo ponderado (3 modelos)",
        "✅  Fusión características clínicas PTB-XL+ (HYP)",
    ]
    right_obj = [
        "✅  Clasificador 2D sobre imágenes ECG (Kardia)",
        "✅  Despliegue web (Docker + FastAPI + React)",
        "✅  Interpretabilidad clínica (Grad-CAM + Gradient×Input)",
    ]
    for i, o in enumerate(left_obj):
        txt(sl, o, 0.35, 2.80+i*0.47, 4.55, 0.42, size=11, color=DTEXT)
    for i, o in enumerate(right_obj):
        txt(sl, o, 5.05, 2.80+i*0.47, 4.80, 0.42, size=11, color=DTEXT)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 5 — Two Tracks Overview
# ════════════════════════════════════════════════════════════════════════════
def slide5(prs):
    sl = blank(prs)
    header(sl, "Visión General: Dos Líneas Complementarias",
           "Metodología", 5)
    # Track A
    rect(sl, 0.25, 0.72, 4.52, 4.44, LGRAY, LGRAYB, 0.5)
    rect(sl, 0.25, 0.72, 4.52, 0.40, MIDBLUE)
    txt(sl, "TRACK A — Clasificador 2D (Kardia)", 0.36, 0.76, 4.30, 0.30,
        size=11, bold=True, color=WHITE)
    for i, (k, v) in enumerate([
        ("Input:",   "PDF Kardia 6-lead → 6 PNGs de derivaciones"),
        ("Modelo:",  "ConvNeXt-Tiny + Attention Pooling (Gated MIL)"),
        ("Tarea:",   "Clasificación binaria — normal / patología"),
        ("Test AUC:","0.9356  |  Recall = 0.930"),
        ("Estado:",  "✅ DESPLEGADO (Docker Compose)"),
    ]):
        txt(sl, k, 0.40, 1.22+i*0.60, 1.00, 0.46,
            size=10.5, bold=True, color=NAVY)
        txt(sl, v, 1.44, 1.22+i*0.60, 3.20, 0.46,
            size=10.5, color=DTEXT)
    # Arrow
    txt(sl, "→", 4.77, 2.52, 0.46, 0.60, size=24, bold=True,
        color=GOLD, align=PP_ALIGN.CENTER)
    # Track B
    rect(sl, 5.23, 0.72, 4.52, 4.44, LGRAY, LGRAYB, 0.5)
    rect(sl, 5.23, 0.72, 4.52, 0.40, NAVY)
    txt(sl, "TRACK B — Benchmark 1D (Tesis Principal)", 5.34, 0.76, 4.30, 0.30,
        size=11, bold=True, color=WHITE)
    for i, (k, v) in enumerate([
        ("Input:",   "Señales ECG 12 derivaciones (PTB-XL)"),
        ("Modelo:",  "XResNet1D-50/101 + ECGFounder-LoRA"),
        ("Tarea:",   "Multi-etiqueta — 5 superclases (NORM/MI/STTC/CD/HYP)"),
        ("Test AUC:","0.9243  ≈  S4D-ECG ref (0.9244)"),
        ("Estado:",  "✅ TODOS LOS TARGETS ALCANZADOS"),
    ]):
        txt(sl, k, 5.38, 1.22+i*0.60, 1.00, 0.46,
            size=10.5, bold=True, color=NAVY)
        txt(sl, v, 6.42, 1.22+i*0.60, 3.20, 0.46,
            size=10.5, color=DTEXT)
    # Bottom convergence
    rect(sl, 0.25, 5.22, 9.50, 0.00, NAVY)
    rect(sl, 0.25, 5.00, 9.50, 0.22, NAVY)
    txt(sl,
        "Interpretabilidad Clínica  |  Artículo JBHI  |  Tesis Doctoral  |  Validación Clínica",
        0.3, 5.03, 9.4, 0.18, size=9.5, bold=True, color=GOLD, align=PP_ALIGN.CENTER)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 6 — Track A Architecture
# ════════════════════════════════════════════════════════════════════════════
def slide6(prs):
    sl = blank(prs)
    header(sl, "Track A: Arquitectura — ConvNeXt-Tiny + Gated MIL Attention",
           "Track A", 6)
    # Pipeline flow
    flow = [
        ("PDF\nKardia",   MIDBLUE), ("6 PNGs\n(I–aVF)", MIDBLUE),
        ("6×ConvNeXt\nencoders",  NAVY),
        ("Attention\nPooling\n(Gated MIL)", NAVY),
        ("FC Head",        LTNAVY), ("Predicción\nBinaria", GREEN),
    ]
    xs = [0.08, 1.38, 2.78, 4.56, 6.44, 7.80]
    ws = [1.18, 1.26, 1.62, 1.72, 1.20, 1.46]
    for i, ((label, col), x, w) in enumerate(zip(flow, xs, ws)):
        rect(sl, x, 0.72, w, 1.00, col)
        txt(sl, label, x, 0.75, w, 0.95, size=9.5, bold=True,
            color=WHITE, align=PP_ALIGN.CENTER)
        if i < len(flow)-1:
            txt(sl, "→", x+w, 0.98, 0.14, 0.52, size=14, bold=True,
                color=GOLD, align=PP_ALIGN.CENTER)
    # Design decisions (2×2)
    decisions = [
        ("ConvNeXt-Tiny  (28.4M params)",
         "Kernels 7×7 capturan morfología QRS/ST. "
         "BHF ECG Challenge 2025: 1er lugar (AUROC 0.9677)."),
        ("Gated MIL Attention Pooling",
         "Aprende qué derivación es diagnósticamente relevante por muestra. "
         "+8.21% Recall vs. concatenación (VizECGNet, ICIP 2024)."),
        ("Asymmetric Loss  (γ+=0, γ-=2)",
         "Penaliza más los falsos negativos (patología no detectada). "
         "Umbral 0.300 < 0.50 refleja prioridad de screening."),
        ("Dataset  3,998 ECGs",
         "2,000 normal + 1,998 patología generados desde PTB-XL "
         "como PDFs estilo médico (25 mm/s, 7.5 s, 6 derivaciones)."),
    ]
    for i, (title, body) in enumerate(decisions):
        x = 0.25 + (i%2)*4.88
        y = 1.90 + (i//2)*1.56
        info_box(sl, x, y, 4.60, 1.44, title, body,
                 accent=GOLD if i%2==0 else MIDBLUE, tbg=LGRAY)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 7 — Track A Results
# ════════════════════════════════════════════════════════════════════════════
def slide7(prs):
    sl = blank(prs)
    header(sl, "Track A: Resultados — Mejor Modelo v6.6.0",
           "Track A", 7)
    # Metrics table
    metrics = [
        ("AUC validación",     "0.9234"),
        ("AUC test",           "0.9356  ★"),
        ("Recall @ th=0.300",  "0.930"),
        ("Threshold óptimo",   "0.300"),
        ("Parámetros totales", "28.4 M"),
        ("Freeze epochs",      "3"),
    ]
    tbl = sl.shapes.add_table(len(metrics)+1, 2,
        Inches(0.3), Inches(0.72),
        Inches(3.65), Inches(3.70)).table
    tbl.columns[0].width = Inches(2.40)
    tbl.columns[1].width = Inches(1.25)
    tbl_hdr(tbl.rows[0].cells, ["Métrica", "Valor"])
    for i, (m, v) in enumerate(metrics):
        is_test = "test" in m.lower()
        bg = RGBColor(0xE8,0xF8,0xEC) if is_test else (TBLALT if i%2==0 else WHITE)
        tbl_row(tbl.rows[i+1].cells, [m, v], bg=bg,
                highlight_col=1 if is_test else None,
                hl_color=GREEN, hl_fg=WHITE)
    # Evolution box
    rect(sl, 0.3, 4.52, 3.65, 0.60, RGBColor(0xE6,0xF4,0xEA))
    rect(sl, 0.3, 4.52, 0.10, 0.60, GREEN)
    txt(sl, "✅  Recall = 0.930 satisface el criterio clínico (≥ 0.90) "
        "para herramienta de screening.",
        0.52, 4.56, 3.3, 0.50, size=10, color=RGBColor(0x0D,0x50,0x28))
    # Versión evolution — right panel
    rect(sl, 4.15, 0.72, 5.60, 4.44, LGRAY, LGRAYB, 0.5)
    rect(sl, 4.15, 0.72, 5.60, 0.36, LTNAVY)
    txt(sl, "Evolución de versiones", 4.25, 0.76, 5.40, 0.26,
        size=11, bold=True, color=WHITE)
    evo = [
        ("v1–v3", "Concatenación simple",         "AUC ~ 0.85"),
        ("v4",    "MIL Attention Pooling añadido", "+8% Recall"),
        ("v5",    "ASL + WeightedRandomSampler",   "+3% AUC"),
        ("v6.0",  "backbone_lr_factor = 0.10",     "AUC 0.91+"),
        ("v6.6.0 ★", "seed=123, freeze=3 épocas",
         "val=0.9234 / test=0.9356"),
    ]
    for i, (ver, chg, res) in enumerate(evo):
        y = 1.18 + i*0.62
        bold = "★" in ver
        col  = NAVY if bold else DTEXT
        txt(sl, ver, 4.28, y, 1.08, 0.52, size=10.5, bold=bold, color=col)
        txt(sl, chg, 5.42, y, 2.14, 0.52, size=10,   color=DTEXT)
        txt(sl, res, 7.60, y, 2.00, 0.52, size=10.5,
            bold=bold, color=GREEN if bold else DTEXT)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 8 — Track B: PTB-XL  (with super_classes figure)
# ════════════════════════════════════════════════════════════════════════════
def slide8(prs):
    sl = blank(prs)
    header(sl, "Track B: Ensamble Heterogéneo sobre PTB-XL (Señal 1D)",
           "Track B", 8)
    # Banner
    rect(sl, 0.25, 0.72, 9.50, 0.46, NAVY)
    txt(sl, "Dataset: PTB-XL — 21,799 ECGs de 12 derivaciones  |  5 superclases multi-etiqueta  "
        "|  Protocolo benchmark estandarizado (Strodthoff 2021)",
        0.35, 0.78, 9.30, 0.34, size=10.5, bold=True, color=GOLD, align=PP_ALIGN.CENTER)
    # Class distribution image
    add_image(sl, img("super_classes.png"), 0.25, 1.26, 3.70, 2.90)
    # Class label tags on right of image
    classes = [
        ("NORM",  "9,514",  "43.6%", RGBColor(0x27,0x7A,0x4A)),
        ("MI",    "5,469",  "25.1%", RGBColor(0xC0,0x39,0x2B)),
        ("STTC",  "5,235",  "24.0%", RGBColor(0xE6,0x8A,0x00)),
        ("CD",    "4,898",  "22.5%", RGBColor(0x17,0x5F,0x9A)),
        ("HYP",   "2,649",  "12.1%", RGBColor(0x6C,0x35,0x9A)),
    ]
    for i, (name, n, pct, col) in enumerate(classes):
        x = 4.10; y = 1.26 + i*0.58
        rect(sl, x, y, 0.72, 0.50, col)
        txt(sl, name, x, y+0.08, 0.72, 0.30, size=10.5, bold=True,
            color=WHITE, align=PP_ALIGN.CENTER)
        txt(sl, f"{n}  ({pct})", x+0.80, y+0.12, 1.50, 0.26,
            size=10.5, color=DTEXT)
    # Models right column
    rect(sl, 5.90, 1.26, 3.85, 1.56, LGRAY, LGRAYB, 0.5)
    rect(sl, 5.90, 1.26, 3.85, 0.30, NAVY)
    txt(sl, "Tres modelos — Ensamble heterogéneo", 6.00, 1.30, 3.65, 0.22,
        size=10, bold=True, color=WHITE)
    models = [
        ("XResNet1D-50",    "7.5 M",         "CNN 1D — desde cero — OneCycleLR"),
        ("XResNet1D-101",   "15.5 M",        "Mayor profundidad, hierarquía más rica"),
        ("ECGFounder-LoRA", "550K / 21.5M",  "Pre-entrenado 10M+ ECGs — 2.6% params"),
    ]
    for i, (n, p, d) in enumerate(models):
        y = 1.66 + i*0.37
        txt(sl, n,  6.00, y, 1.50, 0.30, size=10, bold=True, color=NAVY)
        txt(sl, p,  7.54, y, 0.90, 0.30, size=9.5, color=MIDBLUE)
        txt(sl, d,  8.48, y, 1.20, 0.30, size=9,   color=DTEXT)
    # Partición + Ensemble
    rect(sl, 5.90, 2.90, 3.85, 1.26, LGRAY, LGRAYB, 0.5)
    rect(sl, 5.90, 2.90, 0.10, 1.26, MIDBLUE)
    for i, t in enumerate([
        ("Partición:", "Pliegues 1–8 / 9 / 10"),
        ("Train:", "17,084  |  Val: 2,146  |  Test: 2,158"),
        ("Métrica:", "AUC macro sobre 5 superclases"),
        ("Ensamble:", "Promedio ponderado  w=(0.40, 0.30, 0.30)"),
    ]):
        txt(sl, t[0], 6.10, 2.96+i*0.28, 0.90, 0.26,
            size=10, bold=True, color=NAVY)
        txt(sl, t[1], 7.04, 2.96+i*0.28, 2.60, 0.26,
            size=10, color=DTEXT)
    # Partición note
    rect(sl, 0.25, 4.26, 9.50, 0.46, TBLALT)
    txt(sl, "Protocolo: sin fuga de datos — ningún paciente aparece en más de un split  "
        "|  Permite comparación directa con todo el benchmark PTB-XL",
        0.35, 4.32, 9.30, 0.34, size=10.5, color=DTEXT, align=PP_ALIGN.CENTER)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 9 — ECGFounder + LoRA  (with ensemble weights surface on right)
# ════════════════════════════════════════════════════════════════════════════
def slide9(prs):
    sl = blank(prs)
    header(sl, "ECGFounder + LoRA: Fine-tuning Eficiente de Modelo de Fundación",
           "Track B", 9)
    # Left — explanation
    rect(sl, 0.25, 0.72, 4.75, 4.44, LGRAY, LGRAYB, 0.5)
    rect(sl, 0.25, 0.72, 0.10, 4.44, NAVY)
    txt(sl, "ECGFounder", 0.50, 0.78, 4.4, 0.30, size=14, bold=True, color=NAVY)
    txt(sl, "21.5M params  |  Pre-entrenado >10M ECGs (PKUDigitalHealth / HuggingFace)\n"
        "Arquitectura: deep residual + Squeeze-and-Excitation (BasicBlocks)",
        0.50, 1.10, 4.5, 0.70, size=10.5, color=DTEXT)
    txt(sl, "Formulación LoRA:", 0.50, 1.90, 4.4, 0.26,
        size=10.5, bold=True, color=NAVY)
    txt(sl, "W  =  W₀  +  B·A",
        0.50, 2.18, 4.4, 0.42, size=18, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    txt(sl, "B ∈ ℝ^(d×r), A ∈ ℝ^(r×k), r=16  |  W₀ frozen — solo B y A se actualizan",
        0.50, 2.60, 4.4, 0.44, size=10.5, color=DTEXT, align=PP_ALIGN.CENTER)
    # Ablation table
    tbl = sl.shapes.add_table(4, 4,
        Inches(0.30), Inches(3.14),
        Inches(4.65), Inches(1.60)).table
    tbl.columns[0].width = Inches(1.60)
    tbl.columns[1].width = Inches(1.10)
    tbl.columns[2].width = Inches(0.90)
    tbl.columns[3].width = Inches(1.05)
    tbl_hdr(tbl.rows[0].cells, ["Versión", "Params", "Val AUC", "Resultado"])
    for i, (ver, par, auc, res, is_best) in enumerate([
        ("LoRA rank=8",    "277K  (1.3%)", "0.9168", "Bueno",                False),
        ("LoRA rank=16 ★", "550K  (2.6%)", "0.9177", "Óptimo",               True),
        ("Full unfreeze",  "13.9M (65%)",  "0.9120", "Catastrophic forg.",   False),
    ]):
        bg = RGBColor(0xE8,0xF8,0xEC) if is_best else (TBLALT if i%2==0 else WHITE)
        tbl_row(tbl.rows[i+1].cells, [ver, par, auc, res], bg=bg,
                highlight_col=0 if is_best else None,
                hl_color=RGBColor(0xD4,0xED,0xDA), hl_fg=NAVY)
    # Right — ensemble weights surface image
    rect(sl, 5.20, 0.72, 4.55, 0.32, LTNAVY)
    txt(sl, "Superficie AUC — búsqueda de pesos del ensamble",
        5.30, 0.76, 4.35, 0.24, size=10, bold=True, color=WHITE)
    add_image(sl, fig("fig_ensemble_weights.png"), 5.20, 1.04, 4.55, 3.50)
    # Caption
    txt(sl, "Óptimo: w_EF=0.40, w_X50=0.30, w_X101=0.30",
        5.20, 4.58, 4.55, 0.26, size=9.5, color=DTEXT, align=PP_ALIGN.CENTER,
        italic=True)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 10 — Ensemble Progression  (table left + fig_model_comparison right)
# ════════════════════════════════════════════════════════════════════════════
def slide10(prs):
    sl = blank(prs)
    header(sl, "Track B: Progresión de Resultados — Ensamble Heterogéneo",
           "Track B", 10)
    rows = [
        ("XResNet1D-50  (baseline)",              "0.9174","0.9104","—",     False),
        ("XResNet1D-101",                          "0.9161","0.9128","—",     False),
        ("ECGFounder-LoRA  (mejor individual)",    "0.9177","0.9176","—",     False),
        ("Ensamble Homogéneo  X50+X101  (60/40)",  "0.9213","0.9164","+0.004",False),
        ("Ensamble Heter.  EF+X50  (50/50)",       "0.9246","0.9225","+0.005 †",False),
        ("Ensamble 3 Modelos  EF+X50+X101  ★",     "0.9261","0.9243","+0.007 †",True),
        ("Stacking + PTB-XL+  (HYP)",              "0.9293","0.9240","HYP: +0.018",False),
    ]
    tbl = sl.shapes.add_table(len(rows)+1, 4,
        Inches(0.25), Inches(0.72),
        Inches(5.40), Inches(3.86)).table
    tbl.columns[0].width = Inches(2.60)
    tbl.columns[1].width = Inches(0.90)
    tbl.columns[2].width = Inches(0.90)
    tbl.columns[3].width = Inches(1.00)
    tbl_hdr(tbl.rows[0].cells,
            ["Configuración", "Val", "Test", "Δ ind."], size=9.5)
    for i, (conf, val, tst, delta, best) in enumerate(rows):
        bg = RGBColor(0xE8,0xF8,0xEC) if best else (TBLALT if i%2==0 else WHITE)
        tbl_row(tbl.rows[i+1].cells, [conf, val, tst, delta], bg=bg,
                highlight_col=2 if best else None,
                hl_color=GREEN, hl_fg=WHITE, size=9)
    # Key finding
    rect(sl, 0.25, 4.68, 5.40, 0.52, RGBColor(0xE8,0xF0,0xF8))
    rect(sl, 0.25, 4.68, 0.10, 0.52, MIDBLUE)
    txt(sl, "Diversidad arquitectónica > número de modelos. "
        "Heterogéneo (EF+X50) supera Homogéneo (X50+X101) en 0.006 AUC con el mismo nº de modelos.",
        0.45, 4.72, 5.0, 0.42, size=9.5, color=DTEXT)
    # Figure right
    rect(sl, 5.80, 0.72, 4.00, 0.32, LTNAVY)
    txt(sl, "AUC validación y prueba — todos los modelos",
        5.90, 0.76, 3.80, 0.24, size=10, bold=True, color=WHITE)
    add_image(sl, fig("fig_model_comparison.png"), 5.80, 1.04, 4.00, 3.60)
    txt(sl, "Línea roja: S4D-ECG ref (0.9244)",
        5.80, 4.68, 4.00, 0.26, size=9, color=DTEXT, align=PP_ALIGN.CENTER, italic=True)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 11 — SOTA  (table left + fig_perclass_auc right)
# ════════════════════════════════════════════════════════════════════════════
def slide11(prs):
    sl = blank(prs)
    header(sl, "Comparación con el Estado del Arte — PTB-XL Benchmark",
           "Resultados", 11)
    rows = [
        ("LR (baseline)",                           "ML clásico",        "0.849", False, False),
        ("XResNet1D-50  (Strodthoff 2021)",          "CNN-1D",            "0.896", False, False),
        ("XResNet1D-101  (Strodthoff 2021)",         "CNN-1D",            "0.902", False, False),
        ("LSTM",                                     "Recurrente",        "0.907", False, False),
        ("Transformer  (Strodthoff 2021)",           "Atención",          "0.912", False, False),
        ("ST-MEM",                                   "Auto-supervisado",  "0.921", False, False),
        ("S4D-ECG  (Mehari & Strodthoff 2024)",      "Estado de estado",  "0.9244",False, True),
        ("Nuestro Ensamble 3 Modelos  ★",            "Heterogéneo",       "0.9243",True,  False),
    ]
    tbl = sl.shapes.add_table(len(rows)+1, 3,
        Inches(0.25), Inches(0.72),
        Inches(5.40), Inches(4.00)).table
    tbl.columns[0].width = Inches(2.90)
    tbl.columns[1].width = Inches(1.30)
    tbl.columns[2].width = Inches(1.20)
    tbl_hdr(tbl.rows[0].cells, ["Modelo", "Tipo", "Test AUC"])
    for i, (model, typ, auc, is_ours, is_ref) in enumerate(rows):
        bg = (RGBColor(0xE8,0xF8,0xEC) if is_ours else
              RGBColor(0xFF,0xF8,0xE6) if is_ref else
              (TBLALT if i%2==0 else WHITE))
        tbl_row(tbl.rows[i+1].cells, [model, typ, auc], bg=bg,
                highlight_col=2 if (is_ours or is_ref) else None,
                hl_color=GREEN if is_ours else AMBER,
                hl_fg=WHITE, size=9)
    txt(sl, "★  Diferencia de 0.0001 AUC respecto a S4D-ECG (el mejor modelo supervisado de referencia).",
        0.25, 4.80, 5.40, 0.30, size=9.5, color=DTEXT, italic=True)
    # Per-class AUC figure
    rect(sl, 5.80, 0.72, 4.00, 0.32, LTNAVY)
    txt(sl, "AUC por clase — comparación detallada",
        5.90, 0.76, 3.80, 0.24, size=10, bold=True, color=WHITE)
    add_image(sl, fig("fig_perclass_auc.png"), 5.80, 1.04, 4.00, 4.08)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 12 — HYP Fusion  (table + fig_hyp_progression right)
# ════════════════════════════════════════════════════════════════════════════
def slide12(prs):
    sl = blank(prs)
    header(sl, "Fusión con Características Clínicas (PTB-XL+): Mejora Dirigida de HYP",
           "Resultados", 12)
    # Problem
    rect(sl, 0.25, 0.72, 5.40, 0.54, RGBColor(0xFD,0xF0,0xF0))
    rect(sl, 0.25, 0.72, 0.10, 0.54, RED2)
    txt(sl, "Problema: HYP es la clase más difícil (AUC 0.8615). "
        "Diagnóstico depende de criterios de voltaje sutiles (Sokolow-Lyon, Cornell).",
        0.45, 0.76, 5.1, 0.44, size=10.5, color=DTEXT)
    # Solution
    rect(sl, 0.25, 1.36, 5.40, 0.72, TBLALT)
    rect(sl, 0.25, 1.36, 0.10, 0.72, MIDBLUE)
    txt(sl, "Stacking meta-learner:", 0.45, 1.42, 5.1, 0.24,
        size=10.5, bold=True, color=NAVY)
    txt(sl, "5 probs del ensamble  +  40 variables PTB-XL+ "
        "(amplitudes T/ST, QRS, Sokolow-Lyon, Cornell)  →  LR L2 (C=0.1)",
        0.45, 1.66, 5.1, 0.36, size=10.5, color=DTEXT)
    # Results table
    tbl = sl.shapes.add_table(4, 3,
        Inches(0.25), Inches(2.18),
        Inches(5.40), Inches(1.68)).table
    tbl.columns[0].width = Inches(2.80)
    tbl.columns[1].width = Inches(1.30)
    tbl.columns[2].width = Inches(1.30)
    tbl_hdr(tbl.rows[0].cells, ["Configuración", "HYP AUC", "Macro AUC"])
    for i, (conf, hyp, macro, best) in enumerate([
        ("Ensamble solo (baseline)",             "0.8615", "0.9243", False),
        ("Full fusion (15 probs + 40 clín.)",    "0.8717", "0.9204", False),
        ("Stacking-on-Ens (5+40) ★",             "0.8797", "0.9240", True),
    ]):
        bg = RGBColor(0xE8,0xF8,0xEC) if best else (TBLALT if i%2==0 else WHITE)
        tbl_row(tbl.rows[i+1].cells, [conf, hyp, macro], bg=bg,
                highlight_col=1 if best else None,
                hl_color=GREEN, hl_fg=WHITE)
    # Clinical note
    rect(sl, 0.25, 3.98, 5.40, 1.22, RGBColor(0xFF,0xF8,0xE6))
    rect(sl, 0.25, 3.98, 0.10, 1.22, GOLD)
    txt(sl, "Hallazgo clave:", 0.45, 4.04, 5.1, 0.26, size=11, bold=True, color=AMBER)
    txt(sl,
        "HYP: 0.8615 → 0.8797  (+0.018)  sin degradar macro (0.9240 vs 0.9243).\n"
        "El meta-learner usa las características clínicas solo cuando el ensamble\n"
        "tiene confianza ambigua en HYP — complementariedad, no reemplazo.",
        0.45, 4.30, 5.1, 0.84, size=10.5, color=DTEXT)
    # HYP progression figure
    rect(sl, 5.80, 0.72, 4.00, 0.32, LTNAVY)
    txt(sl, "Progresión AUC de HYP por etapa del pipeline",
        5.90, 0.76, 3.80, 0.24, size=10, bold=True, color=WHITE)
    add_image(sl, fig("fig_hyp_progression.png"), 5.80, 1.04, 4.00, 4.16)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 13 — Interpretability  (methods left + GradCAM MI right top +
#             Gradient×Input HYP right bottom)
# ════════════════════════════════════════════════════════════════════════════
def slide13(prs):
    sl = blank(prs)
    header(sl, "Interpretabilidad Clínica: Grad-CAM y Gradient×Input",
           "Interpretabilidad", 13)
    # Methods column left
    methods = [
        ("Grad-CAM  (XResNet1D)",
         "H_c(t) = ReLU(Σ_k α_k · A_k(t))\n"
         "Mapa de calor 1D sobre la señal: qué región temporal activa la decisión."),
        ("Gradient×Input  (ECGFounder)",
         "G_c^(l)(t) = x^(l)(t) · ∂σ_c/∂x^(l)(t)\n"
         "Atribución por derivación y tiempo — matriz 12×1000."),
        ("Integrated Gradients",
         "Promedia gradientes desde señal nula hasta entrada.\n"
         "Satisface completitud axiomática (referencia de fidelidad)."),
    ]
    for i, (name, desc) in enumerate(methods):
        y = 0.72 + i*1.00
        info_box(sl, 0.25, y, 4.80, 0.90, name, desc,
                 accent=NAVY if i%2==0 else GOLD, tbg=LGRAY)
    # Clinical coherence
    rect(sl, 0.25, 3.78, 4.80, 1.38, RGBColor(0xE8,0xF0,0xF8))
    rect(sl, 0.25, 3.78, 0.10, 1.38, MIDBLUE)
    txt(sl, "Coherencia clínica validada:", 0.45, 3.84, 4.5, 0.26,
        size=10.5, bold=True, color=NAVY)
    findings = [
        ("MI",   "Segmento ST y onda Q — V1–V4 anterior"),
        ("STTC", "Morfología ST/T — marcadores definitorios"),
        ("CD",   "Ancho del QRS — conducción enlentecida"),
        ("HYP",  "Amplitud R — I, aVL, V5, V6 (Sokolow-Lyon)"),
        ("NORM", "Distribución uniforme — sin región dominante"),
    ]
    for i, (cls, desc) in enumerate(findings):
        txt(sl, cls + ":", 0.45, 4.14+i*0.20, 0.55, 0.18,
            size=9.5, bold=True, color=NAVY)
        txt(sl, desc,      1.02, 4.14+i*0.20, 3.9, 0.18,
            size=9.5, color=DTEXT)
    # GradCAM MI figure (top right)
    rect(sl, 5.20, 0.72, 4.60, 0.26, RED2)
    txt(sl, "Grad-CAM — Infarto de Miocardio (MI)",
        5.30, 0.74, 4.40, 0.22, size=9.5, bold=True, color=WHITE)
    add_image(sl, img("interp_gradcam_MI.png"), 5.20, 0.98, 4.60, 2.14)
    # Gradient×Input HYP figure (bottom right)
    rect(sl, 5.20, 3.20, 4.60, 0.26, RGBColor(0x6C,0x35,0x9A))
    txt(sl, "Gradient×Input — Hipertrofia Ventricular (HYP)",
        5.30, 3.22, 4.40, 0.22, size=9.5, bold=True, color=WHITE)
    add_image(sl, img("interp_gxi_HYP.png"), 5.20, 3.46, 4.60, 1.74)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 14 — Web Classifier
# ════════════════════════════════════════════════════════════════════════════
def slide14(prs):
    sl = blank(prs)
    header(sl, "Prueba de Concepto: Clasificador Web (Kardia → Diagnóstico)",
           "Implementación", 14)
    # Flow steps
    steps = [
        ("1", "ECG\nKardia",   MIDBLUE),
        ("2", "PDF\nExportado",MIDBLUE),
        ("3", "Subida\nal Web", MIDBLUE),
        ("4", "6 PNGs\nextracción", NAVY),
        ("5", "ConvNeXt\n+Atención", NAVY),
        ("6", "Dashboard\nResultado", GREEN),
    ]
    for i, (num, label, col) in enumerate(steps):
        x = 0.15 + i*1.65
        rect(sl, x, 0.72, 1.46, 1.00, col)
        txt(sl, num,   x, 0.76, 1.46, 0.28, size=14, bold=True,
            color=GOLD, align=PP_ALIGN.CENTER)
        txt(sl, label, x, 1.00, 1.46, 0.65, size=10,
            color=WHITE, align=PP_ALIGN.CENTER)
        if i < len(steps)-1:
            txt(sl, "→", x+1.46, 0.98, 0.19, 0.52, size=14, bold=True,
                color=GOLD, align=PP_ALIGN.CENTER)
    # Tech stack left
    rect(sl, 0.25, 1.88, 4.60, 3.04, LGRAY, LGRAYB, 0.5)
    rect(sl, 0.25, 1.88, 4.60, 0.32, LTNAVY)
    txt(sl, "Stack Tecnológico", 0.35, 1.92, 4.40, 0.24,
        size=11, bold=True, color=WHITE)
    for i, (k, v) in enumerate([
        ("Backend",  "FastAPI + SQLAlchemy 2.0 async + PyMuPDF"),
        ("Frontend", "React 18 + TailwindCSS + Vite"),
        ("ML",       "PyTorch — ConvNeXt-Tiny + Attention Pooling"),
        ("DB",       "PostgreSQL 16  (historial de ECGs)"),
        ("Deploy",   "Docker Compose — 3 servicios"),
        ("Modelo",   "v6.6.0 — test AUC=0.9356  |  Recall=0.930"),
    ]):
        txt(sl, k+":", 0.40, 2.28+i*0.44, 1.10, 0.38,
            size=10.5, bold=True, color=NAVY)
        txt(sl, v,    1.54, 2.28+i*0.44, 3.20, 0.38,
            size=10.5, color=DTEXT)
    # Status box right
    rect(sl, 5.15, 1.88, 4.60, 3.04, WHITE, LGRAYB, 0.5)
    rect(sl, 5.15, 1.88, 0.10, 3.04, GREEN)
    txt(sl, "Estado del Sistema", 5.35, 1.94, 4.3, 0.26,
        size=11, bold=True, color=NAVY)
    for i, s in enumerate([
        "✅  Backend completamente funcional",
        "✅  Frontend con dashboard de ECGs",
        "✅  Pipeline PDF → 6 PNGs → inferencia",
        "✅  PostgreSQL con historial de pacientes",
        "✅  docker compose up --build  operativo",
        "✅  API docs: localhost:8000/docs",
        "✅  UI:        localhost:3000",
    ]):
        txt(sl, s, 5.35, 2.30+i*0.37, 4.3, 0.34, size=10.5, color=DTEXT)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 15 — Thesis Status
# ════════════════════════════════════════════════════════════════════════════
def slide15(prs):
    sl = blank(prs)
    header(sl, "Estado de la Tesis Doctoral — Borrador Completo",
           "Tesis y Paper", 15)
    # Title box
    rect(sl, 0.25, 0.72, 9.50, 0.52, NAVY)
    txt(sl, '"Ensamble Heterogéneo de Modelos Convolucionales y de Fundación '
        'para Clasificación Multi-etiqueta de ECG en PTB-XL"',
        0.40, 0.78, 9.20, 0.40, size=11.5, bold=True, color=GOLD, align=PP_ALIGN.CENTER)
    # Chapters table
    chapters = [
        ("Cap. 1", "Generalidades — Intro, Planteamiento, Hipótesis, Objetivos", "✅ Completo"),
        ("Cap. 2", "Marco Teórico — ECG, Deep Learning, Modelos de Fundación, LoRA", "✅ Completo"),
        ("Cap. 3", "Metodología — PTB-XL, Preprocesamiento, XResNet1D, ECGFounder, Ensamble", "✅ Completo"),
        ("Cap. 4", "Resultados y Discusión — Tablas, Figuras, Comparación SOTA, Interpretabilidad", "✅ Completo"),
        ("Cap. 5", "Conclusiones — Contribuciones, Limitaciones, Trabajo Futuro", "✅ Completo"),
        ("Apéndice A", "Configuración Experimental Completa — Hiperparámetros", "✅ Completo"),
    ]
    tbl = sl.shapes.add_table(len(chapters)+1, 3,
        Inches(0.25), Inches(1.34),
        Inches(9.50), Inches(3.14)).table
    tbl.columns[0].width = Inches(1.20)
    tbl.columns[1].width = Inches(6.90)
    tbl.columns[2].width = Inches(1.40)
    tbl_hdr(tbl.rows[0].cells, ["Capítulo", "Contenido", "Estado"])
    for i, (cap, cont, est) in enumerate(chapters):
        bg = TBLALT if i%2==0 else WHITE
        for j, cell in enumerate(tbl.rows[i+1].cells):
            cell.fill.solid(); cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j!=1 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = [cap, cont, est][j]
            r.font.size = Pt(10)
            r.font.color.rgb = GREEN if j==2 else DTEXT
            r.font.bold = j==2
    # Overall
    rect(sl, 0.25, 4.56, 9.50, 0.56, RGBColor(0xE6,0xF4,0xEA))
    rect(sl, 0.25, 4.56, 0.10, 0.56, GREEN)
    txt(sl, "✅  BORRADOR COMPLETO — 5 capítulos + apéndice — sujeto a revisión y aprobación del comité tutorial",
        0.45, 4.62, 9.1, 0.42, size=12, bold=True, color=RGBColor(0x0D,0x50,0x28))


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 16 — Paper JBHI
# ════════════════════════════════════════════════════════════════════════════
def slide16(prs):
    sl = blank(prs)
    header(sl, "Artículo Científico en Preparación — IEEE JBHI (Q1)",
           "Tesis y Paper", 16)
    rect(sl, 0.25, 0.72, 9.50, 0.50, TBLALT)
    rect(sl, 0.25, 0.72, 0.10, 0.50, NAVY)
    txt(sl, '"Heterogeneous Ensemble of Convolutional and Foundation Models '
        'for Multi-label ECG Classification on PTB-XL"',
        0.45, 0.76, 9.1, 0.38, size=11.5, bold=True, color=NAVY)
    txt(sl, "IEEE Journal of Biomedical and Health Informatics (JBHI)  |  Q1  |  Factor de impacto ~7.0",
        0.25, 1.28, 9.5, 0.26, size=10.5, color=MIDBLUE, align=PP_ALIGN.CENTER)
    for i, s in enumerate([
        ("✅", "Abstract — resultados clave y contribuciones"),
        ("✅", "Introduction — 4 contribuciones explícitas"),
        ("✅", "Related Work — supervisado, SSL, fundación, ensamble, estado de estado"),
        ("✅", "Dataset & Preprocessing"),
        ("✅", "Methods — XResNet1D, ECGFounder+LoRA, Ensemble, Stacking"),
        ("✅", "Experimental Setup"),
        ("✅", "Results — todas las tablas y figuras"),
        ("✅", "Discussion — complementariedad, eficiencia LoRA, HYP, limitaciones"),
        ("✅", "Conclusion"),
    ]):
        txt(sl, f"{s[0]}  {s[1]}", 0.35, 1.62+i*0.33, 5.70, 0.30,
            size=10.5, color=DTEXT)
    rect(sl, 6.3, 1.62, 3.45, 3.52, RGBColor(0xFF,0xF8,0xE6))
    rect(sl, 6.3, 1.62, 0.10, 3.52, GOLD)
    txt(sl, "4 Contribuciones clave:", 6.50, 1.68, 3.1, 0.26,
        size=11, bold=True, color=AMBER)
    for i, c in enumerate([
        "1ª comparación sistemática\nhomogéneo vs. heterogéneo\nen PTB-XL",
        "Fine-tuning eficiente\nECGFounder via LoRA\n(550K params, test 0.9176)",
        "Ensamble 3 modelos iguala\nreferencia S4D-ECG\n(test AUC 0.9243)",
        "Stacking PTB-XL+ mejora\nHYP en +0.018 AUC\nsin degradar macro",
    ]):
        txt(sl, c, 6.50, 2.02+i*0.78, 3.1, 0.68, size=9.5, color=DTEXT)
    rect(sl, 0.25, 4.80, 9.50, 0.42, TBLALT)
    txt(sl, "Revisión sistemática: 971 registros → 66 estudios incluidos "
        "(PRISMA: PubMed / IEEE / ScienceDirect / arXiv / PhysioNet)",
        0.40, 4.84, 9.2, 0.30, size=10.5, color=DTEXT, align=PP_ALIGN.CENTER)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 17 — Next Steps
# ════════════════════════════════════════════════════════════════════════════
def slide17(prs):
    sl = blank(prs)
    header(sl, "Próximos Pasos: 7mo y 8vo Semestre",
           "Siguientes Pasos", 17)
    # 7th col
    rect(sl, 0.25, 0.72, 4.60, 4.42, LGRAY, LGRAYB, 0.5)
    rect(sl, 0.25, 0.72, 4.60, 0.36, MIDBLUE)
    txt(sl, "7mo Semestre — Corto Plazo", 0.35, 0.76, 4.40, 0.26,
        size=11, bold=True, color=WHITE)
    for i, (num, t, d) in enumerate([
        ("1.", "Validación clínica externa",  "ECGs Kardia reales (fuera del conjunto de entrenamiento)"),
        ("2.", "Multi-label en Track A",       "Extender clasificador 2D: binario → 5 superclases"),
        ("3.", "Mejorar HYP  (opcional)",      "Staged fine-tuning ECGFounder — gradual unfreeze"),
        ("4.", "Test-Time Augmentation",       "Mejorar confiabilidad en casos borderline"),
        ("5.", "Envío artículo JBHI",          "Revisión final + preparación para envío formal"),
    ]):
        y = 1.18 + i*0.74
        txt(sl, num, 0.35, y, 0.28, 0.28, size=14, bold=True, color=MIDBLUE)
        txt(sl, t,   0.68, y, 4.00, 0.28, size=11, bold=True, color=NAVY)
        txt(sl, d,   0.68, y+0.28, 4.00, 0.38, size=10, color=DTEXT)
    # 8th col
    rect(sl, 5.15, 0.72, 4.60, 4.42, WHITE, LGRAYB, 0.5)
    rect(sl, 5.15, 0.72, 4.60, 0.36, NAVY)
    txt(sl, "8vo Semestre — Mediano Plazo", 5.25, 0.76, 4.40, 0.26,
        size=11, bold=True, color=WHITE)
    for i, (num, t, d) in enumerate([
        ("6.", "Integración Track A + B",      "Sistema unificado: Kardia 2D + PTB-XL 1D"),
        ("7.", "Redacción final de tesis",      "Incorporar retroalimentación del comité"),
        ("8.", "Validación clínica formal",     "Hospital colaborador — casos reales"),
        ("9.", "Examen Predoctoral",            "Preparación y presentación"),
    ]):
        y = 1.18 + i*0.90
        txt(sl, num, 5.25, y, 0.28, 0.28, size=14, bold=True, color=NAVY)
        txt(sl, t,   5.58, y, 4.00, 0.28, size=11, bold=True, color=NAVY)
        txt(sl, d,   5.58, y+0.28, 4.00, 0.38, size=10, color=DTEXT)
    rect(sl, 5.15, 4.52, 4.60, 0.52, RGBColor(0xFF,0xF8,0xE6))
    txt(sl, "⏳ Meta opcional: AUC ≥ 0.930 (benchmark Strodthoff) — baja prioridad",
        5.25, 4.56, 4.4, 0.42, size=10, color=AMBER)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 18 — Contributions Summary
# ════════════════════════════════════════════════════════════════════════════
def slide18(prs):
    sl = blank(prs)
    header(sl, "Resumen de Contribuciones del Periodo",
           "Contribuciones", 18)
    # Achieved
    rect(sl, 0.25, 0.72, 5.65, 4.42, RGBColor(0xE6,0xF4,0xEA), LGRAYB, 0.5)
    rect(sl, 0.25, 0.72, 5.65, 0.36, GREEN)
    txt(sl, "✅  ALCANZADO", 0.40, 0.76, 5.3, 0.26, size=12, bold=True, color=WHITE)
    for i, item in enumerate([
        "Ensamble heter. ECGFounder-LoRA + XResNet1D → test AUC=0.9243",
        "Fine-tuning eficiente con LoRA: 550K params = 2.6% del modelo",
        "Pesos óptimos de ensamble (40/30/30) por grid search",
        "Fusión PTB-XL+ → HYP AUC de 0.8615 → 0.8797  (+0.018)",
        "Interpretabilidad clínica coherente (Grad-CAM + G×Input)",
        "Clasificador 2D Kardia → test AUC=0.9356, Recall=0.930",
        "Prueba de concepto web completamente desplegada (Docker)",
        "Tesis completa — borrador 5 capítulos + apéndice",
        "Paper JBHI completo — borrador listo para envío",
        "Revisión sistemática: 66 papers (PRISMA flow)",
    ]):
        txt(sl, "✅  " + item, 0.40, 1.16+i*0.39, 5.35, 0.36,
            size=10.5, color=DTEXT)
    # Pending
    rect(sl, 6.10, 0.72, 3.65, 4.42, WHITE, LGRAYB, 0.5)
    rect(sl, 6.10, 0.72, 3.65, 0.36, AMBER)
    txt(sl, "⏳  PENDIENTE", 6.25, 0.76, 3.3, 0.26, size=12, bold=True, color=WHITE)
    for i, item in enumerate([
        "Validación clínica externa\n(ECGs Kardia reales)",
        "Envío formal del artículo\na IEEE JBHI",
        "Integración Track A + B\nsistema unificado",
        "Redacción final de tesis\n(post-retroalimentación)",
        "Examen Predoctoral",
    ]):
        txt(sl, "⏳  " + item, 6.25, 1.18+i*0.80, 3.3, 0.68, size=10.5, color=DTEXT)


# ════════════════════════════════════════════════════════════════════════════
# SLIDE 19 — Conclusions  (dark bg, matches title slide style)
# ════════════════════════════════════════════════════════════════════════════
def slide19(prs):
    sl = blank(prs)
    sl.background.fill.solid()
    sl.background.fill.fore_color.rgb = NAVY
    rect(sl, 0, 0, 10, 0.20, GOLD)
    txt(sl, "Conclusiones", 0.3, 0.26, 9.4, 0.46,
        size=28, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    txt(sl, f"CICATA Legaria — IPN  |  {SEMESTER}",
        6.5, 0.28, 3.3, 0.36, size=9.5, color=GOLD, align=PP_ALIGN.RIGHT)
    for i, (num, title, body) in enumerate([
        ("1", "Hipótesis verificada",
         "El ensamble heterogéneo (ECGFounder-LoRA + XResNet1D-50/101) alcanza AUC=0.9243 en PTB-XL, "
         "igualando la referencia S4D-ECG (0.9244) con una diferencia de 0.0001."),
        ("2", "Diversidad arquitectónica > número de modelos",
         "El ensamble heterogéneo (EF+X50) supera al homogéneo (X50+X101) en 0.006 AUC "
         "con el mismo número de modelos."),
        ("3", "LoRA: eficiencia y necesidad",
         "550K parámetros entrenables (2.6%) superan a XResNet1D entrenado desde cero. "
         "El fine-tuning completo provoca catastrophic forgetting."),
        ("4", "Fusión clínica aborda la limitación de HYP",
         "PTB-XL+ mejora HYP AUC en +0.018, coherente con criterios de Sokolow-Lyon y Cornell."),
        ("5", "Prueba de concepto validada",
         "Flujo completo Kardia → diagnóstico: test AUC=0.9356, Recall=0.930 en clasificación binaria."),
    ]):
        y = 0.86 + i*0.86
        rect(sl, 0.25, y, 0.44, 0.70, GOLD)
        txt(sl, num, 0.25, y+0.10, 0.44, 0.50, size=18, bold=True,
            color=NAVY, align=PP_ALIGN.CENTER)
        txt(sl, title, 0.80, y+0.04, 2.60, 0.28, size=11, bold=True, color=GOLD)
        txt(sl, body,  0.80, y+0.32, 8.90, 0.44, size=10.5, color=WHITE)
    rect(sl, 0, 5.30, 10, 0.325, NAVY2)
    txt(sl, "CICATA Legaria — IPN  |  Doctorado en Tecnología Avanzada  |  Daniel Barrera Hernández",
        0.15, 5.33, 9.6, 0.26, size=9, color=GOLD, align=PP_ALIGN.CENTER)


# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    out = r"F:\dbh\repos\ml_ecg_cvd_detection\tesis\comite_tutorial_avance.pptx"
    prs = new_prs()
    slide1(prs);  slide2(prs);  slide3(prs);  slide4(prs);  slide5(prs)
    slide6(prs);  slide7(prs);  slide8(prs);  slide9(prs);  slide10(prs)
    slide11(prs); slide12(prs); slide13(prs); slide14(prs); slide15(prs)
    slide16(prs); slide17(prs); slide18(prs); slide19(prs)
    prs.save(out)
    print(f"Saved: {out}")
    print(f"Slides: {len(prs.slides)}")
    # Quick content check
    from pptx import Presentation as P2
    prs2 = P2(out)
    for i, sl in enumerate(prs2.slides):
        pics = sum(1 for s in sl.shapes if s.shape_type == 13)
        tbls = sum(1 for s in sl.shapes if s.has_table)
        print(f"  S{i+1:02d}: {len(sl.shapes)} shapes  {pics} images  {tbls} tables")
