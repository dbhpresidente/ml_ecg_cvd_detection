"""
Build comite_tutorial_avance.pptx using python-pptx.
Run: python build_pptx.py
"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import copy

# ── Palette ────────────────────────────────────────────────────────────────
NAVY    = RGBColor(0x1A, 0x3A, 0x5C)
GOLD    = RGBColor(0xD4, 0xA0, 0x17)
WHITE   = RGBColor(0xFF, 0xFF, 0xFF)
LGRAY   = RGBColor(0xF0, 0xF4, 0xF8)
MGRAY   = RGBColor(0x8A, 0x9B, 0xC4)   # unused
DTEXT   = RGBColor(0x1A, 0x2A, 0x3A)
TBLALT  = RGBColor(0xE8, 0xF0, 0xF8)
GREEN   = RGBColor(0x27, 0x7A, 0x4A)
AMBER   = RGBColor(0xE6, 0x8A, 0x00)
LTNAVY  = RGBColor(0x2D, 0x5F, 0x8A)
MIDBLUE = RGBColor(0x4A, 0x90, 0xD9)

W, H = Inches(10), Inches(5.625)

# ── Helpers ─────────────────────────────────────────────────────────────────
def new_prs():
    prs = Presentation()
    prs.slide_width  = W
    prs.slide_height = H
    return prs

def blank(prs):
    layout = prs.slide_layouts[6]  # completely blank
    return prs.slides.add_slide(layout)

def rect(slide, x, y, w, h, fill, line_color=None, line_w=None):
    from pptx.util import Inches
    shape = slide.shapes.add_shape(
        1,  # MSO_SHAPE_TYPE.RECTANGLE
        Inches(x), Inches(y), Inches(w), Inches(h)
    )
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line_color:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_w or 1)
    else:
        shape.line.fill.background()
    return shape

def txt(slide, text, x, y, w, h, size=14, bold=False, color=DTEXT,
        align=PP_ALIGN.LEFT, italic=False, wrap=True):
    txb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    txb.word_wrap = wrap
    tf = txb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    run.font.color.rgb = color
    return txb

def header(slide, title_text, slide_num=None):
    """Standard navy header bar with gold accent + title."""
    rect(slide, 0, 0, 10, 0.60, NAVY)
    rect(slide, 0, 0, 0.12, 0.60, GOLD)
    txt(slide, title_text, 0.22, 0.04, 9.4, 0.52,
        size=22, bold=True, color=WHITE, align=PP_ALIGN.LEFT)
    footer_bar(slide, slide_num)

def footer_bar(slide, num=None):
    rect(slide, 0, 5.30, 10, 0.325, NAVY)
    txt(slide, "CICATA Legaria — IPN  |  Doctorado en Tecnología Avanzada",
        0.15, 5.33, 7.5, 0.26, size=9, color=WHITE)
    if num:
        txt(slide, str(num), 9.5, 5.33, 0.4, 0.26,
            size=9, color=WHITE, align=PP_ALIGN.RIGHT)

def add_para(tf, text, size=13, bold=False, color=DTEXT,
             bullet=False, indent=0, space_before=0, space_after=2,
             align=PP_ALIGN.LEFT, italic=False):
    from pptx.util import Pt
    from pptx.oxml.ns import qn
    import lxml.etree as etree
    p = tf.add_paragraph()
    p.alignment = align
    p.space_before = Pt(space_before)
    p.space_after  = Pt(space_after)
    if bullet:
        p.level = indent
    run = p.add_run()
    run.text = text
    run.font.size  = Pt(size)
    run.font.bold  = bold
    run.font.color.rgb = color
    run.font.italic = italic
    return p

def tbl_header_row(cells, texts, bg=NAVY, fg=WHITE, size=11):
    for cell, t in zip(cells, texts):
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = t
        run.font.bold  = True
        run.font.size  = Pt(size)
        run.font.color.rgb = fg

def tbl_data_row(cells, texts, bg=WHITE, fg=DTEXT, size=10,
                 bold_col=None, bold_fg=NAVY):
    for i, (cell, t) in enumerate(zip(cells, texts)):
        cell.fill.solid()
        cell.fill.fore_color.rgb = bg
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = t
        run.font.size = Pt(size)
        run.font.color.rgb = bold_fg if (bold_col is not None and i == bold_col) else fg
        run.font.bold = (bold_col is not None and i == bold_col)

# ── SLIDE 1: Title ──────────────────────────────────────────────────────────
def slide1(prs):
    sl = blank(prs)
    sl.background.fill.solid()
    sl.background.fill.fore_color.rgb = NAVY
    # gold accent top strip
    rect(sl, 0, 0, 10, 0.18, GOLD)
    # ECG decorative line placeholder
    rect(sl, 0, 0.18, 10, 0.06, RGBColor(0x2D, 0x5F, 0x8A))
    # Main title
    txt(sl, "Pre-diagnóstico Cardiovascular con IA:",
        0.5, 0.45, 9.0, 0.75, size=28, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    txt(sl, "Ensamble Heterogéneo sobre ECG y Clasificador Web de 6 Derivaciones",
        0.5, 1.15, 9.0, 0.65, size=20, bold=False, color=GOLD, align=PP_ALIGN.CENTER)
    # Separator
    rect(sl, 2.5, 1.90, 5.0, 0.04, GOLD)
    # Subtitle
    txt(sl, "Comité Tutorial — Reporte de Avance",
        0.5, 2.05, 9.0, 0.45, size=16, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    # Author / info block
    info = [
        ("Daniel Barrera Hernández", 15, True),
        ("CICATA Legaria — IPN", 13, False),
        ("Doctorado en Tecnología Avanzada", 13, False),
        ("Directores: Dr. Ricardo García Salcedo  |  Dr. Isidro Gomez Vargas", 12, False),
    ]
    y = 2.70
    for t, sz, b in info:
        txt(sl, t, 0.5, y, 9.0, 0.38, size=sz, bold=b,
            color=WHITE, align=PP_ALIGN.CENTER)
        y += 0.40
    rect(sl, 0, 5.30, 10, 0.325, RGBColor(0x0D, 0x20, 0x36))

# ── SLIDE 2: Agenda ─────────────────────────────────────────────────────────
def slide2(prs):
    sl = blank(prs)
    header(sl, "Contenido", 2)
    items = [
        "1.  Contexto y Problemática",
        "2.  Visión General del Proyecto — Dos Líneas Complementarias",
        "3.  Track A: Clasificador 2D sobre Imágenes ECG (Kardia)",
        "4.  Track B: Benchmark 1D sobre PTB-XL (Señales)",
        "5.  Resultados Comparativos vs. Estado del Arte",
        "6.  Interpretabilidad Clínica",
        "7.  Prueba de Concepto: Clasificador Web",
        "8.  Estado de Tesis y Artículo JBHI",
        "9.  Próximos Pasos",
        "10. Conclusiones",
    ]
    # Two columns
    left  = items[:5]
    right = items[5:]
    for i, item in enumerate(left):
        rect(sl, 0.3, 0.75 + i*0.83, 4.5, 0.70,
             TBLALT if i%2==0 else WHITE)
        txt(sl, item, 0.45, 0.80 + i*0.83, 4.3, 0.60, size=12.5, color=DTEXT)
    for i, item in enumerate(right):
        rect(sl, 5.2, 0.75 + i*0.83, 4.5, 0.70,
             TBLALT if i%2==0 else WHITE)
        txt(sl, item, 5.35, 0.80 + i*0.83, 4.3, 0.60, size=12.5, color=DTEXT)

# ── SLIDE 3: Context ────────────────────────────────────────────────────────
def slide3(prs):
    sl = blank(prs)
    header(sl, "Contexto: Las Enfermedades Cardiovasculares como Prioridad Global", 3)
    # 3 stat cards top row
    cards = [
        ("17.9M", "muertes/año por CVD\n(32% del total mundial)\n— WHO"),
        (">200K", "muertes por CVD\nen México en 2022\n— INEGI"),
        ("50%", "reducción de mortalidad\ncon diagnóstico\ntemprano"),
    ]
    for i, (num, lab) in enumerate(cards):
        x = 0.25 + i*3.3
        rect(sl, x, 0.72, 3.1, 1.60, NAVY)
        txt(sl, num, x, 0.80, 3.1, 0.65, size=30, bold=True,
            color=GOLD, align=PP_ALIGN.CENTER)
        txt(sl, lab, x, 1.42, 3.1, 0.82, size=10.5,
            color=WHITE, align=PP_ALIGN.CENTER)
    # Problem bullets
    bullets = [
        "El ECG es el método de screening más económico y no invasivo para cardiopatías",
        "Su interpretación correcta requiere cardiólogo especializado — recurso escaso en regiones rurales",
        "Dispositivos como Kardia 6-lead democratizan la captura → se requiere IA para interpretar",
        "La IA como apoyo diagnóstico puede reducir tiempos de atención y ampliar cobertura",
    ]
    txb = sl.shapes.add_textbox(Inches(0.3), Inches(2.48), Inches(9.4), Inches(2.70))
    txb.word_wrap = True
    tf = txb.text_frame
    tf.word_wrap = True
    for i, b in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_before = Pt(3)
        p.space_after  = Pt(3)
        run = p.add_run()
        run.text = "▸  " + b
        run.font.size  = Pt(12.5)
        run.font.color.rgb = DTEXT

# ── SLIDE 4: Research Question ──────────────────────────────────────────────
def slide4(prs):
    sl = blank(prs)
    header(sl, "Pregunta de Investigación, Hipótesis y Objetivos", 4)
    # Research question box
    rect(sl, 0.3, 0.72, 9.4, 1.10, RGBColor(0xE8, 0xF0, 0xF8))
    rect(sl, 0.3, 0.72, 0.10, 1.10, GOLD)
    txt(sl, "Pregunta de Investigación:", 0.52, 0.76, 9.0, 0.30,
        size=11, bold=True, color=NAVY)
    txt(sl,
        "¿Es posible construir un sistema de clasificación multi-etiqueta de ECG, basado en el ajuste "
        "fino eficiente de modelos de fundación y en el ensamble heterogéneo de redes convolucionales, "
        "que alcance o supere el rendimiento del estado del arte en PTB-XL, y desplegarlo como herramienta clínica accesible?",
        0.52, 1.02, 9.0, 0.76, size=11.5, color=DTEXT)
    # Hypothesis
    rect(sl, 0.3, 1.92, 9.4, 0.46, RGBColor(0xFF, 0xF8, 0xE6))
    rect(sl, 0.3, 1.92, 0.10, 0.46, AMBER)
    txt(sl, "Hipótesis:  Ensamble heterogéneo ECGFounder-LoRA + XResNet1D ≥ AUC 0.920 en PTB-XL  ✓ VERIFICADA",
        0.52, 1.98, 9.0, 0.34, size=11.5, bold=True, color=RGBColor(0x7A, 0x40, 0x00))
    # Objectives two columns
    left_obj = [
        "1. PTB-XL benchmark con XResNet1D-50/101",
        "2. Fine-tuning eficiente ECGFounder + LoRA",
        "3. Ensamble heterogéneo ponderado (3 modelos)",
        "4. Fusión características clínicas PTB-XL+ (HYP)",
    ]
    right_obj = [
        "5. Clasificador 2D sobre imágenes ECG (Kardia)",
        "6. Despliegue web (Docker + FastAPI + React)",
        "7. Interpretabilidad clínica (Grad-CAM + G×Input)",
    ]
    txt(sl, "Objetivos Específicos:", 0.3, 2.50, 9.4, 0.28,
        size=11, bold=True, color=NAVY)
    for i, o in enumerate(left_obj):
        txt(sl, "✅  " + o, 0.35, 2.82 + i*0.49, 4.5, 0.42,
            size=11, color=DTEXT)
    for i, o in enumerate(right_obj):
        txt(sl, "✅  " + o, 5.0, 2.82 + i*0.49, 4.7, 0.42,
            size=11, color=DTEXT)

# ── SLIDE 5: Two Tracks Overview ────────────────────────────────────────────
def slide5(prs):
    sl = blank(prs)
    header(sl, "Visión General: Dos Líneas Complementarias", 5)
    # Track A card
    rect(sl, 0.25, 0.72, 4.5, 4.00, TBLALT)
    rect(sl, 0.25, 0.72, 4.5, 0.38, MIDBLUE)
    txt(sl, "TRACK A — Clasificador 2D (Kardia)", 0.35, 0.76, 4.3, 0.30,
        size=11, bold=True, color=WHITE)
    items_a = [
        ("Input:", "PDF Kardia 6-lead → 6 PNGs de derivaciones"),
        ("Modelo:", "ConvNeXt-Tiny + Attention Pooling (Gated MIL)"),
        ("Tarea:", "Clasificación binaria — normal / patología"),
        ("AUC test:", "0.9356  |  Recall = 0.930"),
        ("Estado:", "✅ DESPLEGADO (Docker Compose)"),
    ]
    for i, (k, v) in enumerate(items_a):
        txt(sl, k, 0.40, 1.18 + i*0.58, 1.1, 0.46,
            size=10.5, bold=True, color=NAVY)
        txt(sl, v, 1.50, 1.18 + i*0.58, 3.1, 0.46,
            size=10.5, color=DTEXT)
    # Track B card
    rect(sl, 5.25, 0.72, 4.5, 4.00, TBLALT)
    rect(sl, 5.25, 0.72, 4.5, 0.38, NAVY)
    txt(sl, "TRACK B — Benchmark 1D (Tesis Principal)", 5.35, 0.76, 4.3, 0.30,
        size=11, bold=True, color=WHITE)
    items_b = [
        ("Input:", "Señales ECG 12 derivaciones (PTB-XL)"),
        ("Modelo:", "XResNet1D-50/101 + ECGFounder-LoRA"),
        ("Tarea:", "Multi-etiqueta — 5 superclases (NORM/MI/STTC/CD/HYP)"),
        ("AUC test:", "0.9243  ≈  S4D-ECG ref (0.9244)"),
        ("Estado:", "✅ TODOS LOS TARGETS ALCANZADOS"),
    ]
    for i, (k, v) in enumerate(items_b):
        txt(sl, k, 5.40, 1.18 + i*0.58, 1.1, 0.46,
            size=10.5, bold=True, color=NAVY)
        txt(sl, v, 6.52, 1.18 + i*0.58, 3.1, 0.46,
            size=10.5, color=DTEXT)
    # Convergence arrow
    txt(sl, "→", 4.75, 2.55, 0.5, 0.50, size=22, bold=True,
        color=GOLD, align=PP_ALIGN.CENTER)
    # Bottom convergence
    rect(sl, 0.25, 4.80, 9.5, 0.40, NAVY)
    txt(sl,
        "Interpretabilidad Clínica (Grad-CAM + Attention)  |  Artículo JBHI  |  Tesis Doctoral  |  Validación Clínica",
        0.3, 4.84, 9.4, 0.30, size=10, bold=True, color=GOLD, align=PP_ALIGN.CENTER)

# ── SLIDE 6: Track A Architecture ───────────────────────────────────────────
def slide6(prs):
    sl = blank(prs)
    header(sl, "Track A: Clasificador 2D sobre Imágenes ECG (Kardia)", 6)
    # Pipeline flow boxes
    flow = ["PDF\nKardia", "6 PNGs\n(I,II,III,\naVR,aVL,aVF)", "6×ConvNeXt-Tiny\nencoders", "Attention\nPooling\n(Gated MIL)", "FC Head", "Predicción\nBinaria"]
    colors = [MIDBLUE, MIDBLUE, NAVY, NAVY, LTNAVY, GREEN]
    xs = [0.1, 1.42, 2.95, 5.00, 7.00, 8.42]
    ws = [1.20, 1.40, 1.90, 1.78, 1.20, 1.38]
    for i, (label, col, x, w) in enumerate(zip(flow, colors, xs, ws)):
        rect(sl, x, 0.72, w, 1.00, col)
        txt(sl, label, x, 0.74, w, 0.95,
            size=9.5, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
        if i < len(flow)-1:
            txt(sl, "→", x+w, 0.98, 0.14, 0.50,
                size=14, bold=True, color=GOLD, align=PP_ALIGN.CENTER)
    # Design decisions
    decisions = [
        ("ConvNeXt-Tiny (28.4M params)", "Kernels 7×7 capturan mejor morfología QRS/ST que EfficientNet\n(BHF ECG Challenge 2025: 1er lugar, AUROC 0.9677)"),
        ("Gated MIL Attention", "Aprende qué derivaciones son diagnósticamente relevantes\npor muestra. +8.21% Recall vs. concatenación (VizECGNet, ICIP 2024)"),
        ("Asymmetric Loss (γ+=0, γ-=2)", "Penaliza más los falsos negativos (patología no detectada)\nalineado con el objetivo clínico de screening"),
        ("Dataset", "3,998 ECGs — 2,000 normal + 1,998 patología\nGenerados desde PTB-XL como PDFs estilo médico"),
    ]
    for i, (title, body) in enumerate(decisions):
        x = 0.25 + (i % 2)*4.9
        y = 1.90 + (i // 2)*1.52
        rect(sl, x, y, 4.6, 1.38, WHITE)
        rect(sl, x, y, 0.08, 1.38, GOLD)
        txt(sl, title, x+0.18, y+0.06, 4.3, 0.30,
            size=11, bold=True, color=NAVY)
        txt(sl, body, x+0.18, y+0.38, 4.3, 0.90,
            size=10, color=DTEXT)

# ── SLIDE 7: Track A Results ─────────────────────────────────────────────────
def slide7(prs):
    sl = blank(prs)
    header(sl, "Track A: Resultados del Clasificador 2D — Mejor Modelo v6.6.0", 7)
    # Metrics table left
    metrics = [
        ("AUC validación", "0.9234"),
        ("AUC test", "0.9356 ★"),
        ("Recall @ th=0.300", "0.930"),
        ("Threshold óptimo", "0.300"),
        ("Parámetros totales", "28.4 M"),
        ("Backbone freeze epochs", "3"),
    ]
    tbl = sl.shapes.add_table(len(metrics)+1, 2,
        Inches(0.3), Inches(0.72),
        Inches(3.8), Inches(3.70)).table
    tbl.columns[0].width = Inches(2.4)
    tbl.columns[1].width = Inches(1.4)
    tbl_header_row(tbl.rows[0].cells, ["Métrica", "Valor"])
    for i, (m, v) in enumerate(metrics):
        bg = TBLALT if i%2==0 else WHITE
        bold_col = 1 if "test" in m else None
        tbl_data_row(tbl.rows[i+1].cells, [m, v], bg=bg, bold_col=bold_col)
    # Evolution box
    rect(sl, 4.3, 0.72, 5.4, 3.70, TBLALT)
    rect(sl, 4.3, 0.72, 5.4, 0.35, LTNAVY)
    txt(sl, "Evolución de versiones", 4.4, 0.76, 5.2, 0.28,
        size=11, bold=True, color=WHITE)
    evo = [
        ("v1–v3", "Concatenación simple", "AUC ~ 0.85"),
        ("v4",    "MIL Attention Pooling", "+8% Recall"),
        ("v5",    "ASL + WeightedSampler", "+3% AUC"),
        ("v6.0",  "backbone_lr_factor = 0.10", "AUC 0.91+"),
        ("v6.6.0 ★", "seed=123, freeze_epochs=3", "val=0.9234 / test=0.9356"),
    ]
    for i, (ver, change, res) in enumerate(evo):
        y = 1.18 + i*0.60
        bold = "★" in ver
        c = NAVY if bold else DTEXT
        txt(sl, ver,    4.40, y, 1.05, 0.52, size=10.5, bold=bold, color=c)
        txt(sl, change, 5.50, y, 2.20, 0.52, size=10.5, color=DTEXT)
        txt(sl, res,    7.74, y, 1.85, 0.52, size=10.5, bold=bold, color=GREEN if bold else DTEXT)
    # Recall note
    rect(sl, 0.3, 4.52, 9.4, 0.60, RGBColor(0xE6, 0xF4, 0xEA))
    rect(sl, 0.3, 4.52, 0.10, 0.60, GREEN)
    txt(sl, "✅  Recall = 0.930 satisface el criterio clínico (≥ 0.90) para herramienta de screening. "
        "Umbral 0.300 (< 0.50) refleja la prioridad clínica de no perder casos positivos.",
        0.52, 4.56, 9.0, 0.50, size=10.5, color=RGBColor(0x0D, 0x50, 0x28))

# ── SLIDE 8: Track B — PTB-XL ───────────────────────────────────────────────
def slide8(prs):
    sl = blank(prs)
    header(sl, "Track B: Ensamble Heterogéneo sobre PTB-XL (Señal 1D)", 8)
    # Dataset info
    rect(sl, 0.25, 0.72, 9.5, 0.50, NAVY)
    txt(sl, "Dataset: PTB-XL — 21,799 ECGs de 12 derivaciones  |  5 superclases multi-etiqueta  |  Protocolo benchmark Strodthoff 2021",
        0.35, 0.78, 9.3, 0.36, size=11, bold=True, color=GOLD, align=PP_ALIGN.CENTER)
    # Class distribution cards
    classes = [
        ("NORM",  "9,514", "43.6%", RGBColor(0x27,0x7A,0x4A)),
        ("MI",    "5,469", "25.1%", RGBColor(0xC0,0x39,0x2B)),
        ("STTC",  "5,235", "24.0%", RGBColor(0xE6,0x8A,0x00)),
        ("CD",    "4,898", "22.5%", RGBColor(0x17,0x5F,0x9A)),
        ("HYP",   "2,649", "12.1%", RGBColor(0x6C,0x35,0x9A)),
    ]
    for i, (name, n, pct, col) in enumerate(classes):
        x = 0.25 + i*1.90
        rect(sl, x, 1.30, 1.75, 0.95, col)
        txt(sl, name, x, 1.35, 1.75, 0.35, size=14, bold=True,
            color=WHITE, align=PP_ALIGN.CENTER)
        txt(sl, n, x, 1.68, 1.75, 0.30, size=11.5, color=WHITE,
            align=PP_ALIGN.CENTER)
        txt(sl, pct, x, 1.95, 1.75, 0.26, size=10,
            color=RGBColor(0xDD,0xDD,0xDD), align=PP_ALIGN.CENTER)
    # Partition
    rect(sl, 0.25, 2.38, 9.5, 0.44, TBLALT)
    txt(sl, "Partición: Pliegues 1–8 → Entrenamiento (17,084)   |   Pliegue 9 → Validación (2,146)   |   Pliegue 10 → Prueba (2,158)",
        0.35, 2.44, 9.3, 0.30, size=11, color=DTEXT, align=PP_ALIGN.CENTER)
    # Models
    models = [
        ("XResNet1D-50", "7.5 M params", "CNN residual 1D — entrenada desde cero\nOneCycleLR, lr=1e-3, wd=1e-4"),
        ("XResNet1D-101","15.5 M params","Mayor profundidad → mejor representación\njerárquica de morfología ECG"),
        ("ECGFounder-LoRA","550K / 21.5M\n(2.6% entrenables)","Pre-entrenado en 10M+ ECGs (HuggingFace)\nLoRA rank=16 en capas SE de 20 BasicBlocks"),
    ]
    for i, (name, params, desc) in enumerate(models):
        x = 0.25 + i*3.25
        rect(sl, x, 2.92, 3.10, 1.98, WHITE)
        rect(sl, x, 2.92, 0.08, 1.98, MIDBLUE)
        txt(sl, name,   x+0.18, 2.97, 2.85, 0.32, size=11.5, bold=True, color=NAVY)
        txt(sl, params, x+0.18, 3.28, 2.85, 0.35, size=10, color=MIDBLUE)
        txt(sl, desc,   x+0.18, 3.60, 2.85, 1.20, size=10, color=DTEXT)
    # Ensemble note
    rect(sl, 0.25, 4.98, 9.5, 0.24, GOLD)
    txt(sl, "Ensamble: promedio ponderado — w_EF=0.40  |  w_X50=0.30  |  w_X101=0.30  — pesos optimizados en validación",
        0.35, 5.00, 9.3, 0.20, size=10, bold=True, color=NAVY, align=PP_ALIGN.CENTER)

# ── SLIDE 9: ECGFounder + LoRA ──────────────────────────────────────────────
def slide9(prs):
    sl = blank(prs)
    header(sl, "ECGFounder + LoRA: Fine-tuning Eficiente de Modelo de Fundación", 9)
    # Left — explanation
    rect(sl, 0.25, 0.72, 4.8, 4.40, TBLALT)
    rect(sl, 0.25, 0.72, 0.10, 4.40, NAVY)
    txt(sl, "ECGFounder", 0.50, 0.78, 4.4, 0.32, size=14, bold=True, color=NAVY)
    txt(sl, "21.5M parámetros\nPre-entrenado en > 10M ECGs (PKUDigitalHealth / HuggingFace)\nArquitectura: Transformer profundo con bloques BasicBlock + SE",
        0.50, 1.10, 4.5, 0.90, size=11, color=DTEXT)
    txt(sl, "Formulación LoRA:", 0.50, 2.08, 4.4, 0.28, size=11, bold=True, color=NAVY)
    txt(sl, "W  =  W₀  +  ΔW  =  W₀  +  B·A",
        0.50, 2.36, 4.4, 0.36, size=13, bold=True, color=NAVY, align=PP_ALIGN.CENTER)
    txt(sl, "B ∈ ℝ^(d×r),  A ∈ ℝ^(r×k),  r = 16  (rango)\nW₀ frozen — solo B y A se actualizan",
        0.50, 2.72, 4.4, 0.52, size=11, color=DTEXT, align=PP_ALIGN.CENTER)
    txt(sl, "Aplicación:", 0.50, 3.32, 4.4, 0.28, size=11, bold=True, color=NAVY)
    txt(sl, "Inyectado en se_fc1 y se_fc2 de los 20 BasicBlocks\n→ 40 pares LoRA  →  550K parámetros entrenables (2.6% del total)",
        0.50, 3.60, 4.4, 0.70, size=11, color=DTEXT)
    # Right — ablation table
    ablation = [
        ("LoRA rank = 8",   "277K  (1.3%)", "0.9168", "Bueno"),
        ("LoRA rank = 16 ★","550K  (2.6%)", "0.9177", "Óptimo"),
        ("Full unfreeze",   "13.9M (65%)",  "0.9120", "Catastrophic forgetting"),
    ]
    tbl = sl.shapes.add_table(len(ablation)+1, 4,
        Inches(5.3), Inches(0.72),
        Inches(4.45), Inches(2.00)).table
    tbl.columns[0].width = Inches(1.50)
    tbl.columns[1].width = Inches(1.10)
    tbl.columns[2].width = Inches(0.80)
    tbl.columns[3].width = Inches(1.05)
    tbl_header_row(tbl.rows[0].cells, ["Versión", "Params", "Val AUC", "Resultado"])
    for i, (ver, par, auc, res) in enumerate(ablation):
        bg = RGBColor(0xE8,0xF8,0xEC) if "★" in ver else (TBLALT if i%2==0 else WHITE)
        tbl_data_row(tbl.rows[i+1].cells, [ver, par, auc, res], bg=bg,
                     bold_col=0 if "★" in ver else None)
    # Key insight box
    rect(sl, 5.3, 2.90, 4.45, 2.22, RGBColor(0xFF,0xF8,0xE6))
    rect(sl, 5.3, 2.90, 0.10, 2.22, GOLD)
    txt(sl, "Hallazgo clave:", 5.52, 2.96, 4.1, 0.28, size=11, bold=True, color=AMBER)
    txt(sl,
        "Solo el 2.6% de parámetros entrenables (LoRA rank=16) "
        "supera al XResNet1D-101 entrenado desde cero con 15.5M parámetros.\n\n"
        "El fine-tuning completo (full unfreeze de una capa) provoca "
        "catastrophic forgetting: AUC cae de 0.9177 → 0.9120 en solo 3 épocas.",
        5.52, 3.26, 4.1, 1.76, size=10.5, color=DTEXT)

# ── SLIDE 10: Ensemble Results Progression ──────────────────────────────────
def slide10(prs):
    sl = blank(prs)
    header(sl, "Track B: Progresión de Resultados — Ensamble Heterogéneo", 10)
    rows = [
        ("XResNet1D-50  (baseline)",              "0.9174","0.9104","—"),
        ("XResNet1D-101",                          "0.9161","0.9128","—"),
        ("ECGFounder-LoRA (mejor individual)",     "0.9177","0.9176","—"),
        ("Ensamble Homogéneo  X50+X101  (60/40)",  "0.9213","0.9164","+0.004"),
        ("Ensamble Heterogéneo  EF+X50  (50/50)",  "0.9246","0.9225","+0.005 †"),
        ("Ensamble 3 Modelos  EF+X50+X101  (40/30/30) ★","0.9261","0.9243","+0.007 †"),
        ("Stacking-on-Ens + PTB-XL+ (HYP)","0.9293","0.9240","HYP: +0.018"),
    ]
    tbl = sl.shapes.add_table(len(rows)+1, 4,
        Inches(0.25), Inches(0.72),
        Inches(9.5), Inches(3.90)).table
    tbl.columns[0].width = Inches(4.60)
    tbl.columns[1].width = Inches(1.30)
    tbl.columns[2].width = Inches(1.30)
    tbl.columns[3].width = Inches(2.30)
    tbl_header_row(tbl.rows[0].cells,
                   ["Configuración", "Val AUC", "Test AUC", "Δ vs mejor individual"])
    for i, (conf, val, tst, delta) in enumerate(rows):
        is_best = "★" in conf
        bg = RGBColor(0xE8,0xF8,0xEC) if is_best else (TBLALT if i%2==0 else WHITE)
        bold_col = 2 if is_best else None
        tbl_data_row(tbl.rows[i+1].cells, [conf, val, tst, delta],
                     bg=bg, bold_col=bold_col)
    # Key finding
    rect(sl, 0.25, 4.72, 9.5, 0.50, RGBColor(0xE8,0xF0,0xF8))
    rect(sl, 0.25, 4.72, 0.10, 0.50, MIDBLUE)
    txt(sl,
        "Hallazgo: Diversidad arquitectónica > número de modelos. "
        "El ensamble heterogéneo (EF+X50) supera al homogéneo (X50+X101) "
        "por 0.006 AUC con el mismo número de modelos.  "
        "† Relativo al mejor modelo individual (ECGFounder-LoRA, 0.9176).",
        0.45, 4.76, 9.1, 0.42, size=10.5, color=DTEXT)

# ── SLIDE 11: SOTA Comparison ───────────────────────────────────────────────
def slide11(prs):
    sl = blank(prs)
    header(sl, "Comparación con el Estado del Arte — PTB-XL Benchmark", 11)
    rows = [
        ("LR (baseline)",                            "ML clásico",        "0.849", False),
        ("XResNet1D-50  (Strodthoff 2021)",           "CNN-1D",            "0.896", False),
        ("XResNet1D-101  (Strodthoff 2021)",          "CNN-1D",            "0.902", False),
        ("LSTM",                                      "Recurrente",        "0.907", False),
        ("Transformer  (Strodthoff 2021)",            "Atención",          "0.912", False),
        ("ST-MEM",                                    "Auto-supervisado",  "0.921", False),
        ("S4D-ECG  (Mehari & Strodthoff 2024)",       "Estado de estado",  "0.9244",False),
        ("Nuestro Ensamble 3 Modelos ★",              "Heterogéneo",       "0.9243",True),
    ]
    tbl = sl.shapes.add_table(len(rows)+1, 3,
        Inches(0.5), Inches(0.72),
        Inches(9.0), Inches(4.00)).table
    tbl.columns[0].width = Inches(5.0)
    tbl.columns[1].width = Inches(2.0)
    tbl.columns[2].width = Inches(2.0)
    tbl_header_row(tbl.rows[0].cells, ["Modelo", "Tipo", "Test AUC"])
    for i, (model, typ, auc, is_ours) in enumerate(rows):
        is_ref = "S4D" in model
        bg = RGBColor(0xE8,0xF8,0xEC) if is_ours else (RGBColor(0xFF,0xF8,0xE6) if is_ref else (TBLALT if i%2==0 else WHITE))
        bold_col = 2 if (is_ours or is_ref) else None
        tbl_data_row(tbl.rows[i+1].cells, [model, typ, auc], bg=bg, bold_col=bold_col)
    # Note
    rect(sl, 0.5, 4.82, 9.0, 0.40, TBLALT)
    txt(sl,
        "★  Diferencia de apenas 0.0001 AUC respecto a S4D-ECG. "
        "Nuestro sistema corre en GPU de consumo (GTX 1070 8GB).",
        0.65, 4.86, 8.7, 0.30, size=10.5, color=DTEXT)

# ── SLIDE 12: Clinical Feature Fusion ──────────────────────────────────────
def slide12(prs):
    sl = blank(prs)
    header(sl, "Fusión con Características Clínicas (PTB-XL+): Mejora Dirigida de HYP", 12)
    # Problem
    rect(sl, 0.25, 0.72, 9.5, 0.56, RGBColor(0xFD,0xF0,0xF0))
    rect(sl, 0.25, 0.72, 0.10, 0.56, RGBColor(0xC0,0x39,0x2B))
    txt(sl, "Problema: HYP es la clase más difícil (AUC 0.8615 en ensamble solo). "
        "El diagnóstico de hipertrofia ventricular depende de criterios de voltaje sutiles "
        "(Sokolow-Lyon, Cornell) que los modelos de señal no capturan explícitamente.",
        0.45, 0.76, 9.1, 0.44, size=11, color=DTEXT)
    # Solution
    rect(sl, 0.25, 1.38, 9.5, 0.80, TBLALT)
    rect(sl, 0.25, 1.38, 0.10, 0.80, MIDBLUE)
    txt(sl, "Solución — Stacking meta-learner:", 0.45, 1.44, 9.1, 0.28, size=11, bold=True, color=NAVY)
    txt(sl, "5 probs del ensamble  +  40 variables clínicas PTB-XL+ "
        "(amplitudes T/ST, duración QRS, voltajes Sokolow-Lyon: S_V1+R_V5>3.5mV, Cornell: R_aVL>1.1mV)  "
        "→  Regresión Logística L2 (C=0.1)",
        0.45, 1.70, 9.1, 0.44, size=11, color=DTEXT)
    # Results table
    res_rows = [
        ("Ensamble solo (baseline)", "0.8615", "0.9243"),
        ("Full fusion (15 probs + 40 clín.)", "0.8717", "0.9204"),
        ("Stacking-on-Ens (5 probs + 40 clín.) ★", "0.8797", "0.9240"),
    ]
    tbl = sl.shapes.add_table(len(res_rows)+1, 3,
        Inches(0.8), Inches(2.30),
        Inches(8.4), Inches(1.70)).table
    tbl.columns[0].width = Inches(5.0)
    tbl.columns[1].width = Inches(1.7)
    tbl.columns[2].width = Inches(1.7)
    tbl_header_row(tbl.rows[0].cells, ["Configuración", "HYP AUC", "Macro AUC"])
    for i, (conf, hyp, macro) in enumerate(res_rows):
        is_best = "★" in conf
        bg = RGBColor(0xE8,0xF8,0xEC) if is_best else (TBLALT if i%2==0 else WHITE)
        bold_col = 1 if is_best else None
        tbl_data_row(tbl.rows[i+1].cells, [conf, hyp, macro], bg=bg, bold_col=bold_col)
    # Note
    rect(sl, 0.25, 4.14, 9.5, 1.08, RGBColor(0xFF,0xF8,0xE6))
    rect(sl, 0.25, 4.14, 0.10, 1.08, GOLD)
    txt(sl, "Hallazgo clave:", 0.45, 4.18, 9.1, 0.26, size=11, bold=True, color=AMBER)
    txt(sl,
        "HYP AUC: 0.8615 → 0.8797  (+0.018)  sin degradar el AUC macro global (0.9240 vs. 0.9243 baseline).\n"
        "El meta-learner aprende a usar las características clínicas específicamente cuando el ensamble\n"
        "tiene confianza ambigua en HYP — complementariedad, no reemplazo.",
        0.45, 4.44, 9.1, 0.72, size=11, color=DTEXT)

# ── SLIDE 13: Interpretability ──────────────────────────────────────────────
def slide13(prs):
    sl = blank(prs)
    header(sl, "Interpretabilidad Clínica: Grad-CAM y Gradient×Input", 13)
    # Methods
    methods = [
        ("Grad-CAM\n(XResNet1D)",
         "H_c(t) = ReLU(Σ_k α_k^c · A_k(t))\nMapa de calor 1D: qué región temporal activa la decisión"),
        ("Gradient×Input\n(ECGFounder)",
         "G_c^(l)(t) = x^(l)(t) · ∂σ_c/∂x^(l)(t)\nAtribución por derivación y tiempo"),
        ("Integrated Gradients\n(referencia)",
         "Promedia gradientes desde señal nula hasta entrada\nSatisface completitud axiomática"),
    ]
    for i, (name, desc) in enumerate(methods):
        x = 0.25 + i*3.25
        rect(sl, x, 0.72, 3.1, 1.30, NAVY)
        txt(sl, name, x, 0.78, 3.1, 0.52, size=10.5, bold=True,
            color=GOLD, align=PP_ALIGN.CENTER)
        txt(sl, desc, x, 1.28, 3.1, 0.68, size=9.5,
            color=WHITE, align=PP_ALIGN.CENTER)
    # Clinical validation per class
    classes = [
        ("MI", RGBColor(0xC0,0x39,0x2B),
         "Atención en segmento ST y onda Q patológica\nen V1–V4 (territorio infarto anterior) ✓"),
        ("STTC", RGBColor(0xE6,0x8A,0x00),
         "Énfasis en morfología ST y onda T\n(marcadores definitorios de esta clase) ✓"),
        ("CD", RGBColor(0x17,0x5F,0x9A),
         "Resalta ancho del complejo QRS\n(conducción enlentecida = ensanchamiento) ✓"),
        ("HYP", RGBColor(0x6C,0x35,0x9A),
         "Amplitud onda R en I, aVL, V5, V6\n(criterios Sokolow-Lyon y Cornell) ✓"),
        ("NORM", RGBColor(0x27,0x7A,0x4A),
         "Distribución uniforme sin\nregiones predominantes ✓"),
    ]
    for i, (name, col, desc) in enumerate(classes):
        x = 0.25 + i*1.90
        rect(sl, x, 2.14, 1.75, 0.38, col)
        txt(sl, name, x, 2.18, 1.75, 0.28, size=11, bold=True,
            color=WHITE, align=PP_ALIGN.CENTER)
        txt(sl, desc, x, 2.54, 1.75, 1.00, size=9.5,
            color=DTEXT, align=PP_ALIGN.CENTER)
    # Conclusion
    rect(sl, 0.25, 3.68, 9.5, 1.44, RGBColor(0xE8,0xF0,0xF8))
    rect(sl, 0.25, 3.68, 0.10, 1.44, MIDBLUE)
    txt(sl, "Validación clínica de los mapas de calor:", 0.45, 3.74, 9.1, 0.28,
        size=11, bold=True, color=NAVY)
    txt(sl,
        "Los cuatro métodos (Grad-CAM, Gradient×Input, Integrated Gradients, Saliency) coinciden en "
        "identificar las mismas regiones morfológicas relevantes para cada clase diagnóstica. "
        "Esta coherencia con el conocimiento cardíaco establecido valida que los modelos han aprendido "
        "patrones morfológicos genuinos del ECG — no artefactos estadísticos — aumentando la confianza "
        "en su aplicabilidad clínica y la aceptabilidad regulatoria (FDA, CE).",
        0.45, 4.02, 9.1, 1.04, size=11, color=DTEXT)

# ── SLIDE 14: Web Classifier ────────────────────────────────────────────────
def slide14(prs):
    sl = blank(prs)
    header(sl, "Prueba de Concepto: Clasificador Web (Kardia → Diagnóstico)", 14)
    # Flow steps
    steps = [
        ("1", "ECG\nKardia"),
        ("2", "PDF\nExportado"),
        ("3", "Subida\nal Web"),
        ("4", "Extracción\n6 PNGs"),
        ("5", "ConvNeXt\n+ Atención"),
        ("6", "Dashboard\nResultado"),
    ]
    for i, (num, label) in enumerate(steps):
        x = 0.15 + i*1.65
        col = MIDBLUE if i < 3 else (NAVY if i < 5 else GREEN)
        rect(sl, x, 0.72, 1.45, 1.00, col)
        txt(sl, num,   x, 0.76, 1.45, 0.28, size=14, bold=True,
            color=GOLD, align=PP_ALIGN.CENTER)
        txt(sl, label, x, 1.00, 1.45, 0.65, size=10,
            color=WHITE, align=PP_ALIGN.CENTER)
        if i < len(steps)-1:
            txt(sl, "→", x+1.45, 0.98, 0.20, 0.50, size=14, bold=True,
                color=GOLD, align=PP_ALIGN.CENTER)
    # Tech stack left
    rect(sl, 0.25, 1.88, 4.6, 3.04, TBLALT)
    rect(sl, 0.25, 1.88, 4.6, 0.32, LTNAVY)
    txt(sl, "Stack Tecnológico", 0.35, 1.92, 4.4, 0.24,
        size=11, bold=True, color=WHITE)
    stack = [
        ("Backend",   "FastAPI + SQLAlchemy 2.0 async + PyMuPDF"),
        ("Frontend",  "React 18 + TailwindCSS + Vite"),
        ("ML",        "PyTorch — ConvNeXt-Tiny + Attention Pooling"),
        ("DB",        "PostgreSQL 16 (historial de ECGs)"),
        ("Deploy",    "Docker Compose — 3 servicios"),
        ("Modelo",    "ecg_classifier_v6.6.0.pt  (test AUC=0.9356)"),
    ]
    for i, (k, v) in enumerate(stack):
        txt(sl, k+":", 0.40, 2.28 + i*0.44, 1.10, 0.38,
            size=10.5, bold=True, color=NAVY)
        txt(sl, v, 1.52, 2.28 + i*0.44, 3.20, 0.38,
            size=10.5, color=DTEXT)
    # Status box right
    rect(sl, 5.15, 1.88, 4.6, 3.04, WHITE)
    rect(sl, 5.15, 1.88, 0.10, 3.04, GREEN)
    txt(sl, "Estado del Sistema", 5.35, 1.94, 4.3, 0.28,
        size=11, bold=True, color=NAVY)
    status = [
        "✅  Backend completamente funcional",
        "✅  Frontend con dashboard de ECGs",
        "✅  Pipeline PDF → 6 PNGs → inferencia",
        "✅  PostgreSQL con historial de pacientes",
        "✅  docker compose up --build  operativo",
        "✅  API docs: http://localhost:8000/docs",
        "✅  UI:        http://localhost:3000",
    ]
    for i, s in enumerate(status):
        txt(sl, s, 5.35, 2.28 + i*0.37, 4.3, 0.34,
            size=10.5, color=DTEXT)

# ── SLIDE 15: Thesis Status ──────────────────────────────────────────────────
def slide15(prs):
    sl = blank(prs)
    header(sl, "Estado de la Tesis Doctoral", 15)
    # Title box
    rect(sl, 0.25, 0.72, 9.5, 0.56, NAVY)
    txt(sl, '"Ensamble Heterogéneo de Modelos Convolucionales y de Fundación para Clasificación Multi-etiqueta de ECG en PTB-XL"',
        0.40, 0.78, 9.2, 0.44, size=11.5, bold=True, color=GOLD, align=PP_ALIGN.CENTER)
    # Chapters table
    chapters = [
        ("Capítulo 1", "Generalidades — Intro, Planteamiento, Hipótesis, Objetivos", "✅ Completo"),
        ("Capítulo 2", "Marco Teórico — ECG, Deep Learning, Modelos de Fundación, LoRA", "✅ Completo"),
        ("Capítulo 3", "Metodología — PTB-XL, Preprocesamiento, XResNet1D, ECGFounder, Ensamble", "✅ Completo"),
        ("Capítulo 4", "Resultados y Discusión — Tablas, Figuras, Comparación SOTA, Interpretabilidad", "✅ Completo"),
        ("Capítulo 5", "Conclusiones — Contribuciones, Limitaciones, Trabajo Futuro", "✅ Completo"),
        ("Apéndice A", "Configuración Experimental Completa — Hiperparámetros y reproducibilidad", "✅ Completo"),
    ]
    tbl = sl.shapes.add_table(len(chapters)+1, 3,
        Inches(0.25), Inches(1.38),
        Inches(9.5), Inches(3.20)).table
    tbl.columns[0].width = Inches(1.30)
    tbl.columns[1].width = Inches(6.70)
    tbl.columns[2].width = Inches(1.50)
    tbl_header_row(tbl.rows[0].cells, ["Capítulo", "Contenido", "Estado"])
    for i, (cap, cont, est) in enumerate(chapters):
        bg = TBLALT if i%2==0 else WHITE
        for j, cell in enumerate(tbl.rows[i+1].cells):
            cell.fill.solid()
            cell.fill.fore_color.rgb = bg
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j != 1 else PP_ALIGN.LEFT
            run = p.add_run()
            run.text = [cap, cont, est][j]
            run.font.size = Pt(10.5)
            run.font.color.rgb = GREEN if j==2 else DTEXT
            run.font.bold = j==2
    # Overall status
    rect(sl, 0.25, 4.68, 9.5, 0.54, RGBColor(0xE6,0xF4,0xEA))
    rect(sl, 0.25, 4.68, 0.10, 0.54, GREEN)
    txt(sl, "✅  BORRADOR COMPLETO DE TESIS — 5 capítulos + apéndice — sujeto a revisión y aprobación del comité tutorial.",
        0.45, 4.74, 9.1, 0.40, size=11.5, bold=True, color=RGBColor(0x0D,0x50,0x28))

# ── SLIDE 16: Paper Status ──────────────────────────────────────────────────
def slide16(prs):
    sl = blank(prs)
    header(sl, 'Artículo Científico en Preparación — IEEE JBHI (Q1)', 16)
    # Paper title
    rect(sl, 0.25, 0.72, 9.5, 0.52, TBLALT)
    rect(sl, 0.25, 0.72, 0.10, 0.52, NAVY)
    txt(sl, '"Heterogeneous Ensemble of Convolutional and Foundation Models for Multi-label ECG Classification on PTB-XL"',
        0.45, 0.76, 9.1, 0.40, size=11, bold=True, color=NAVY)
    # Journal info
    txt(sl, "IEEE Journal of Biomedical and Health Informatics (JBHI)  |  Q1  |  Factor de impacto ~7.0",
        0.25, 1.30, 9.5, 0.28, size=10.5, color=MIDBLUE, align=PP_ALIGN.CENTER)
    # Sections left
    sections = [
        ("✅", "Abstract — resultados clave y contribuciones"),
        ("✅", "Introduction — 4 contribuciones explícitas"),
        ("✅", "Related Work — supervisado, SSL, fundación, ensamble, estado de estado"),
        ("✅", "Dataset & Preprocessing"),
        ("✅", "Methods — XResNet1D, ECGFounder+LoRA, Ensemble, Stacking"),
        ("✅", "Experimental Setup"),
        ("✅", "Results — todas las tablas y figuras"),
        ("✅", "Discussion — complementariedad, eficiencia LoRA, HYP, limitaciones"),
        ("✅", "Conclusion"),
    ]
    for i, (ico, sec) in enumerate(sections):
        txt(sl, ico + "  " + sec, 0.35, 1.68 + i*0.34, 5.8, 0.30,
            size=10.5, color=DTEXT)
    # Contributions box
    rect(sl, 6.3, 1.68, 3.45, 3.08, RGBColor(0xFF,0xF8,0xE6))
    rect(sl, 6.3, 1.68, 0.10, 3.08, GOLD)
    txt(sl, "4 Contribuciones clave:", 6.50, 1.74, 3.1, 0.28,
        size=11, bold=True, color=AMBER)
    contribs = [
        "1. 1ª comparación sistemática\n   ensemble homogéneo vs.\n   heterogéneo en PTB-XL",
        "2. Fine-tuning eficiente\n   ECGFounder via LoRA\n   (550K params, test AUC 0.9176)",
        "3. Ensamble 3 modelos iguala\n   referencia S4D-ECG\n   (test AUC 0.9243)",
        "4. Stacking PTB-XL+ mejora\n   HYP en +0.018 AUC\n   sin degradar macro",
    ]
    for i, c in enumerate(contribs):
        txt(sl, c, 6.50, 2.08 + i*0.68, 3.1, 0.62, size=9.5, color=DTEXT)
    # Systematic review note
    rect(sl, 0.25, 4.80, 9.5, 0.42, TBLALT)
    txt(sl, "Revisión sistemática: 971 registros identificados → 66 estudios incluidos (PRISMA flow, PubMed / IEEE / ScienceDirect / arXiv / PhysioNet)",
        0.40, 4.84, 9.2, 0.30, size=10.5, color=DTEXT, align=PP_ALIGN.CENTER)

# ── SLIDE 17: Next Steps ────────────────────────────────────────────────────
def slide17(prs):
    sl = blank(prs)
    header(sl, "Próximos Pasos: 7mo y 8vo Semestre", 17)
    # 7th semester
    rect(sl, 0.25, 0.72, 4.6, 4.42, TBLALT)
    rect(sl, 0.25, 0.72, 4.6, 0.36, MIDBLUE)
    txt(sl, "7mo Semestre — Corto Plazo", 0.35, 0.76, 4.4, 0.26,
        size=11, bold=True, color=WHITE)
    s7 = [
        ("1.", "Validación clínica externa", "ECGs Kardia reales (fuera del conjunto de entrenamiento)"),
        ("2.", "Multi-label en Track A", "Extender clasificador 2D: binario → 5 superclases"),
        ("3.", "Mejorar HYP (opcional)", "Staged fine-tuning ECGFounder — gradual unfreeze"),
        ("4.", "Test-Time Augmentation", "Mejorar confiabilidad en casos borderline"),
        ("5.", "Envío artículo JBHI", "Revisión final y preparación para envío formal"),
    ]
    for i, (num, title, desc) in enumerate(s7):
        y = 1.18 + i*0.74
        txt(sl, num, 0.35, y, 0.28, 0.28, size=13, bold=True, color=MIDBLUE)
        txt(sl, title, 0.65, y, 4.0, 0.28, size=11, bold=True, color=NAVY)
        txt(sl, desc, 0.65, y+0.28, 4.0, 0.38, size=10, color=DTEXT)
    # 8th semester
    rect(sl, 5.15, 0.72, 4.6, 4.42, WHITE)
    rect(sl, 5.15, 0.72, 4.6, 0.36, NAVY)
    txt(sl, "8vo Semestre — Mediano Plazo", 5.25, 0.76, 4.4, 0.26,
        size=11, bold=True, color=WHITE)
    s8 = [
        ("6.", "Integración Track A + B", "Sistema unificado: Kardia 2D + PTB-XL 1D"),
        ("7.", "Redacción final de tesis", "Incorporar retroalimentación del comité"),
        ("8.", "Validación clínica formal", "Hospital colaborador — casos reales"),
        ("9.", "Examen Predoctoral", "Preparación y presentación"),
    ]
    for i, (num, title, desc) in enumerate(s8):
        y = 1.18 + i*0.90
        txt(sl, num, 5.25, y, 0.28, 0.28, size=13, bold=True, color=NAVY)
        txt(sl, title, 5.55, y, 4.0, 0.28, size=11, bold=True, color=NAVY)
        txt(sl, desc, 5.55, y+0.28, 4.0, 0.38, size=10, color=DTEXT)
    # Optional target note
    rect(sl, 5.15, 4.52, 4.6, 0.52, RGBColor(0xFF,0xF8,0xE6))
    txt(sl, "⏳ Meta opcional: AUC ≥ 0.930\n(match Strodthoff benchmark) — baja prioridad",
        5.25, 4.56, 4.4, 0.42, size=10, color=AMBER)

# ── SLIDE 18: Contributions Summary ────────────────────────────────────────
def slide18(prs):
    sl = blank(prs)
    header(sl, "Resumen de Contribuciones del Periodo", 18)
    # Achieved
    rect(sl, 0.25, 0.72, 5.65, 4.42, RGBColor(0xE6,0xF4,0xEA))
    rect(sl, 0.25, 0.72, 5.65, 0.36, GREEN)
    txt(sl, "✅  ALCANZADO", 0.40, 0.76, 5.3, 0.26, size=12, bold=True, color=WHITE)
    achieved = [
        "Ensamble heterogéneo ECGFounder-LoRA + XResNet1D → test AUC=0.9243",
        "Fine-tuning eficiente con LoRA: 550K params = 2.6% del modelo",
        "Búsqueda de pesos óptimos de ensamble (pesos 40/30/30)",
        "Fusión PTB-XL+ → HYP AUC de 0.8615 → 0.8797 (+0.018)",
        "Interpretabilidad clínica coherente (Grad-CAM + Gradient×Input)",
        "Clasificador 2D Kardia → test AUC=0.9356, Recall=0.930",
        "Prueba de concepto web completamente desplegada (Docker)",
        "Tesis completa — borrador 5 capítulos + apéndice",
        "Paper JBHI completo — borrador listo para envío",
        "Revisión sistemática: 66 papers (PRISMA flow)",
    ]
    for i, item in enumerate(achieved):
        txt(sl, "✅  " + item, 0.40, 1.18 + i*0.39, 5.35, 0.36,
            size=10.5, color=DTEXT)
    # Pending
    rect(sl, 6.1, 0.72, 3.65, 4.42, WHITE)
    rect(sl, 6.1, 0.72, 3.65, 0.36, AMBER)
    txt(sl, "⏳  PENDIENTE", 6.25, 0.76, 3.3, 0.26, size=12, bold=True, color=WHITE)
    pending = [
        "Validación clínica externa\n(ECGs Kardia reales)",
        "Envío formal del artículo\na IEEE JBHI",
        "Integración Track A + B\nsistema unificado",
        "Redacción final de tesis\n(post-retroalimentación comité)",
        "Examen Predoctoral",
    ]
    for i, item in enumerate(pending):
        y = 1.18 + i*0.80
        txt(sl, "⏳  " + item, 6.25, y, 3.3, 0.68, size=10.5, color=DTEXT)

# ── SLIDE 19: Conclusions ───────────────────────────────────────────────────
def slide19(prs):
    sl = blank(prs)
    sl.background.fill.solid()
    sl.background.fill.fore_color.rgb = NAVY
    rect(sl, 0, 0, 10, 0.18, GOLD)
    txt(sl, "Conclusiones", 0.3, 0.26, 9.4, 0.46,
        size=28, bold=True, color=WHITE, align=PP_ALIGN.CENTER)
    conclusions = [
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
    ]
    for i, (num, title, body) in enumerate(conclusions):
        y = 0.86 + i*0.86
        rect(sl, 0.25, y, 0.44, 0.70, GOLD)
        txt(sl, num, 0.25, y+0.10, 0.44, 0.50, size=18, bold=True,
            color=NAVY, align=PP_ALIGN.CENTER)
        txt(sl, title, 0.80, y+0.04, 2.60, 0.28, size=11, bold=True, color=GOLD)
        txt(sl, body, 0.80, y+0.32, 8.90, 0.44, size=10.5, color=WHITE)
    rect(sl, 0, 5.30, 10, 0.325, RGBColor(0x0D, 0x20, 0x36))
    txt(sl, "CICATA Legaria — IPN  |  Doctorado en Tecnología Avanzada  |  Daniel Barrera Hernández",
        0.15, 5.33, 9.6, 0.26, size=9, color=GOLD, align=PP_ALIGN.CENTER)

# ── Main ─────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os
    out_path = r"F:\dbh\repos\ml_ecg_cvd_detection\tesis\comite_tutorial_avance.pptx"
    prs = new_prs()
    slide1(prs)
    slide2(prs)
    slide3(prs)
    slide4(prs)
    slide5(prs)
    slide6(prs)
    slide7(prs)
    slide8(prs)
    slide9(prs)
    slide10(prs)
    slide11(prs)
    slide12(prs)
    slide13(prs)
    slide14(prs)
    slide15(prs)
    slide16(prs)
    slide17(prs)
    slide18(prs)
    slide19(prs)
    prs.save(out_path)
    print(f"Saved: {out_path}")
    print(f"Slides: {len(prs.slides)}")
