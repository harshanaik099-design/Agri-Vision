import base64
import html
import io
import os
import re
from pathlib import Path

import numpy as np
import streamlit as st
from groq import Groq
from PIL import Image
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image as RLImage,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Keep the Groq vision model name in one place so it is easy to update.
# Check current models at: https://console.groq.com/docs/models
GROQ_VISION_MODEL = os.environ.get("GROQ_VISION_MODEL", "qwen/qwen3.8-27b")
VISION_FALLBACK_MODELS = [
    GROQ_VISION_MODEL,
    "meta-models/muse-spark-open",
]
TEXT_FALLBACK_MODEL = "llama-3.3-70b-versatile"
SAMPLE_IMAGE_PATH = Path(__file__).parent / "samples" / "tomato_early_blight.jpg"


def analyze_leaf_pixels(image: Image.Image):
    """Compute pixel stats, leaf health ratios, grayscale view, and a stress highlight map."""
    rgb_image = image.convert("RGB")
    width, height = rgb_image.size
    total_pixels = width * height

    arr = np.array(rgb_image, dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]

    avg_r, avg_g, avg_b = float(r.mean()), float(g.mean()), float(b.mean())

    # Simple color-based vegetation & stress masks
    # Healthy green: green channel clearly exceeds red and blue
    healthy_mask = (g > r * 1.08) & (g > b * 1.08) & (g > 40)

    # Chlorosis (yellowing): high red & green, lower blue
    yellow_mask = (r > 110) & (g > 100) & (b < 95) & (np.abs(r - g) < 55) & (~healthy_mask)

    # Necrosis / brown-dark spots: red > green > blue or dark spots on leaf
    brown_mask = (
        ((r > g) & (g >= b) & (r > 55) & (r < 190) & (b < 110) & (~yellow_mask))
        | ((r < 65) & (g < 65) & (b < 65) & ((r + g + b) > 25))
    )

    leaf_pixels = int(np.sum(healthy_mask | yellow_mask | brown_mask))
    denom = leaf_pixels if leaf_pixels > 0 else total_pixels

    healthy_pct = (np.sum(healthy_mask) / denom) * 100.0
    yellow_pct = (np.sum(yellow_mask) / denom) * 100.0
    brown_pct = (np.sum(brown_mask) / denom) * 100.0
    severity_pct = min(100.0, yellow_pct + brown_pct)

    if severity_pct < 10:
        status = "Healthy"
    elif severity_pct < 25:
        status = "Mild Stress"
    elif severity_pct < 50:
        status = "Moderate Disease"
    else:
        status = "Severe Infection"

    # Build a visual disease/stress highlight map
    highlight = (arr * 0.45).astype(np.uint8)
    highlight[healthy_mask] = [46, 160, 67]   # Green = healthy tissue
    highlight[yellow_mask] = [245, 196, 0]   # Yellow = chlorosis/stress
    highlight[brown_mask] = [220, 53, 69]    # Red = necrotic/spotted tissue

    highlight_image = Image.fromarray(highlight)
    grayscale_image = rgb_image.convert("L")

    metrics = {
        "width": width,
        "height": height,
        "total_pixels": total_pixels,
        "avg_rgb": (avg_r, avg_g, avg_b),
        "healthy_pct": healthy_pct,
        "yellow_pct": yellow_pct,
        "brown_pct": brown_pct,
        "severity_pct": severity_pct,
        "status": status,
    }
    return metrics, highlight_image, grayscale_image


def encode_image_base64(image: Image.Image, max_size: int = 1024) -> str:
    """Resize image if large and encode as base64 JPEG for Groq Vision."""
    rgb = image.convert("RGB")
    rgb.thumbnail((max_size, max_size))
    buffer = io.BytesIO()
    rgb.save(buffer, format="JPEG", quality=88)
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def diagnose_plant_disease(
    image: Image.Image, metrics: dict, crop_hint: str, api_key: str, model_name: str
) -> str:
    """Send the leaf image and pixel metrics to Groq Vision for disease analysis."""
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is missing. Enter it in the sidebar or set the GROQ_API_KEY environment variable."
        )

    b64_img = encode_image_base64(image)
    crop_text = crop_hint.strip() if crop_hint.strip() else "Auto-detect from image"

    prompt = (
        "You are an expert agricultural plant pathologist. Analyze this plant/leaf image.\n\n"
        f"Context from user & pixel analysis:\n"
        f"- Crop / Plant Hint: {crop_text}\n"
        f"- Healthy Green Ratio: {metrics['healthy_pct']:.1f}%\n"
        f"- Yellowing (Chlorosis) Ratio: {metrics['yellow_pct']:.1f}%\n"
        f"- Brown/Necrotic Spot Ratio: {metrics['brown_pct']:.1f}%\n"
        f"- Estimated Affected Area: {metrics['severity_pct']:.1f}% ({metrics['status']})\n\n"
        "Provide a clear, practical report with these sections:\n"
        "1. **Plant / Crop Identification**\n"
        "2. **Disease / Condition Diagnosis** (state if Healthy, or name the most likely disease & confidence level)\n"
        "3. **Visible Symptoms**\n"
        "4. **Likely Causes** (fungal, bacterial, viral, pest, or nutrient deficiency)\n"
        "5. **Treatment Plan** (Organic/Natural remedies and Chemical/Fungicide options)\n"
        "6. **Prevention Tips**"
    )

    client = Groq(api_key=api_key)

    # Try selected vision model, then fallback vision models, then text-only fallback
    candidates = [model_name] + [m for m in VISION_FALLBACK_MODELS if m != model_name]
    last_error = None

    for candidate in candidates:
        try:
            response = client.chat.completions.create(
                model=candidate,
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                            },
                        ],
                    }
                ],
                temperature=0.3,
                max_tokens=900,
            )
            return response.choices[0].message.content
        except Exception as exc:
            last_error = exc
            if "model_not_found" not in str(exc) and "404" not in str(exc):
                raise

    # Text-only fallback using computed leaf metrics if no vision model is accessible
    try:
        response = client.chat.completions.create(
            model=TEXT_FALLBACK_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=900,
        )
        return (
            f"*Note: Vision models were unavailable on this API key; analysis is based on leaf pixel metrics using `{TEXT_FALLBACK_MODEL}`.*\n\n"
            + response.choices[0].message.content
        )
    except Exception:
        raise last_error


def _md_inline_to_rl(text: str) -> str:
    """Convert basic markdown bold/italic/code to ReportLab XML tags safely."""
    escaped = html.escape(text)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"\*(.+?)\*", r"<i>\1</i>", escaped)
    escaped = re.sub(r"`(.+?)`", r"<font name='Courier'>\1</font>", escaped)
    return escaped


def build_pdf_report(
    filename: str,
    metrics: dict,
    diagnosis_md: str,
    original_img: Image.Image,
    highlight_img: Image.Image,
) -> bytes:
    """Generate a formatted PDF report with metrics, leaf images, and AI diagnosis."""
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        rightMargin=0.6 * inch,
        leftMargin=0.6 * inch,
        topMargin=0.6 * inch,
        bottomMargin=0.6 * inch,
    )

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "AgriTitle",
        parent=styles["Title"],
        fontSize=18,
        textColor=colors.HexColor("#1B5E20"),
        spaceAfter=6,
    )
    h2_style = ParagraphStyle(
        "AgriH2",
        parent=styles["Heading2"],
        fontSize=12,
        textColor=colors.HexColor("#2E7D32"),
        spaceBefore=10,
        spaceAfter=4,
    )
    body_style = ParagraphStyle(
        "AgriBody",
        parent=styles["BodyText"],
        fontSize=10,
        leading=14,
        spaceAfter=4,
    )
    bullet_style = ParagraphStyle(
        "AgriBullet",
        parent=body_style,
        leftIndent=16,
        bulletIndent=6,
    )

    story = [
        Paragraph("AgriVision AI — Plant Disease Analysis Report", title_style),
        Paragraph(f"<b>Analyzed File:</b> {html.escape(filename)}", body_style),
        Spacer(1, 8),
    ]

    # Metrics summary table
    table_data = [
        ["Metric", "Value", "Metric", "Value"],
        [
            "Dimensions",
            f"{metrics['width']} x {metrics['height']} px",
            "Health Status",
            metrics["status"],
        ],
        [
            "Healthy Green",
            f"{metrics['healthy_pct']:.1f}%",
            "Yellowing (Chlorosis)",
            f"{metrics['yellow_pct']:.1f}%",
        ],
        [
            "Necrotic / Spots",
            f"{metrics['brown_pct']:.1f}%",
            "Estimated Severity",
            f"{metrics['severity_pct']:.1f}%",
        ],
    ]
    metrics_table = Table(table_data, colWidths=[1.5 * inch, 1.9 * inch, 1.7 * inch, 1.9 * inch])
    metrics_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2E7D32")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F4F8F4")),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#C8E6C9")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([metrics_table, Spacer(1, 12)])

    # Side-by-side images
    def _to_rl_img(pil_img: Image.Image, max_w: float = 3.1 * inch, max_h: float = 2.2 * inch):
        rgb = pil_img.convert("RGB")
        rgb.thumbnail((600, 600))
        img_buf = io.BytesIO()
        rgb.save(img_buf, format="JPEG", quality=85)
        img_buf.seek(0)
        w, h = rgb.size
        scale = min(max_w / w, max_h / h)
        return RLImage(img_buf, width=w * scale, height=h * scale)

    img_table = Table(
        [
            [
                Paragraph("<b>Original Leaf Image</b>", body_style),
                Paragraph("<b>Stress &amp; Lesion Map</b>", body_style),
            ],
            [_to_rl_img(original_img), _to_rl_img(highlight_img)],
        ],
        colWidths=[3.5 * inch, 3.5 * inch],
    )
    img_table.setStyle(
        TableStyle(
            [
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([img_table, Spacer(1, 12)])

    # Parse markdown diagnosis into clean PDF paragraphs
    for raw_line in diagnosis_md.splitlines():
        line = raw_line.strip()
        if not line:
            story.append(Spacer(1, 4))
            continue
        if line.startswith("### ") or line.startswith("## ") or line.startswith("# "):
            heading_text = line.lstrip("#").strip()
            story.append(Paragraph(_md_inline_to_rl(heading_text), h2_style))
        elif line.startswith("- ") or line.startswith("* "):
            bullet_text = line[2:].strip()
            story.append(Paragraph(f"• {_md_inline_to_rl(bullet_text)}", bullet_style))
        else:
            story.append(Paragraph(_md_inline_to_rl(line), body_style))

    doc.build(story)
    return buffer.getvalue()


# --- Streamlit UI ---
st.set_page_config(
    page_title="AgriVision AI | Plant Health",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# API key is read securely from Streamlit Secrets or the deployment environment.
# Streamlit Cloud: App -> Settings -> Secrets
try:
    GROQ_API_KEY = st.secrets.get("GROQ_API_KEY", "")
except Exception:
    GROQ_API_KEY = ""

GROQ_API_KEY = GROQ_API_KEY or os.environ.get("GROQ_API_KEY", "")
MODEL_NAME = os.environ.get("GROQ_VISION_MODEL", GROQ_VISION_MODEL)

st.markdown(
    """
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/css/bootstrap.min.css"
          rel="stylesheet">
    <link rel="preconnect" href="https://fonts.googleapis.com">
    <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
    <link href="https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&display=swap"
          rel="stylesheet">
    <style>
    :root {
        --agri-green: #176b45;
        --agri-green-dark: #104c35;
        --agri-blue: #2878c7;
        --agri-blue-dark: #175da5;
        --agri-ink: #172b3a;
        --agri-muted: #6b7c89;
        --agri-line: #e5edf0;
        --agri-bg: #f5f9f8;
    }
    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background:
          radial-gradient(circle at 88% 3%, rgba(40,120,199,.08), transparent 25%),
          linear-gradient(180deg, #f7fbfa 0%, #f3f8f7 100%);
        color: var(--agri-ink);
    }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stSidebar"] { display: none; }
    .block-container {
        max-width: 1440px;
        padding-top: 1.6rem;
        padding-bottom: 3rem;
    }
    .agri-topbar {
        display:flex; align-items:center; justify-content:space-between;
        gap:16px; padding:13px 18px; margin-bottom:25px;
        background:rgba(255,255,255,.92); border:1px solid var(--agri-line);
        border-radius:18px; box-shadow:0 8px 28px rgba(28,64,78,.05);
    }
    .agri-brand { display:flex; align-items:center; gap:11px; }
    .agri-logo {
        width:43px; height:43px; display:grid; place-items:center;
        border-radius:14px; color:white; font-size:23px;
        background:linear-gradient(135deg,var(--agri-green),#2e9a6b);
    }
    .agri-brand-name { font-weight:800; font-size:20px; color:var(--agri-green-dark); }
    .agri-brand-sub { color:var(--agri-muted); font-size:11px; letter-spacing:1.5px; }
    .agri-status {
        border-radius:30px; padding:7px 12px; color:#176b45;
        background:#e8f6ee; font-size:12px; font-weight:700;
    }
    .hero {
        padding:30px 32px; margin-bottom:22px; border-radius:22px;
        color:white; background:linear-gradient(115deg,#104c35 0%,#176b55 48%,#2878c7 100%);
        box-shadow:0 14px 34px rgba(25,91,91,.16);
        position:relative; overflow:hidden;
    }
    .hero:after {
        content:'🌿'; position:absolute; right:35px; top:8px;
        font-size:110px; opacity:.12; transform:rotate(-18deg);
    }
    .hero-kicker { font-size:12px; font-weight:700; letter-spacing:2px; opacity:.82; }
    .hero h1 { font-size:clamp(27px,3vw,40px); line-height:1.15; font-weight:800; margin:9px 0; }
    .hero p { max-width:720px; color:rgba(255,255,255,.84); margin:0; font-size:15px; }
    .section-heading {
        font-size:19px; font-weight:800; color:var(--agri-ink);
        margin:24px 0 13px;
    }
    .section-caption { color:var(--agri-muted); font-size:13px; margin-top:-8px; margin-bottom:14px; }
    .metric-card {
        background:#fff; border:1px solid var(--agri-line); border-radius:17px;
        padding:17px 18px; min-height:112px;
        box-shadow:0 7px 22px rgba(28,64,78,.045);
    }
    .metric-label { color:var(--agri-muted); font-size:12px; font-weight:600; }
    .metric-value { color:var(--agri-ink); font-size:26px; font-weight:800; margin-top:7px; }
    .metric-note { color:var(--agri-muted); font-size:11px; margin-top:1px; }
    .metric-green { border-top:4px solid #35a66b; }
    .metric-yellow { border-top:4px solid #e6b93f; }
    .metric-red { border-top:4px solid #df6b65; }
    .metric-blue { border-top:4px solid #3989d5; }
    .panel {
        background:#fff; border:1px solid var(--agri-line); border-radius:18px;
        padding:18px; box-shadow:0 7px 22px rgba(28,64,78,.045);
    }
    .legend-row { display:flex; flex-wrap:wrap; gap:16px; color:var(--agri-muted); font-size:12px; }
    .legend-dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:5px; }
    .upload-note { color:var(--agri-muted); font-size:12px; margin-top:5px; }
    div.stButton > button {
        border:0; border-radius:12px; min-height:47px; padding:0 22px;
        color:#fff; font-weight:700;
        background:linear-gradient(100deg,#2478c7,#1762ae);
        box-shadow:0 7px 18px rgba(40,120,199,.2);
    }
    div.stButton > button:hover {
        color:#fff; border:0; background:linear-gradient(100deg,#1762ae,#104c8e);
    }
    div.stDownloadButton > button {
        border-radius:11px; border:1px solid #c8dced; color:#175da5;
        background:#edf6ff; font-weight:700;
    }
    [data-testid="stFileUploader"] {
        background:#f7fbff; border:1px dashed #9bbfe0;
        border-radius:14px; padding:10px;
    }
    [data-testid="stRadio"] label { font-weight:600; }
    [data-testid="stImage"] img { border-radius:13px; }
    .footer {
        text-align:center; color:#84939d; font-size:11px;
        padding:25px 0 5px;
    }
    @media (max-width: 700px) {
        .block-container { padding-left:1rem; padding-right:1rem; }
        .hero { padding:23px 20px; }
        .hero:after { right:10px; font-size:70px; }
        .agri-status { display:none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="agri-topbar">
      <div class="agri-brand">
        <div class="agri-logo">🌱</div>
        <div>
          <div class="agri-brand-name">AgriVision AI</div>
          <div class="agri-brand-sub">SMART PLANT HEALTH PLATFORM</div>
        </div>
      </div>
      <div class="agri-status">● AI-POWERED AGRICULTURE</div>
    </div>
    <div class="hero">
      <div class="hero-kicker">INTELLIGENT CROP CARE</div>
      <h1>See the health of every leaf.</h1>
      <p>Analyze plant images, visualize stressed regions, and get practical AI-powered disease insights and treatment guidance.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Main input area — no settings sidebar or API-key input is shown.
st.markdown('<div class="section-heading">🌿 Start a plant health check</div>', unsafe_allow_html=True)
left_input, right_input = st.columns([1.15, 1], gap="large")

with left_input:
    image_source = st.radio(
        "Choose image source",
        ["Use sample leaf", "Upload your own image"],
        horizontal=True,
        help="Use the included tomato sample or upload a clear JPG/PNG leaf photo.",
    )
    image = None
    current_filename = None

    if image_source == "Use sample leaf":
        if SAMPLE_IMAGE_PATH.exists():
            with Image.open(SAMPLE_IMAGE_PATH) as sample:
                image = sample.convert("RGB").copy()
            current_filename = SAMPLE_IMAGE_PATH.name
        else:
            st.warning("Sample image was not found. Add samples/tomato_early_blight.jpg to your repository.")
    else:
        uploaded_file = st.file_uploader(
            "Drop a leaf image here",
            type=["jpg", "jpeg", "png"],
            help="For best results, use a clear, well-lit photo with the leaf filling most of the frame.",
        )
        if uploaded_file is not None:
            try:
                with Image.open(uploaded_file) as uploaded_image:
                    image = uploaded_image.convert("RGB").copy()
                current_filename = uploaded_file.name
            except Exception:
                st.error("This image could not be opened. Please upload a valid JPG or PNG file.")

with right_input:
    st.markdown(
        """
        <div class="panel">
          <div style="font-size:15px;font-weight:800;color:#172b3a;margin-bottom:9px;">How it works</div>
          <div style="display:flex;gap:12px;margin:12px 0;">
            <div style="font-size:22px;">📷</div>
            <div><b style="font-size:13px;">1. Add a leaf photo</b><div style="font-size:12px;color:#6b7c89;">Upload a clear image or use the sample.</div></div>
          </div>
          <div style="display:flex;gap:12px;margin:12px 0;">
            <div style="font-size:22px;">🧪</div>
            <div><b style="font-size:13px;">2. Inspect leaf health</b><div style="font-size:12px;color:#6b7c89;">Review color ratios, stress map and visual details.</div></div>
          </div>
          <div style="display:flex;gap:12px;margin:12px 0;">
            <div style="font-size:22px;">🤖</div>
            <div><b style="font-size:13px;">3. Get AI guidance</b><div style="font-size:12px;color:#6b7c89;">Generate a diagnosis and treatment suggestions.</div></div>
          </div>
          <hr style="border-color:#e5edf0;">
          <div style="font-size:12px;font-weight:700;margin-bottom:8px;">STRESS MAP LEGEND</div>
          <div class="legend-row">
            <span><i class="legend-dot" style="background:#2ea05c"></i>Healthy tissue</span>
            <span><i class="legend-dot" style="background:#e6b93f"></i>Yellowing</span>
            <span><i class="legend-dot" style="background:#df5a62"></i>Necrotic spots</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    crop_hint = st.text_input(
        "Crop / plant name (optional)",
        placeholder="e.g. Tomato, potato, rice",
        help="Leave blank if you want the AI to identify the plant.",
    )

if image is not None:
    if st.session_state.get("last_filename") != current_filename:
        st.session_state["last_filename"] = current_filename
        st.session_state["diagnosis"] = None

    metrics, highlight_image, grayscale_image = analyze_leaf_pixels(image)

    st.markdown('<div class="section-heading">01 · Visual leaf & stress analysis</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Compare the original leaf with the detected stress regions and grayscale view.</div>',
        unsafe_allow_html=True,
    )
    image_cols = st.columns(3, gap="medium")
    with image_cols[0]:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.image(image, caption="Original leaf image", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with image_cols[1]:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.image(highlight_image, caption="Stress & lesion map", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)
    with image_cols[2]:
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.image(grayscale_image, caption="Grayscale view", use_container_width=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown('<div class="section-heading">02 · Leaf health overview</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="row g-3">
          <div class="col-6 col-lg-3"><div class="metric-card metric-green">
            <div class="metric-label">HEALTHY GREEN</div><div class="metric-value">{metrics['healthy_pct']:.1f}%</div>
            <div class="metric-note">Estimated healthy tissue</div></div></div>
          <div class="col-6 col-lg-3"><div class="metric-card metric-yellow">
            <div class="metric-label">YELLOWING</div><div class="metric-value">{metrics['yellow_pct']:.1f}%</div>
            <div class="metric-note">Chlorosis / yellow regions</div></div></div>
          <div class="col-6 col-lg-3"><div class="metric-card metric-red">
            <div class="metric-label">NECROTIC / BROWN</div><div class="metric-value">{metrics['brown_pct']:.1f}%</div>
            <div class="metric-note">Spots / damaged regions</div></div></div>
          <div class="col-6 col-lg-3"><div class="metric-card metric-blue">
            <div class="metric-label">ESTIMATED SEVERITY</div><div class="metric-value">{metrics['severity_pct']:.1f}%</div>
            <div class="metric-note">{html.escape(metrics['status'])}</div></div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("View technical image metrics", expanded=False):
        tech1, tech2, tech3 = st.columns(3)
        tech1.metric("Image dimensions", f"{metrics['width']} × {metrics['height']} px")
        tech2.metric("Total pixels", f"{metrics['total_pixels']:,}")
        avg_r, avg_g, avg_b = metrics["avg_rgb"]
        tech3.metric("Average RGB", f"{avg_r:.1f}, {avg_g:.1f}, {avg_b:.1f}")

    st.markdown('<div class="section-heading">03 · AI disease diagnosis & treatment</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-caption">Ask Groq Vision to interpret the leaf image and provide practical next steps.</div>',
        unsafe_allow_html=True,
    )

    if st.button("✨ Analyze disease with AgriVision AI", type="primary", use_container_width=True):
        if not GROQ_API_KEY:
            st.error(
                "Groq API key is not configured. Add GROQ_API_KEY to Streamlit Cloud → App settings → Secrets."
            )
        else:
            with st.spinner("AgriVision AI is examining your leaf image..."):
                try:
                    st.session_state["diagnosis"] = diagnose_plant_disease(
                        image, metrics, crop_hint or "", GROQ_API_KEY, MODEL_NAME
                    )
                except Exception as exc:
                    st.session_state["diagnosis"] = None
                    st.error(f"AI analysis failed: {exc}")

    if st.session_state.get("diagnosis"):
        st.markdown('<div class="panel">', unsafe_allow_html=True)
        st.markdown("### 🌱 AgriVision AI report")
        st.markdown(st.session_state["diagnosis"])
        st.markdown('</div>', unsafe_allow_html=True)

        pdf_bytes = build_pdf_report(
            current_filename or "leaf_image.jpg",
            metrics,
            st.session_state["diagnosis"],
            image,
            highlight_image,
        )
        st.download_button(
            label="⬇ Download full analysis report (PDF)",
            data=pdf_bytes,
            file_name="agrivision_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
else:
    st.info("Choose the sample leaf or upload a JPG/PNG image to begin your analysis.")

st.markdown(
    '<div class="footer">AgriVision AI · Smart agriculture, healthier crops · AI results are advisory and should be confirmed by a qualified agricultural expert.</div>',
    unsafe_allow_html=True,
)
