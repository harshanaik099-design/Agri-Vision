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
GROQ_VISION_MODEL = "qwen/qwen3.8-27b"
VISION_FALLBACK_MODELS = [
    "qwen/qwen3.8-27b",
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
st.set_page_config(page_title="AgriVision AI", page_icon="🌿", layout="wide")

with st.sidebar:
    st.header("Settings")
    api_key_input = st.text_input(
        "Groq API Key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help="Paste your Groq API key here, or set the GROQ_API_KEY environment variable.",
    )
    crop_hint = st.text_input(
        "Crop / Plant Name (Optional)",
        placeholder="e.g., Tomato, Potato, Rice",
        help="Leave blank to let AgriVision AI identify the plant automatically.",
    )
    model_input = st.text_input(
        "Groq Vision Model",
        value=GROQ_VISION_MODEL,
        help="Check current vision models at https://console.groq.com/docs/models",
    )
    st.caption("Find models: https://console.groq.com/docs/models")
    st.markdown("---")
    st.markdown(
        "**Stress Map Legend:**\n"
        "- 🟩 Green: Healthy leaf tissue\n"
        "- 🟨 Yellow: Chlorosis / yellowing\n"
        "- 🟥 Red: Necrotic / brown spots"
    )

st.title("🌿 AgriVision AI: Intelligent Plant Disease Detection & Analysis System")
st.write(
    "Upload a JPG or PNG photo of a plant leaf (or use the built-in sample) to analyze leaf health metrics, visualize stressed regions, and generate an AI diagnosis & treatment plan."
)

image_source = st.radio(
    "Choose Image Source",
    ["Use Sample Image (Tomato Early Blight)", "Upload Your Own Image (JPG/PNG)"],
    horizontal=True,
)

image = None
current_filename = None

if image_source == "Use Sample Image (Tomato Early Blight)":
    if SAMPLE_IMAGE_PATH.exists():
        image = Image.open(SAMPLE_IMAGE_PATH)
        current_filename = SAMPLE_IMAGE_PATH.name
    else:
        st.warning("Sample image file was not found in the samples/ folder.")
else:
    uploaded_file = st.file_uploader(
        "Upload a leaf or plant image (JPG or PNG)", type=["jpg", "jpeg", "png"]
    )
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        current_filename = uploaded_file.name

if image is not None:
    if st.session_state.get("last_filename") != current_filename:
        st.session_state["last_filename"] = current_filename
        st.session_state["diagnosis"] = None

    metrics, highlight_image, grayscale_image = analyze_leaf_pixels(image)

    # 1. Visual Inspection
    st.subheader("1. Visual Leaf & Stress Analysis")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.image(image, caption="Original Image", use_container_width=True)
    with c2:
        st.image(
            highlight_image,
            caption="Stress & Lesion Map (Green=Healthy, Yellow=Chlorosis, Red=Spots)",
            use_container_width=True,
        )
    with c3:
        st.image(grayscale_image, caption="Grayscale View", use_container_width=True)

    # 2. Quantitative Metrics
    st.subheader("2. Pixel & Leaf Health Metrics")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dimensions", f"{metrics['width']} x {metrics['height']} px")
    m2.metric("Total Pixels", f"{metrics['total_pixels']:,}")
    avg_r, avg_g, avg_b = metrics["avg_rgb"]
    m3.metric("Avg RGB", f"({avg_r:.1f}, {avg_g:.1f}, {avg_b:.1f})")
    m4.metric("Health Status", metrics["status"])

    h1, h2, h3, h4 = st.columns(4)
    h1.metric("Healthy Green", f"{metrics['healthy_pct']:.1f}%")
    h2.metric("Yellowing (Chlorosis)", f"{metrics['yellow_pct']:.1f}%")
    h3.metric("Necrotic / Brown Spots", f"{metrics['brown_pct']:.1f}%")
    h4.metric("Estimated Severity", f"{metrics['severity_pct']:.1f}%")

    # 3. AI Disease Diagnosis
    st.subheader("3. AI Plant Disease Diagnosis & Treatment Plan")
    if st.button("Analyze Disease with AgriVision AI"):
        with st.spinner("Analyzing leaf image with Groq Vision..."):
            try:
                st.session_state["diagnosis"] = diagnose_plant_disease(
                    image, metrics, crop_hint, api_key_input, model_input
                )
            except Exception as e:
                st.error(f"AI analysis failed: {e}")

    if st.session_state.get("diagnosis"):
        st.markdown(st.session_state["diagnosis"])

        pdf_bytes = build_pdf_report(
            current_filename or "leaf_image.jpg",
            metrics,
            st.session_state["diagnosis"],
            image,
            highlight_image,
        )
        st.download_button(
            label="Download Full Report (.pdf)",
            data=pdf_bytes,
            file_name="agrivision_report.pdf",
            mime="application/pdf",
        )
