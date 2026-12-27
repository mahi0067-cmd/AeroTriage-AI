import streamlit as st
from ultralytics import YOLO
from PIL import Image
from fpdf import FPDF
import tempfile
import os

# 1. Page Setup
st.set_page_config(page_title="AeroTriage AI", page_icon="✈️", layout="wide")
st.title("✈️ AeroTriage AI — Aircraft Damage Triage")
st.write("Upload an aircraft photo to detect surface damage, score severity, and export a PDF maintenance report.")

# 2. Load Your Trained Model (best.pt)
@st.cache_resource
def load_model():
    return YOLO("best.pt")

try:
    model = load_model()
except Exception as e:
    st.error("Could not find 'best.pt'! Make sure 'best.pt' is inside the same folder as 'app.py'.")
    st.stop()

# 3. Sidebar Settings
st.sidebar.header("Inspection Settings")
zone = st.sidebar.selectbox(
    "Select Aircraft Zone",
    ["Nose Cone", "Left Wing", "Right Wing", "Fuselage", "Engine Cowling"]
)
conf_threshold = st.sidebar.slider(
    "Confidence Threshold (Lower = Catches More Defects)",
    min_value=0.10, max_value=1.00, value=0.35, step=0.05
)

# 4. Severity Scoring Logic
def get_severity(label):
    text = label.lower()
    if any(word in text for word in ["crack", "rivet", "missing", "hole", "break"]):
        return "🔴 Critical (Immediate Review)"
    elif any(word in text for word in ["dent", "corrosion", "rust", "scratch"]):
        return "🟡 Moderate (Schedule Check)"
    else:
        return "🟢 Low (Log & Monitor)"

# 5. PDF Report Generator
def create_pdf(zone_name, defects, annotated_img_path):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, "AeroTriage AI - Inspection Report", new_x="LMARGIN", new_y="NEXT", align="C")
    pdf.ln(3)
    pdf.set_font("Helvetica", "", 12)
    pdf.cell(0, 8, f"Zone Inspected: {zone_name}", new_x="LMARGIN", new_y="NEXT")
    pdf.cell(0, 8, f"Total Defects Found: {len(defects)}", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(5)
    pdf.image(annotated_img_path, x=15, w=180)
    pdf.ln(5)
    pdf.set_font("Helvetica", "B", 12)
    pdf.cell(0, 10, "Detected Defects & Triage Status:", new_x="LMARGIN", new_y="NEXT")
    pdf.set_font("Helvetica", "", 11)
    for d in defects:
        clean_sev = d["severity"].replace("🔴 ", "").replace("🟡 ", "").replace("🟢 ", "")
        pdf.cell(0, 8, f"- {d['label'].title()} ({d['conf']}%) -> {clean_sev}", new_x="LMARGIN", new_y="NEXT")
    out_path = os.path.join(tempfile.gettempdir(), "AeroTriage_Report.pdf")
    pdf.output(out_path)
    return out_path

# 6. Upload Image & Run AI
uploaded_file = st.file_uploader("Upload Aircraft Photo", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Original Photo")
        st.image(image, use_container_width=True)

    # Run detection
    results = model.predict(image, conf=conf_threshold)
    res_plotted = results[0].plot()
    res_rgb = res_plotted[:, :, ::-1]  # Convert colors for display

    with col2:
        st.subheader("AI Detection Output")
        st.image(res_rgb, use_container_width=True)

    # Collect detected defects
    defects = []
    for box in results[0].boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        conf = round(float(box.conf[0]) * 100, 1)
        defects.append({
            "label": label,
            "conf": conf,
            "severity": get_severity(label)
        })

    st.divider()
    st.subheader(f"Zone Triage Summary: {zone}")

    if len(defects) == 0:
        st.success("🟢 Zone Clear — No defects detected at this threshold.")
    else:
        for i, d in enumerate(defects, 1):
            st.write(f"**{i}. {d['label'].title()}** — Confidence: `{d['conf']}%` | Status: **{d['severity']}**")

        # Save image temporarily & build PDF
        tmp_img = os.path.join(tempfile.gettempdir(), "annotated.jpg")
        Image.fromarray(res_rgb).save(tmp_img)
        pdf_path = create_pdf(zone, defects, tmp_img)

        with open(pdf_path, "rb") as f:
            st.download_button(
                label="📄 Download PDF Inspection Report",
                data=f,
                file_name=f"AeroTriage_{zone.replace(' ', '_')}.pdf",
                mime="application/pdf"
            )
