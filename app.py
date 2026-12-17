import streamlit as st
from ultralytics import YOLO
from PIL import Image
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="CivicVision | AI Traffic Intelligence",
    page_icon="🚦",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #0B1220;
    color: #E5E7EB;
}

.block-container {
    padding: 2rem 3rem;
    max-width: 1450px;
}

header {visibility: hidden;}

.hero {
    background: linear-gradient(120deg, #142B42, #123E48);
    padding: 30px;
    border-radius: 18px;
    border: 1px solid #24596A;
    margin-bottom: 25px;
}

.hero h1 {
    color: #FFFFFF;
    font-size: 36px;
    font-weight: 800;
    margin-bottom: 5px;
}

.hero p {
    color: #9DBAC6;
    font-size: 15px;
}

.metric-card {
    background: #151F30;
    border: 1px solid #26364B;
    border-radius: 14px;
    padding: 20px;
    margin-bottom: 15px;
}

.metric-label {
    color: #94A3B8;
    font-size: 13px;
}

.metric-value {
    color: #2DD4BF;
    font-size: 29px;
    font-weight: 800;
    margin-top: 8px;
}

.section-title {
    color: #F1F5F9;
    font-size: 20px;
    font-weight: 700;
    margin: 25px 0 15px 0;
}

div.stButton > button {
    background: #0D9488;
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    height: 45px;
    width: 100%;
}

div.stButton > button:hover {
    background: #14B8A6;
    color: white;
}

[data-testid="stSidebar"] {
    background: #101A2A;
}

[data-testid="stFileUploader"] {
    background: #151F30;
    border-radius: 12px;
}

footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model():
    return YOLO("yolo26s.pt")


model = load_model()


with st.sidebar:
    st.markdown("## 🚦 CivicVision")
    st.caption("AI Traffic Intelligence")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        ["Dashboard", "Detection"]
    )

    st.divider()
    st.markdown("### SYSTEM STATUS")
    st.success("Detection Engine Ready")
    st.caption("YOLO26s | Computer Vision")


st.markdown("""
<div class="hero">
    <h1>🚦 CivicVision</h1>
    <p>Intelligent Traffic Monitoring & Road Safety System</p>
    <p>AI-powered object detection for smarter and safer roads.</p>
</div>
""", unsafe_allow_html=True)


if page == "Dashboard":

    st.markdown(
        '<div class="section-title">System Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    cards = [
        ("AI ENGINE", "YOLO26s"),
        ("TASK", "Object Detection"),
        ("INPUT", "Image Analysis")
    ]

    for col, (label, value) in zip([col1, col2, col3], cards):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown(
        '<div class="section-title">About CivicVision</div>',
        unsafe_allow_html=True
    )

    st.markdown("""
    This platform uses Artificial Intelligence and Computer Vision
    to detect road users and support intelligent traffic monitoring.

    **Detection Categories**
    - 🚗 Cars
    - 🏍️ Motorcycles
    - 🚌 Buses
    - 🚶 Pedestrians
    """)

    st.info("Navigate to Detection to analyze an image.")


elif page == "Detection":

    st.markdown(
        '<div class="section-title">Image Detection</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Upload traffic image",
        type=["jpg", "jpeg", "png"]
    )

    confidence = st.slider(
        "Confidence Threshold",
        0.10, 1.00, 0.25, 0.05
    )

    if uploaded_file:

        image = Image.open(uploaded_file).convert("RGB")

        if st.button("⚡ RUN AI DETECTION"):

            with st.spinner("Analyzing image..."):

                results = model.predict(
                    image,
                    conf=confidence
                )

                result = results[0]
                result_image = result.plot()

                st.success("Detection Completed Successfully!")

                original_col, result_col = st.columns(2)

                with original_col:
                    st.markdown("**Original Image**")
                    st.image(
                        image,
                        use_container_width=True
                    )

                with result_col:
                    st.markdown("**AI Detection Results**")
                    st.image(
                        result_image,
                        channels="BGR",
                        use_container_width=True
                    )

                boxes = result.boxes

                st.markdown(
                    '<div class="section-title">Detection Analytics</div>',
                    unsafe_allow_html=True
                )

                class_counts = {}

                for box in boxes:
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]

                    class_counts[class_name] = (
                        class_counts.get(class_name, 0) + 1
                    )

                c1, c2 = st.columns(2)

                with c1:
                    st.metric(
                        "Total Detected Objects",
                        len(boxes)
                    )

                with c2:
                    avg_conf = (
                        sum(
                            float(box.conf[0])
                            for box in boxes
                        ) / len(boxes)
                        if len(boxes) else 0
                    )

                    st.metric(
                        "Average Confidence",
                        f"{avg_conf:.1%}"
                    )

                if class_counts:

                    st.markdown("**Detected Classes**")

                    # Matplotlib Chart
                    fig, ax = plt.subplots(figsize=(8, 4))

                    ax.barh(
                        list(class_counts.keys()),
                        list(class_counts.values())
                    )

                    ax.set_xlabel("Number of Objects")
                    ax.set_ylabel("Detected Classes")
                    ax.set_title("Detected Objects by Class")

                    ax.invert_yaxis()
                    fig.tight_layout()

                    st.pyplot(fig)
                    plt.close(fig)

                    # Detection Details
                    details = []

                    for box in boxes:
                        class_id = int(box.cls[0])

                        details.append({
                            "Object": model.names[class_id],
                            "Confidence": round(
                                float(box.conf[0]), 3
                            )
                        })

                    st.markdown("### Detection Details")

                    st.markdown("""
                    <style>
                    .detection-row {
                        display: flex;
                        justify-content: space-between;
                        padding: 12px 16px;
                        border-bottom: 1px solid #26364B;
                        color: #E5E7EB;
                    }

                    .detection-header {
                        display: flex;
                        justify-content: space-between;
                        padding: 12px 16px;
                        background: #123E48;
                        color: white;
                        font-weight: bold;
                        border-radius: 8px 8px 0 0;
                    }
                    </style>
                    """, unsafe_allow_html=True)

                    table_html = """
                    <div class="detection-header">
                        <span>Object</span>
                        <span>Confidence</span>
                    </div>
                    """

                    for item in details:
                        table_html += f"""
                        <div class="detection-row">
                            <span>{item['Object']}</span>
                            <span>{item['Confidence']:.1%}</span>
                        </div>
                        """

                    st.markdown(
                        table_html,
                        unsafe_allow_html=True
                    )

                else:
                    st.warning("No objects detected.")
