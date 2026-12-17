import streamlit as st
from ultralytics import YOLO
from PIL import Image
import matplotlib.pyplot as plt
import cv2
import tempfile
import os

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

header {
    visibility: hidden;
}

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

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


# ================= MODEL =================

@st.cache_resource
def load_model():
    return YOLO("yolo26s.pt")


model = load_model()


# ================= ANALYTICS =================

def show_analytics(results_list):

    class_counts = {}
    confidences = []
    details = []

    for result in results_list:

        for box in result.boxes:

            class_id = int(box.cls[0])
            class_name = model.names[class_id]
            confidence = float(box.conf[0])

            class_counts[class_name] = (
                class_counts.get(class_name, 0) + 1
            )

            confidences.append(confidence)

            details.append({
                "Object": class_name,
                "Confidence": confidence
            })

    st.markdown(
        '<div class="section-title">Detection Analytics</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:
        st.metric(
            "Total Detected Objects",
            len(details)
        )

    with c2:

        avg_conf = (
            sum(confidences) / len(confidences)
            if confidences else 0
        )

        st.metric(
            "Average Confidence",
            f"{avg_conf:.1%}"
        )

    if class_counts:

        st.markdown("**Detected Classes**")

        fig, ax = plt.subplots(figsize=(8, 4))

        ax.barh(
            list(class_counts.keys()),
            list(class_counts.values())
        )

        ax.set_xlabel("Number of Detections")
        ax.set_ylabel("Detected Classes")
        ax.set_title("Detected Objects by Class")

        ax.invert_yaxis()
        fig.tight_layout()

        st.pyplot(fig)
        plt.close(fig)

        st.markdown("### Detection Details")

        header_col1, header_col2 = st.columns([2, 1])

        with header_col1:
            st.markdown("**Object**")

        with header_col2:
            st.markdown("**Confidence**")

        st.divider()

        for item in details[:100]:

            col1, col2 = st.columns([2, 1])

            with col1:
                st.write(
                    f"🚗 {item['Object'].capitalize()}"
                )

            with col2:
                st.write(
                    f"{item['Confidence']:.1%}"
                )

            st.divider()

        if len(details) > 100:

            st.caption(
                "Showing the first 100 detections in the details list."
            )

    else:

        st.warning("No objects detected.")


# ================= SIDEBAR =================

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


# ================= HEADER =================

st.markdown("""
<div class="hero">
    <h1>🚦 CivicVision</h1>
    <p>Intelligent Traffic Monitoring & Road Safety System</p>
    <p>AI-powered object detection for smarter and safer roads.</p>
</div>
""", unsafe_allow_html=True)


# ================= DASHBOARD =================

if page == "Dashboard":

    st.markdown(
        '<div class="section-title">System Overview</div>',
        unsafe_allow_html=True
    )

    col1, col2, col3 = st.columns(3)

    cards = [
        ("AI ENGINE", "YOLO26s"),
        ("TASK", "Object Detection"),
        ("INPUT", "Image & Video")
    ]

    for col, (label, value) in zip(
        [col1, col2, col3],
        cards
    ):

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

    st.info(
        "Navigate to Detection to analyze an image or video."
    )


# ================= DETECTION =================

elif page == "Detection":

    st.markdown(
        '<div class="section-title">Traffic Detection</div>',
        unsafe_allow_html=True
    )

    input_type = st.radio(
        "Choose input type",
        ["Image", "Video"],
        horizontal=True
    )

    # ==========================================
    # IMAGE DETECTION
    # ==========================================

    if input_type == "Image":

        uploaded_file = st.file_uploader(
            "Upload traffic image",
            type=["jpg", "jpeg", "png"],
            key="image_uploader"
        )

        if uploaded_file:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            if st.button(
                "⚡ RUN AI DETECTION",
                key="run_image_detection"
            ):

                with st.spinner("Analyzing image..."):

                    results = model.predict(
                        image,
                        conf=0.05,
                        imgsz=640,
                        iou=0.7,
                        verbose=True
                    )

                    result = results[0]
                    result_image = result.plot()

                    st.success(
                        "Detection Completed Successfully!"
                    )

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

                    show_analytics(results)

    # ==========================================
    # VIDEO DETECTION
    # ==========================================

    else:

        uploaded_video = st.file_uploader(
            "Upload traffic video",
            type=["mp4", "mov", "avi", "mkv"],
            key="video_uploader",
            help="For the best experience, start with a short MP4 video."
        )

        if uploaded_video:

            st.video(uploaded_video)

            if st.button(
                "⚡ RUN VIDEO DETECTION",
                key="run_video_detection"
            ):

                input_path = None
                output_path = None
                cap = None
                writer = None

                try:

                    # Save uploaded video

                    with tempfile.NamedTemporaryFile(
                        delete=False,
                        suffix=".mp4"
                    ) as input_temp:

                        input_temp.write(
                            uploaded_video.getbuffer()
                        )

                        input_path = input_temp.name

                    cap = cv2.VideoCapture(input_path)

                    if not cap.isOpened():

                        st.error(
                            "Could not open this video. Please try another MP4 file."
                        )

                    else:

                        fps = cap.get(
                            cv2.CAP_PROP_FPS
                        )

                        fps = (
                            fps if fps and fps > 0 else 25.0
                        )

                        original_width = int(
                            cap.get(
                                cv2.CAP_PROP_FRAME_WIDTH
                            )
                        )

                        original_height = int(
                            cap.get(
                                cv2.CAP_PROP_FRAME_HEIGHT
                            )
                        )

                        total_frames = int(
                            cap.get(
                                cv2.CAP_PROP_FRAME_COUNT
                            )
                        )

                        if original_width <= 0 or original_height <= 0:

                            st.error(
                                "The uploaded video has invalid dimensions."
                            )

                        else:

                            # Resize while preserving aspect ratio

                            scale = min(
                                640 / original_width,
                                640 / original_height,
                                1.0
                            )

                            width = int(
                                original_width * scale
                            )

                            height = int(
                                original_height * scale
                            )

                            width = max(
                                2,
                                width - width % 2
                            )

                            height = max(
                                2,
                                height - height % 2
                            )

                            # Reduce output FPS to approximately 12

                            frame_stride = max(
                                1,
                                round(fps / 12)
                            )

                            output_fps = fps / frame_stride

                            # Create output video

                            with tempfile.NamedTemporaryFile(
                                delete=False,
                                suffix=".mp4"
                            ) as output_temp:

                                output_path = output_temp.name

                            fourcc = cv2.VideoWriter_fourcc(
                                *"mp4v"
                            )

                            writer = cv2.VideoWriter(
                                output_path,
                                fourcc,
                                output_fps,
                                (width, height)
                            )

                            if not writer.isOpened():

                                st.error(
                                    "Could not create the output video."
                                )

                            else:

                                progress = st.progress(0)

                                status = st.empty()

                                preview = st.empty()

                                processed_results = []

                                frame_index = 0
                                processed_frames = 0

                                # Process video frames

                                while True:

                                    success, frame = cap.read()

                                    if not success:
                                        break

                                    frame_index += 1

                                    # Skip frames to reduce video size

                                    if (
                                        (frame_index - 1) % frame_stride != 0
                                    ):
                                        continue

                                    frame = cv2.resize(
                                        frame,
                                        (width, height)
                                    )

                                    prediction = model.predict(
                                        frame,
                                        conf=0.05,
                                        imgsz=640,
                                        iou=0.7,
                                        verbose=False
                                    )[0]

                                    annotated_frame = prediction.plot()

                                    writer.write(
                                        annotated_frame
                                    )

                                    processed_results.append(
                                        prediction
                                    )

                                    processed_frames += 1

                                    if processed_frames % 5 == 0:

                                        preview.image(
                                            cv2.cvtColor(
                                                annotated_frame,
                                                cv2.COLOR_BGR2RGB
                                            ),
                                            caption="Live detection preview",
                                            use_container_width=True
                                        )

                                    if total_frames > 0:

                                        progress.progress(
                                            min(
                                                frame_index / total_frames,
                                                1.0
                                            )
                                        )

                                    status.write(
                                        f"Processing frame {frame_index} "
                                        f"of {total_frames}"
                                    )

                                # Release video resources

                                writer.release()
                                writer = None

                                cap.release()
                                cap = None

                                progress.progress(1.0)

                                if processed_frames == 0:

                                    st.error(
                                        "No readable frames were found in this video."
                                    )

                                else:

                                    # Check output size

                                    output_size = os.path.getsize(
                                        output_path
                                    )

                                    max_size = 60 * 1024 * 1024

                                    if output_size > max_size:

                                        st.error(
                                            "The processed video is still too large. "
                                            "Please upload a shorter video."
                                        )

                                    else:

                                        st.success(
                                            f"Video detection completed! "
                                            f"Processed {processed_frames} frames."
                                        )

                                        st.markdown(
                                            "### Processed Video"
                                        )

                                        with open(
                                            output_path,
                                            "rb"
                                        ) as video_file:

                                            video_bytes = video_file.read()

                                        st.video(video_bytes)

                                        st.download_button(
                                            "⬇️ Download Processed Video",
                                            data=video_bytes,
                                            file_name="civicvision_detected_video.mp4",
                                            mime="video/mp4"
                                        )

                                        show_analytics(
                                            processed_results
                                        )

                except Exception as error:

                    st.error(
                        f"Video processing failed: {error}"
                    )

                finally:

                    if writer is not None:
                        writer.release()

                    if cap is not None:
                        cap.release()

                    if input_path and os.path.exists(input_path):
                        os.remove(input_path)

                    if output_path and os.path.exists(output_path):
                        os.remove(output_path)
