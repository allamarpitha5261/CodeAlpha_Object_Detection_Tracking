from __future__ import annotations

import tempfile
import time
from pathlib import Path

import streamlit as st
from ultralytics import YOLO

ROOT = Path(__file__).parent
OUTPUT_ROOT = ROOT / "runs" / "track"

st.set_page_config(page_title="TrackVision | Object Detection", page_icon="🎯", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@600;700;800&display=swap');
:root{--ink:#18253a;--blue:#4263eb;--paper:#f5f7fb}
.stApp{background:var(--paper);font-family:'DM Sans',sans-serif}.block-container{max-width:1100px;padding-top:2rem}
h1,h2,h3{font-family:'Manrope',sans-serif;color:var(--ink)}.hero{padding:30px 34px;border-radius:22px;background:linear-gradient(120deg,#17253b,#344b82);color:white;margin-bottom:24px}
.hero h1{color:white;font-size:42px;margin:0 0 6px}.hero p{color:#d7def1;margin:0}.eyebrow{font-size:10px;letter-spacing:2px;color:#bdc9ff;font-weight:700;margin-bottom:12px}
.stButton>button{background:var(--blue);color:white;border:0;border-radius:10px;font-weight:700;padding:.65rem 1rem}.stButton>button:hover{background:#3454d1;color:white}
div[data-testid="stMetric"]{background:white;padding:14px;border:1px solid #e7ebf1;border-radius:14px}
</style>
<section class="hero"><div class="eyebrow">CODEALPHA · TASK 4</div><h1>TrackVision</h1><p>Detect objects in video, keep their IDs across frames, and review the annotated result.</p></section>
""", unsafe_allow_html=True)

with st.sidebar:
    st.header("Detection settings")
    model_name = st.selectbox("YOLO model", ["yolo11n.pt", "yolo11s.pt"], help="The model weights download on first use.")
    confidence = st.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05)
    st.caption("ByteTrack associates detections across frames. First run downloads the selected pretrained weights.")

st.subheader("Analyze a video")
st.write("Upload a short video to detect and track objects. The annotated video is saved locally and shown when processing finishes.")
uploaded = st.file_uploader("Choose a video", type=["mp4", "mov", "avi", "mkv"])
if uploaded:
    st.video(uploaded.getvalue())

run = st.button("Detect and track objects", type="primary", disabled=uploaded is None)
if run and uploaded:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    run_name = f"video_{int(time.time())}"
    input_suffix = Path(uploaded.name).suffix or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=input_suffix, delete=False) as temp_input:
        temp_input.write(uploaded.getvalue())
        input_path = Path(temp_input.name)
    save_dir = OUTPUT_ROOT / run_name
    try:
        with st.status("Loading detector and processing frames…", expanded=True) as status:
            model = YOLO(model_name)
            results = model.track(
                source=str(input_path),
                tracker="bytetrack.yaml",
                conf=confidence,
                persist=True,
                save=True,
                project=str(OUTPUT_ROOT),
                name=run_name,
                exist_ok=True,
                verbose=False,
                stream=True,
            )
            frame_count = 0
            object_ids: set[int] = set()
            for result in results:
                frame_count += 1
                if result.boxes is not None and result.boxes.id is not None:
                    object_ids.update(int(value) for value in result.boxes.id.cpu().tolist())
                if frame_count % 30 == 0:
                    status.update(label=f"Processed {frame_count} frames…")
            status.update(label="Video analysis finished", state="complete", expanded=False)
        output_candidates = [p for p in save_dir.iterdir() if p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}] if save_dir.exists() else []
        if output_candidates:
            output_video = max(output_candidates, key=lambda p: p.stat().st_mtime)
            video_bytes = output_video.read_bytes()
            st.session_state["annotated_video"] = video_bytes
            st.session_state["annotated_name"] = output_video.name
        st.success(f"Processed {frame_count} frames and tracked {len(object_ids)} unique IDs.")
        st.session_state["detection_summary"] = (frame_count, len(object_ids))
    except Exception as exc:
        st.error(f"Video analysis failed: {exc}")
    finally:
        input_path.unlink(missing_ok=True)

if st.session_state.get("annotated_video"):
    st.subheader("Annotated result")
    frame_count, unique_ids = st.session_state.get("detection_summary", (0, 0))
    metric1, metric2 = st.columns(2)
    metric1.metric("Frames processed", frame_count)
    metric2.metric("Unique track IDs", unique_ids)
    st.video(st.session_state["annotated_video"])
    st.download_button("Download annotated video", st.session_state["annotated_video"], file_name=st.session_state.get("annotated_name", "tracked_video.mp4"), mime="video/mp4")

st.divider()
st.subheader("Real-time webcam mode")
st.write("For a live webcam window with tracking IDs, start the separate OpenCV runner from the project terminal:")
st.code(".\\.venv\\Scripts\\python.exe webcam_tracker.py", language="powershell")
st.caption("Press Q in the webcam window to stop. The first run downloads the YOLO weights.")

with st.expander("How this project works"):
    st.markdown("""
    - Ultralytics YOLO11 detects objects in each frame.
    - ByteTrack associates detections between frames and assigns track IDs.
    - OpenCV supplies the webcam stream and displays the live annotated frames.

    This is a learning demo. Detection quality depends on the video, lighting, model size, and hardware.
    """)

