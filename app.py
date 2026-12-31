"""Dashboard: streamlit run app.py"""
import tempfile
import cv2, pandas as pd, streamlit as st
from sentinel import Detector, run_video

st.set_page_config(page_title="SentinelAI", layout="wide")
st.title("SentinelAI surveillance dashboard")
mode = st.sidebar.radio("Source", ["Video file", "Webcam", "RTSP"])
upload = st.sidebar.file_uploader("Video", ["mp4", "avi", "mov", "mkv"]) if mode == "Video file" else None
url = st.sidebar.text_input("RTSP URL") if mode == "RTSP" else None
limit = st.sidebar.number_input("Stop after (seconds)", 10, 3600, 120)
det = Detector(threshold=0.5, confirm=5)

if st.sidebar.button("Start"):
    source = 0 if mode == "Webcam" else url
    if mode == "Video file":
        if upload is None:
            st.stop()
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(upload.getvalue()); tmp.close()
        source = tmp.name
    if source is None or source == "":
        st.stop()
    video, side = st.columns([2, 1])
    view, status, table = video.empty(), side.empty(), side.empty()
    events, shown = [], -1
    for frame, t, label, score, new in run_video(source, Detector(), limit):
        if new:
            events.append({"time (s)": round(t, 1), "incident": label, "score": round(score, 2)})
            st.toast(f"{label} detected")
            table.dataframe(pd.DataFrame(events))
        if t - shown >= 0.2:
            shown = t
            view.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            status.metric(label, f"{score:.0%}")
    st.success(f"Finished: {len(events)} alert(s)")
