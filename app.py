import collections
import tempfile

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from ultralytics import YOLO

st.set_page_config(page_title="VisionScan", page_icon="🎯", layout="wide")
st.title("🎯 VisionScan – Object Detection with YOLOv8")
st.caption("Upload an image or video, or use your webcam. The model draws boxes around the "
           "objects it finds and names them.")


@st.cache_resource
def load_model(name: str):
    return YOLO(name)  # weights download automatically on first run


with st.sidebar:
    st.header("Settings")
    weights = st.selectbox("Model size", ["yolov8n.pt", "yolov8s.pt"],
                           help="n = fastest, s = more accurate")
    conf = st.slider("Confidence threshold", 0.10, 0.95, 0.40, 0.05)
    iou = st.slider("Overlap (IoU) threshold", 0.10, 0.95, 0.50, 0.05)
    source = st.radio("Input", ["Image", "Video", "Webcam snapshot"])

model = load_model(weights)


def detect(frame_rgb: np.ndarray):
    result = model.predict(frame_rgb, conf=conf, iou=iou, verbose=False)[0]
    annotated = result.plot()[:, :, ::-1]  # BGR -> RGB
    names = [model.names[int(c)] for c in result.boxes.cls]
    return annotated, names


def show_counts(names):
    if not names:
        st.info("No objects found. Try lowering the confidence threshold.")
        return
    counts = collections.Counter(names)
    st.metric("Objects detected", len(names))
    st.bar_chart(pd.Series(counts, name="count"))


if source in ("Image", "Webcam snapshot"):
    f = (st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
         if source == "Image" else st.camera_input("Take a photo"))
    if f:
        img = np.array(Image.open(f).convert("RGB"))
        out, names = detect(img)
        c1, c2 = st.columns(2)
        c1.image(img, caption="Original", width="stretch")
        c2.image(out, caption="Detected", width="stretch")
        show_counts(names)

else:
    f = st.file_uploader("Upload a short video", type=["mp4", "mov", "avi"])
    if f:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(f.read())
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        slot, total = st.empty(), collections.Counter()
        step, i = 2, 0  # process every 2nd frame for speed
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if i % step:
                continue
            out, names = detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            total.update(names)
            slot.image(out, width="stretch")
        cap.release()
        st.success("Done.")
        if total:
            st.bar_chart(pd.Series(total, name="detections"))
