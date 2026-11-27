# VisionScan – Object Detection with YOLOv8 + Streamlit

Detects 80 everyday object types (people, cars, bottles, laptops, animals...)
in images, videos, or a webcam snapshot, with adjustable confidence and overlap
thresholds and a chart of what was found.

## How it works
YOLO ("You Only Look Once") looks at the whole image in a single pass and
predicts bounding boxes and class labels together, which makes it fast enough
for video. The pretrained YOLOv8 weights are downloaded automatically on first run.

## Run it
```bash
python -m venv venv
venv\Scripts\activate        # Windows  (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

## Controls
- **Model size:** nano (fast) or small (more accurate)
- **Confidence threshold:** hide detections the model is unsure about
- **IoU threshold:** controls removal of duplicate overlapping boxes (NMS)
