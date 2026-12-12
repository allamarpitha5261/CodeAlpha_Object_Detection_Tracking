# CodeAlpha Object Detection and Tracking

TrackVision detects objects with a pretrained YOLO11 model and associates detections across video frames using ByteTrack. It includes a Streamlit interface for uploaded videos and a real-time OpenCV webcam runner.

## Run in VS Code (Windows)

Open a VS Code terminal in this folder, then run:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The first app run downloads the selected pretrained weights. To use the webcam in a separate window, run:

```powershell
.\.venv\Scripts\python.exe webcam_tracker.py
```

Press **Q** in the webcam window to stop. A camera permission prompt may appear. To use a video file in the live runner, pass its path, for example `webcam_tracker.py --source sample.mp4`.

## Use

1. Upload an MP4, MOV, AVI, or MKV video in the Streamlit page.
2. Choose model size and confidence threshold, then click **Detect and track objects**.
3. Review and download the annotated video.
4. For real-time tracking, use the separate webcam command above.

Model weights and processed videos are ignored by Git because they can be large. The default `yolo11n.pt` model is small and suitable for a CPU demo; larger models may be slower or need more memory.

