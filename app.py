import os
from pathlib import Path

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import cv2 as cv
import gradio as gr
import numpy as np
import tensorflow as tf
from mtcnn import MTCNN
from tensorflow import keras

tf.get_logger().setLevel("ERROR")

ROOT_DIR = Path(__file__).parent
MODEL_PATH = ROOT_DIR / "my_model.keras"

detector = MTCNN()
IMG_SIZE = 224
MAX_SEQ_LENGTH = 20
NUM_FEATURES = 2048
CLASS_NAMES = ["fake", "real"]
MIN_FRAME_SIZE = 48


def resolve_video_path(video_path):
    if not video_path:
        return None
    if isinstance(video_path, str):
        return video_path
    if isinstance(video_path, dict):
        return video_path.get("path") or video_path.get("name")
    if isinstance(video_path, (tuple, list)) and video_path:
        return resolve_video_path(video_path[0])
    if hasattr(video_path, "name"):
        return video_path.name
    return str(video_path)


def normalize_frame(frame):
    if frame is None or frame.size == 0:
        return None
    if len(frame.shape) == 2:
        frame = cv.cvtColor(frame, cv.COLOR_GRAY2BGR)
    elif frame.shape[2] == 4:
        frame = cv.cvtColor(frame, cv.COLOR_BGRA2BGR)
    return frame


def detect_faces_safe(frame):
    h, w = frame.shape[:2]
    if h < MIN_FRAME_SIZE or w < MIN_FRAME_SIZE:
        frame = cv.resize(frame, (max(w, MIN_FRAME_SIZE), max(h, MIN_FRAME_SIZE)))

    rgb_frame = cv.cvtColor(frame, cv.COLOR_BGR2RGB)
    try:
        return detector.detect_faces(rgb_frame)
    except Exception:
        return []


def build_feature_extractor():
    feature_extractor = keras.applications.InceptionV3(
        weights="imagenet",
        include_top=False,
        pooling="avg",
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
    )
    preprocess_input = keras.applications.inception_v3.preprocess_input
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3))
    preprocessed = preprocess_input(inputs)
    outputs = feature_extractor(preprocessed)
    return keras.Model(inputs, outputs, name="feature_extractor")


feature_extractor = build_feature_extractor()
sequence_model = keras.models.load_model(MODEL_PATH)


def get_face_region_first_frame(frame, previous_box=None):
    frame = normalize_frame(frame)
    if frame is None:
        return None, previous_box, False

    h, w = frame.shape[:2]
    face_found = False

    if previous_box is None:
        detections = detect_faces_safe(frame)

        if detections:
            x, y, width, height = detections[0]["box"]
            face_found = True

            x = max(0, x)
            y = max(0, y)
            width = max(1, width)
            height = max(1, height)

            if x + width > w:
                width = w - x
            if y + height > h:
                height = h - y

            previous_box = (x, y, width, height)
        else:
            return cv.resize(frame, (IMG_SIZE, IMG_SIZE)), None, face_found

    x, y, width, height = previous_box
    face_region = frame[y : y + height, x : x + width]

    if face_region.size == 0:
        return cv.resize(frame, (IMG_SIZE, IMG_SIZE)), None, face_found

    return face_region, previous_box, True


def load_video(video_path, max_frames=20, resize=(IMG_SIZE, IMG_SIZE), skip_frames=2):
    cap = cv.VideoCapture(video_path)
    if not cap.isOpened():
        cap.release()
        raise gr.Error("Could not open the uploaded video. Please try a different file format.")

    frames = []
    frame_count = 0
    previous_box = None
    face_detected = False

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % skip_frames == 0:
            frame, previous_box, found_face = get_face_region_first_frame(frame, previous_box)
            face_detected = face_detected or found_face
            if frame is None or frame.size == 0:
                continue
            frame = cv.resize(frame, resize)
            frame = frame[:, :, [2, 1, 0]]
            frames.append(frame)
            if len(frames) == max_frames:
                break
        frame_count += 1

    cap.release()
    return np.array(frames), face_detected


def prepare_video(frames):
    n = min(MAX_SEQ_LENGTH, len(frames))
    batch = frames[:n]
    features = feature_extractor.predict(batch, verbose=0)

    frame_features = np.zeros((1, MAX_SEQ_LENGTH, NUM_FEATURES), dtype="float32")
    frame_mask = np.zeros((1, MAX_SEQ_LENGTH), dtype="bool")
    frame_features[0, :n, :] = features
    frame_mask[0, :n] = True
    return frame_features, frame_mask


def predict(video_path):
    if not video_path:
        raise gr.Error("Please upload a video before analyzing.")

    try:
        frames, face_detected = load_video(video_path)
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"Failed to process the video: {exc}") from exc

    if len(frames) == 0:
        raise gr.Error("No frames could be extracted from the video. The file may be empty or corrupt.")

    if not face_detected:
        raise gr.Error(
            "No face was detected in the video. Please upload a video with a clearly visible face."
        )

    try:
        frame_features, frame_mask = prepare_video(frames)
        probabilities = sequence_model.predict([frame_features, frame_mask], verbose=0)[0]
    except Exception as exc:
        raise gr.Error(f"Model inference failed: {exc}") from exc

    result = {name: round(probabilities[i] * 100, 2) for i, name in enumerate(CLASS_NAMES)}
    return result["fake"], result["real"]


html_navbar = """
<div class='nav-bar' style='display: flex; justify-content: flex-end; padding: 20px; background: #333;'>
    <ul style='list-style: none; display: flex; gap: 20px; margin: 0; padding: 0;'>
        <li style='display: inline;'><button onclick="window.location.replace('http://localhost:8000/main.html')" style='background:none; border:none; color:white; font-size:18px; padding:10px 15px; cursor:pointer;'>Home</button></li>
        <li style='display: inline;'><button onclick="window.location.replace('http://127.0.0.1:7860')" style='background:none; border:none; color:white; font-size:18px; padding:10px 15px; cursor:pointer;'>Test a Video</button></li>
        <li style='display: inline;'><button onclick="window.location.replace('http://localhost:8000/contact.html')" style='background:none; border:none; color:white; font-size:18px; padding:10px 15px; cursor:pointer;'>Contact Us</button></li>
        <li style='display: inline;'><button onclick="window.location.replace('http://localhost:8000/about.html')" style='background:none; border:none; color:white; font-size:18px; padding:10px 15px; cursor:pointer;'>About Us</button></li>
    </ul>
</div>
"""

with gr.Blocks() as demo:
    gr.HTML(html_navbar)

    gr.HTML(
        """
    <style>
        body {
            background-color: white !important;
            color: black !important;
        }
        label.svelte-1ipelgc {
            font-size: 1.2rem !important;
            font-weight: bold;
        }
        input[type='number'] {
            font-size: 1.1rem !important;
        }
        .svelte-1ipelgc span {
            font-size: 1.1rem !important;
        }
        .analyze-btn {
            background-color: #4CAF50 !important;
            color: white !important;
            font-size: 1.2rem !important;
            padding: 10px 24px !important;
        }
    </style>
    """
    )

    with gr.Row():
        with gr.Column(scale=1):
            video_input = gr.Video(label="Upload and Preview Video")
        with gr.Column(scale=1):
            fake_slider = gr.Slider(
                minimum=0, maximum=100, step=0.1, label="Fake Probability", interactive=False
            )
            real_slider = gr.Slider(
                minimum=0, maximum=100, step=0.1, label="Real Probability", interactive=False
            )
            submit_btn = gr.Button("Analyze Video", elem_classes=["analyze-btn"])

    submit_btn.click(predict, inputs=video_input, outputs=[fake_slider, real_slider])

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1")
