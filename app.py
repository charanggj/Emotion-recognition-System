import os
import io
import json
from typing import Optional

import numpy as np
import cv2
import streamlit as st
import tensorflow as tf
from PIL import Image
import pandas as pd

from predict import load_model_and_labels, detect_largest_face, preprocess

st.set_page_config(page_title="🎓 Classroom Emotion Detection System", layout="centered")

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'emotion_model.h5')
LABELS_PATH = os.path.join(MODEL_DIR, 'labels.json')

@st.cache_resource(show_spinner=True)
def get_model_and_labels():
    return load_model_and_labels(MODEL_PATH, LABELS_PATH)


def infer(image_bgr: np.ndarray, model, class_names, size: int = 128):
    face, box = detect_largest_face(image_bgr)
    if face is None or box is None:
        return None, None, None, None

    inp = preprocess(face, target_size=size)
    probs = model.predict(inp, verbose=0)[0]
    idx = int(np.argmax(probs))
    return idx, probs, class_names[idx], box


def draw_box(img_bgr: np.ndarray, box, label: str = None):
    """
    Draw a rectangle and label on the image if a face box is provided.
    If box is None, returns the original image.
    """
    out = img_bgr.copy()
    
    if box is not None:
        x, y, w, h = box
        cv2.rectangle(out, (x, y), (x+w, y+h), (0, 200, 0), 2)
        if label:
            cv2.putText(out, label, (x, max(0, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,0), 2, cv2.LINE_AA)
    
    return out


st.title("🎓 Classroom Emotion Detection System")
st.write("Upload a photo or use your camera to detect classroom emotions.")

model, class_names = get_model_and_labels()

col1, col2 = st.columns(2)
with col1:
    uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])
with col2:
    camera_image = st.camera_input("Or take a picture")

image_bgr = None

if uploaded is not None:
    img = Image.open(uploaded).convert('RGB')
    image_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
elif camera_image is not None:
    img = Image.open(camera_image).convert('RGB')
    image_bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)

if image_bgr is not None:
    idx, probs, label, box = infer(image_bgr, model, class_names)
    
    vis = draw_box(image_bgr, box, label.replace('_', ' ').title() if label else None)
    st.image(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), caption="Detected Face", use_column_width=True)

    if box is None:
        st.warning("No face detected. Please upload a clearer image or try using the camera.")
    else:
        st.subheader(f"Prediction: {label.replace('_', ' ').title()}")
        st.caption(f"Confidence: {probs[idx]*100:.2f}%")

        # Bar chart of probabilities
        chart_df = pd.DataFrame({
            "Emotion": class_names,
            "Probability": probs.astype(float)
        }).set_index("Emotion")
        st.bar_chart(chart_df)
else:
    st.info("Please upload an image or capture one with your camera.")
