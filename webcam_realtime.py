import os
import json
import time

import cv2
import numpy as np
import tensorflow as tf

from predict import load_model_and_labels, detect_largest_face, preprocess

MODEL_DIR = os.path.join(os.path.dirname(__file__), 'model')
MODEL_PATH = os.path.join(MODEL_DIR, 'emotion_model.h5')
LABELS_PATH = os.path.join(MODEL_DIR, 'labels.json')


def main(camera_index: int = 0, size: int = 128):
    model, class_names = load_model_and_labels(MODEL_PATH, LABELS_PATH)
    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        print("Cannot open camera")
        return

    fps_t0 = time.time()
    frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            face, box = detect_largest_face(frame)
            inp = preprocess(face, target_size=size)
            probs = model.predict(inp, verbose=0)[0]
            idx = int(np.argmax(probs))
            label = class_names[idx]
            conf = float(probs[idx])

            x, y, w, h = box
            cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 200, 0), 2)
            cv2.putText(frame, f"{label} {conf*100:.1f}%", (x, max(0, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,200,0), 2, cv2.LINE_AA)

            frames += 1
            if frames % 10 == 0:
                fps = frames / (time.time() - fps_t0)
                cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)

            cv2.imshow('Classroom Emotion - Webcam', frame)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord('q'):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
