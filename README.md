# 🎓 Classroom Emotion Detection System

End-to-end Python project to detect classroom emotions from facial expressions using a synthetic dataset, a CNN (MobileNetV2), and a Streamlit app.

## 📂 Project Structure
```
classroom_emotion_detection/
├── dataset/
├── model/
│   └── emotion_model.h5 (after training)
├── train_model.py
├── predict.py
├── app.py
├── requirements.txt
└── README.md
```

## 🧠 Emotion Classes (14)
- attentive_focused
- interested_curious
- happy_satisfied
- excited_motivated
- confident
- neutral_calm
- thinking_reflective
- confused
- frustrated
- bored
- tired_sleepy
- distracted
- disinterested_unmotivated
- anxious_nervous

## ⚙️ Setup
1. Python 3.10+
2. Install deps:
   ```bash
   pip install -r requirements.txt
   ```

## 🧱 Dataset Generation
Synthetic images are auto-generated using OpenCV primitives (cartoon faces) with class-specific eye/brow/mouth patterns. No external dataset required.
- Default: 120 images per class at 128x128.
- Generated on the fly when training starts and saved under `dataset/CLASS_NAME/`.

## 🏋️ Model Training
Run:
```bash
python train_model.py --epochs 10 --per_class 120 --image_size 128 --batch_size 32
```
Outputs:
- `model/emotion_model.h5`
- `model/labels.json`
- `model/training_curves.png`

Adjust arguments as desired. The model is a MobileNetV2-based classifier trained with augmentations and a train/val split.

## 🔍 Predict from CLI
```bash
python predict.py path/to/image.jpg
```
Prints JSON with `label`, `confidence`, probability vector, and detected face box.

## 🖥️ Streamlit App
Start the app:
```bash
streamlit run app.py
```
Features:
- Upload image or use webcam (browser camera)
- Predicted label + confidence
- Bar chart of probabilities

## ➕ Bonus: Real-time Webcam (optional)
If you want a local OpenCV webcam demo with drawn boxes and labels, run:
```bash
python webcam_realtime.py
```
Press `Esc` to quit.

## Notes
- This synthetic dataset is intentionally simple; results reflect the stylized data. Replace `ensure_dataset` in `train_model.py` with real data loading for production.
- TensorFlow CPU is sufficient for this small model; GPU will be faster if available.
