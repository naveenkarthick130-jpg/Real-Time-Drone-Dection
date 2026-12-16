# Simple Drone Detection System (Final-Year Project)

A lightweight, beginner-friendly **Real-Time Drone Detection System** built with **OpenCV** and a **MobileNetV2 CNN (TensorFlow / TFLite)**.

## How It Works (2-Stage Pipeline)
1. **Stage 1 — Fast Candidate Detection (OpenCV):**
   - On video/webcam: uses `MOG2` background subtraction + contour filtering to quickly find moving aerial objects.
   - On single images: uses Canny edge contours to locate candidate objects.
2. **Stage 2 — CNN Verification (MobileNetV2 TFLite):**
   - Crops each candidate box and runs our lightweight trained MobileNetV2 classifier (`models/drone_classifier.tflite`) to confirm whether it is a **Drone** or **Background** (clouds, shadows, noise).
3. **Stage 3 — Temporal Confirmation & Alerting:**
   - Confirms a drone when detected in at least **3 of the last 5 frames**, draws the bounding box & confidence score, plays a short alert beep, and saves a snapshot to `snapshots/`.

## Project Structure
```text
drone-dection-main/
├── main.py              # Main detection script (video, webcam, demo, and single image)
├── train_model.py       # Script to train the MobileNetV2 drone-vs-background classifier
├── requirements.txt     # Minimal Python dependencies
├── models/
│   ├── drone_classifier.keras   # Trained Keras model
│   └── drone_classifier.tflite  # Fast CPU TFLite model (~4 ms per crop)
├── data/                # Training dataset (Pascal VOC XML + images)
├── samples/             # Demo video (demo_drone_feed.mp4)
└── snapshots/           # Saved detection screenshots
```

## Setup
Using the existing virtual environment (`env`):
```powershell
env\Scripts\activate
```
Or create a fresh environment:
```bash
python -m venv env
env\Scripts\activate
pip install -r requirements.txt
```

## Usage

### 1. Run Detection (Demo Video — Default)
```bash
python main.py
```

### Email Video Alert Setup
1. Copy `.env.example` to `.env`.
2. Set `SENDER_EMAIL`, `SENDER_PASSWORD`, and `RECEIVER_EMAIL`.
3. For Gmail, use a 16-character Google App Password, not the normal account password.
4. Test the SMTP configuration:
```bash
python main.py --email-test
```
When a drone is confirmed, the app saves a 5-second clip under `evidence/` and emails it with its snapshot.

### 2. Run on Live Webcam
```bash
python main.py --source 0
```

### 3. Run on Any Video File
```bash
python main.py --source path/to/video.mp4
```

### 4. Detect Drone in a Single Image
```bash
python main.py --image data/raw/drone_dataset_uav/1-163-_jpeg.rf.ecd26c75b613b70a88e057907ebe7d4b.jpg
```

### 5. Keyboard Controls (While Window is Open)
- `Q` or `ESC` — Quit
- `S` — Save manual snapshot to `snapshots/`
- `P` — Pause / Resume video
- `A` — Toggle alert beep ON / OFF

### 6. Re-Train the CNN Classifier (Optional)
A pre-trained model is already saved in `models/`. To re-train from `data/raw/drone_dataset_uav/`:
```bash
python train_model.py
```
