"""
Simple Real-Time Drone Detection System (OpenCV + Lightweight MobileNetV2 CNN).

How it works:
1. Video / Webcam Mode:
   - Stage 1 (OpenCV Motion Detector): Uses MOG2 background subtraction + contours
     to quickly find moving objects in the frame.
   - Stage 2 (Lightweight CNN Verifier): Crops each moving object and runs our
     trained MobileNetV2 TFLite model (`models/drone_classifier.tflite`) to verify
     whether it is actually a drone (filtering out clouds, shadows, and noise).
   - Stage 3 (Temporal Confirmation): Confirms a drone when it is seen in at least
     3 out of the last 5 frames, then triggers an alert beep, saves a snapshot,
     records a 5-second video clip, and emails it via SMTP (if configured).

2. Single Image Mode (`--image path/to/photo.jpg`):
   - Proposes candidate regions using OpenCV edges + full-frame scan and verifies
     them with the CNN classifier.

Usage:
    python main.py                         # Runs demo video (samples/demo_drone_feed.mp4)
    python main.py --source 0              # Runs live webcam
    python main.py --source video.mp4      # Runs on any video file
    python main.py --image photo.jpg       # Detects drone in a single image
    python main.py --demo --headless       # Runs without opening a window
    python main.py --test-email            # Test SMTP login and send a test email
    python main.py --email-to you@mail.com # Override recipient email address
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from email.message import EmailMessage
import os
from pathlib import Path
import smtplib
import threading
import time
import warnings

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
warnings.filterwarnings("ignore", category=UserWarning)

import cv2
import numpy as np

try:
    import winsound
except ImportError:
    winsound = None  # Non-Windows systems

# ---------------------------------------------------------------------------
# Project Paths & Default Settings
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DEMO_VIDEO = BASE_DIR / "samples" / "demo_drone_feed.mp4"
DEFAULT_TFLITE_MODEL = BASE_DIR / "models" / "drone_classifier.tflite"
DEFAULT_KERAS_MODEL = BASE_DIR / "models" / "drone_classifier.keras"
SNAPSHOTS_DIR = BASE_DIR / "snapshots"
EVIDENCE_DIR = BASE_DIR / "evidence"
ENV_FILE = BASE_DIR / ".env"

CNN_THRESHOLD = 0.65        # Minimum CNN confidence (0..1) to accept as a drone
MIN_CONTOUR_AREA = 180      # Ignore tiny pixel noise
TEMPORAL_WINDOW = 5         # Look at last 5 frames
TEMPORAL_MIN_HITS = 3       # Require drone in >= 3 of last 5 frames
ALERT_COOLDOWN_SEC = 5.0    # Wait at least 5s between alert beeps / snapshots
EMAIL_COOLDOWN_SEC = 30.0   # Wait at least 30s between automatic alert recordings/emails
RECORD_DURATION_SEC = 5.0   # Length of recorded video clip shared via email
RECORD_FPS = 20.0           # Playback FPS for saved video clips
PRE_EVENT_SECONDS = 1.5     # Include 1.5s of footage before drone confirmation
MAX_EMAIL_VIDEO_MB = 20.0   # Keep attachment safely under standard 25 MB SMTP limit


class DroneClassifier:
    """Loads the trained TFLite (or Keras) CNN to score cropped candidate regions."""

    def __init__(self, tflite_path: Path, keras_path: Path) -> None:
        self.mode = "opencv_only"
        self.input_size = 96
        self._interp = None
        self._inp_idx = 0
        self._out_idx = 0
        self._keras_model = None

        if tflite_path.exists():
            import tensorflow as tf

            self._interp = tf.lite.Interpreter(model_path=str(tflite_path))
            self._interp.allocate_tensors()
            inp_info = self._interp.get_input_details()[0]
            self._inp_idx = inp_info["index"]
            self._out_idx = self._interp.get_output_details()[0]["index"]
            self.input_size = int(inp_info["shape"][1])
            self.mode = "MobileNetV2 (TFLite)"
            print(f"[INFO] Loaded fast TFLite model: {tflite_path.name}")
        elif keras_path.exists():
            import tensorflow as tf

            self._keras_model = tf.keras.models.load_model(str(keras_path))
            self.input_size = int(self._keras_model.input_shape[1])
            self.mode = "MobileNetV2 (Keras)"
            print(f"[INFO] Loaded Keras model: {keras_path.name}")
        else:
            print("[WARN] No trained model found in models/. Using OpenCV shape/edge heuristic.")
            print("       Run 'python train_model.py' to train the CNN for higher accuracy.")

    def predict(self, frame_bgr: np.ndarray, box: tuple[int, int, int, int]) -> float:
        """Return drone probability (0.0 to 1.0) for a (x1, y1, x2, y2) bounding box."""
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = box
        # Add 15% context padding around the box so the CNN sees drone shape clearly
        pad_x = max(8, int((x2 - x1) * 0.15))
        pad_y = max(8, int((y2 - y1) * 0.15))
        cx1, cy1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        cx2, cy2 = min(w, x2 + pad_x), min(h, y2 + pad_y)
        crop = frame_bgr[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            return 0.0

        if self._interp is not None:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.input_size, self.input_size)).astype(np.float32)
            self._interp.set_tensor(self._inp_idx, resized[None, ...])
            self._interp.invoke()
            return float(self._interp.get_tensor(self._out_idx)[0][0])

        if self._keras_model is not None:
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (self.input_size, self.input_size)).astype(np.float32)
            return float(self._keras_model(resized[None, ...], training=False).numpy()[0][0])

        # Fallback OpenCV heuristic (when no trained model exists yet)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        edge_density = float(np.count_nonzero(edges)) / max(1, edges.size)
        return min(0.95, 0.55 + edge_density * 2.5) if edge_density > 0.02 else 0.2


def merge_overlapping_boxes(
    detections: list[tuple[int, int, int, int, float]], iou_thresh: float = 0.25
) -> list[tuple[int, int, int, int, float]]:
    """Simple Non-Maximum Suppression to remove duplicate overlapping boxes."""
    if not detections:
        return []

    # Sort highest confidence first
    dets = sorted(detections, key=lambda d: d[4], reverse=True)
    kept: list[tuple[int, int, int, int, float]] = []

    while dets:
        best = dets.pop(0)
        kept.append(best)
        bx1, by1, bx2, by2, _ = best
        b_area = max(1, (bx2 - bx1) * (by2 - by1))

        remaining = []
        for cand in dets:
            cx1, cy1, cx2, cy2, _ = cand
            ix1, iy1 = max(bx1, cx1), max(by1, cy1)
            ix2, iy2 = min(bx2, cx2), min(by2, cy2)
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            c_area = max(1, (cx2 - cx1) * (cy2 - cy1))
            iou = inter / float(b_area + c_area - inter)
            if iou < iou_thresh:
                remaining.append(cand)
        dets = remaining

    return kept


def find_moving_candidates(
    frame_bgr: np.ndarray, bg_subtractor: cv2.BackgroundSubtractorMOG2
) -> list[tuple[int, int, int, int]]:
    """Stage 1 (Video): Find moving object bounding boxes using background subtraction."""
    h, w = frame_bgr.shape[:2]
    fg_mask = bg_subtractor.apply(frame_bgr)

    # Clean small speckle noise and connect nearby drone parts (body + rotors)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)
    fg_mask = cv2.dilate(fg_mask, kernel, iterations=2)

    contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    max_area = w * h * 0.35

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < MIN_CONTOUR_AREA or area > max_area:
            continue
        x, y, bw, bh = cv2.boundingRect(cnt)
        aspect = bw / max(1.0, float(bh))
        if 0.35 <= aspect <= 4.5:
            boxes.append((x, y, x + bw, y + bh))

    return boxes


def find_static_candidates(frame_bgr: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Stage 1 (Single Image): Propose candidate object regions using edge contours."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    closed = cv2.dilate(edges, kernel, iterations=2)

    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[tuple[int, int, int, int]] = []
    for cnt in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
        x, y, bw, bh = cv2.boundingRect(cnt)
        if bw * bh >= 900:
            boxes.append((x, y, x + bw, y + bh))
    return boxes


def play_alert_beep() -> None:
    """Play a short alert sound in a background thread so video never freezes."""
    def _beep() -> None:
        if winsound is not None:
            try:
                winsound.Beep(1200, 180)
                winsound.Beep(1500, 180)
            except RuntimeError:
                pass
        else:
            print("\a", end="", flush=True)

    threading.Thread(target=_beep, daemon=True).start()


def save_snapshot(frame_bgr: np.ndarray, prefix: str = "drone") -> Path:
    """Save an annotated snapshot image into snapshots/."""
    SNAPSHOTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
    out_path = SNAPSHOTS_DIR / f"{prefix}_{stamp}.jpg"
    cv2.imwrite(str(out_path), frame_bgr)
    return out_path


# ---------------------------------------------------------------------------
# Video Clip Recording & SMTP Email Sharing
# ---------------------------------------------------------------------------
def load_env_file(env_path: Path = ENV_FILE) -> None:
    """Load key=value pairs from .env into environment variables if the file exists."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key:
            os.environ.setdefault(key, val)


@dataclass
class EmailConfig:
    """SMTP configuration loaded from .env or system environment variables."""

    smtp_host: str
    smtp_port: int
    sender_email: str
    sender_password: str
    receiver_email: str
    enabled: bool = True

    @classmethod
    def from_env(cls, receiver_override: str | None = None, enabled: bool = True) -> "EmailConfig":
        sender = os.environ.get("SENDER_EMAIL", "").strip()
        password = os.environ.get("SENDER_PASSWORD", "").strip()
        receiver = (receiver_override or os.environ.get("RECEIVER_EMAIL", "")).strip()
        return cls(
            smtp_host=os.environ.get("SMTP_HOST", "smtp.gmail.com").strip() or "smtp.gmail.com",
            smtp_port=int(os.environ.get("SMTP_PORT", "587") or 587),
            sender_email=sender,
            sender_password=password,
            receiver_email=receiver,
            enabled=enabled,
        )

    def is_configured(self) -> bool:
        """True when all required SMTP fields are filled with real values."""
        if not self.enabled:
            return False
        placeholders = {"your_email@gmail.com", "your_16_char_app_password", "receiver_email@gmail.com"}
        values = (self.sender_email, self.sender_password, self.receiver_email)
        return all(v and v not in placeholders for v in values)


def send_video_email(
    video_path: Path | None,
    email_cfg: EmailConfig,
    confidence: float = 0.0,
    snapshot_path: Path | None = None,
    is_test: bool = False,
) -> bool:
    """Send a recorded drone detection video (and optional snapshot) over SMTP."""
    if not email_cfg.is_configured():
        print("[EMAIL] Missing SMTP settings. Fill SENDER_EMAIL, SENDER_PASSWORD, RECEIVER_EMAIL in .env")
        return False

    if "@gamil." in email_cfg.sender_email.lower():
        print(f"[EMAIL WARN] SENDER_EMAIL '{email_cfg.sender_email}' looks like a typo for '@gmail.com'.")

    msg = EmailMessage()
    if is_test:
        msg["Subject"] = f"[DRONE SYSTEM] Test Email ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})"
        msg.set_content("Your SMTP email alert configuration is working correctly!")
    else:
        msg["Subject"] = f"[DRONE ALERT] Recorded Drone Clip ({datetime.now().strftime('%Y-%m-%d %H:%M:%S')})"
        body_lines = [
            "Drone Detection Alert",
            "---------------------",
            f"Time      : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        ]
        if confidence > 0:
            body_lines.append(f"Confidence: {confidence:.1f}%")
        if video_path and video_path.exists():
            size_mb = video_path.stat().st_size / (1024 * 1024)
            body_lines.append(f"Video Clip: {video_path.name} ({size_mb:.2f} MB)")
        body_lines.append("\nSent automatically by Simple Drone Detection System.")
        msg.set_content("\n".join(body_lines))

    msg["From"] = email_cfg.sender_email
    msg["To"] = email_cfg.receiver_email

    # Attach recorded video clip if within size limit
    if video_path and video_path.exists():
        size_mb = video_path.stat().st_size / (1024 * 1024)
        if size_mb <= MAX_EMAIL_VIDEO_MB:
            subtype = "mp4" if video_path.suffix.lower() == ".mp4" else "x-msvideo"
            msg.add_attachment(
                video_path.read_bytes(),
                maintype="video",
                subtype=subtype,
                filename=video_path.name,
            )
        else:
            print(f"[EMAIL WARN] Video {video_path.name} is {size_mb:.1f} MB (> {MAX_EMAIL_VIDEO_MB} MB); skipping attachment.")

    # Attach snapshot image if available
    if snapshot_path and snapshot_path.exists():
        msg.add_attachment(
            snapshot_path.read_bytes(),
            maintype="image",
            subtype="jpeg",
            filename=snapshot_path.name,
        )

    stage = "connect"
    try:
        if email_cfg.smtp_port == 465:
            server = smtplib.SMTP_SSL(email_cfg.smtp_host, email_cfg.smtp_port, timeout=25)
        else:
            server = smtplib.SMTP(email_cfg.smtp_host, email_cfg.smtp_port, timeout=25)

        with server:
            server.ehlo()
            if email_cfg.smtp_port != 465:
                stage = "starttls"
                server.starttls()
                server.ehlo()
            stage = "login"
            server.login(email_cfg.sender_email, email_cfg.sender_password)
            stage = "send"
            server.send_message(msg)
        print(f"[EMAIL] Sent {'test email' if is_test else 'video alert'} to {email_cfg.receiver_email}")
        return True
    except (smtplib.SMTPAuthenticationError, smtplib.SMTPServerDisconnected) as exc:
        if stage == "login":
            print(f"[EMAIL ERROR] Login rejected by {email_cfg.smtp_host}: {exc}")
            print("              Check SENDER_EMAIL (e.g. @gmail.com) and use a 16-char Gmail App Password in .env.")
        else:
            print(f"[EMAIL ERROR] SMTP connection closed during {stage}: {exc}")
        return False
    except Exception as exc:
        print(f"[EMAIL ERROR] Could not send email during {stage}: {exc}")
        return False


class VideoClipRecorder:
    """Records short pre-event + post-event video clips to evidence/ without blocking."""

    def __init__(self, output_dir: Path = EVIDENCE_DIR) -> None:
        self.output_dir = output_dir
        self.ring_buffer: deque[np.ndarray] = deque(maxlen=int(PRE_EVENT_SECONDS * RECORD_FPS))
        self.writer: cv2.VideoWriter | None = None
        self.active_path: Path | None = None
        self.last_saved_path: Path | None = None
        self.frames_remaining = 0
        self.confidence = 0.0
        self.snapshot_path: Path | None = None

    @property
    def is_recording(self) -> bool:
        return self.writer is not None

    def push_frame(self, frame_bgr: np.ndarray) -> Path | None:
        """Add frame to pre-event buffer and write if recording. Returns finished path when done."""
        self.ring_buffer.append(frame_bgr.copy())
        if self.writer is None:
            return None

        self.writer.write(frame_bgr)
        self.frames_remaining -= 1
        if self.frames_remaining <= 0:
            return self.stop()
        return None

    def start(self, prefix: str = "drone_clip", confidence: float = 0.0, snapshot_path: Path | None = None) -> Path | None:
        """Start recording a 5-second video clip (including buffered pre-event frames)."""
        if self.is_recording or not self.ring_buffer:
            return None

        self.output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self.output_dir / f"{prefix}_{stamp}.mp4"

        h, w = self.ring_buffer[-1].shape[:2]
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), RECORD_FPS, (w, h))
        if not writer.isOpened():
            out_path = out_path.with_suffix(".avi")
            writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"XVID"), RECORD_FPS, (w, h))
        if not writer.isOpened():
            print("[WARN] Could not open VideoWriter to record clip.")
            return None

        # Write pre-event frames first so the clip shows how the drone entered
        for buffered in list(self.ring_buffer)[:-1]:
            writer.write(buffered)

        self.writer = writer
        self.active_path = out_path
        self.confidence = confidence
        self.snapshot_path = snapshot_path
        self.frames_remaining = max(1, int((RECORD_DURATION_SEC - PRE_EVENT_SECONDS) * RECORD_FPS))
        print(f"[REC] Recording {RECORD_DURATION_SEC:.0f}s clip -> {out_path.name}")
        return out_path

    def stop(self) -> Path | None:
        """Finalize and close the active video file."""
        if self.writer is None:
            return None
        self.writer.release()
        self.writer = None
        finished = self.active_path
        self.active_path = None
        self.last_saved_path = finished
        self.frames_remaining = 0
        if finished is not None:
            print(f"[REC] Saved clip: {finished.name}")
        return finished


def draw_overlay(
    frame_bgr: np.ndarray,
    detections: list[tuple[int, int, int, int, float]],
    confirmed: bool,
    fps: float,
    model_name: str,
    sound_on: bool,
    is_recording: bool = False,
    status_msg: str = "",
) -> np.ndarray:
    """Draw bounding boxes, confidence scores, and a clean status HUD."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    # Bounding boxes
    box_color = (0, 0, 255) if confirmed else (0, 215, 255)
    for x1, y1, x2, y2, conf in detections:
        cv2.rectangle(vis, (x1, y1), (x2, y2), box_color, 2)
        label = f"DRONE {conf * 100:.1f}%"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(vis, (x1, max(0, y1 - th - 10)), (x1 + tw + 10, y1), box_color, -1)
        cv2.putText(
            vis, label, (x1 + 5, max(th + 4, y1 - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA
        )

    # Top status banner
    banner_color = (0, 0, 180) if confirmed else (25, 95, 45)
    cv2.rectangle(vis, (0, 0), (w, 36), banner_color, -1)
    status_text = (
        f"ALERT: DRONE CONFIRMED ({len(detections)})"
        if confirmed
        else "STATUS: MONITORING AIRSPACE"
    )
    rec_tag = "   |   [REC]" if is_recording else ""
    info_right = f"FPS: {fps:.1f}" if fps > 0 else "IMAGE MODE"
    info_text = f"{status_text}   |   {info_right}   |   Model: {model_name}{rec_tag}"
    cv2.putText(
        vis, info_text, (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 2, cv2.LINE_AA
    )

    # Bottom controls bar
    cv2.rectangle(vis, (0, h - 30), (w, h), (20, 20, 25), -1)
    footer = f"[Q] Quit  [S] Snap  [R] Rec  [E] Email  [P] Pause  [A] Sound:{'ON' if sound_on else 'OFF'}"
    if status_msg:
        footer = f"{footer}  |  {status_msg}"
    cv2.putText(
        vis, footer, (12, h - 9),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (210, 220, 230), 1, cv2.LINE_AA
    )
    return vis


def run_image_mode(image_path: Path, classifier: DroneClassifier, headless: bool) -> int:
    """Detect drones in a single image file."""
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"[ERROR] Could not read image: {image_path}")
        return 1

    candidates = find_static_candidates(frame)
    detections: list[tuple[int, int, int, int, float]] = []
    for box in candidates:
        prob = classifier.predict(frame, box)
        if prob >= CNN_THRESHOLD:
            detections.append((*box, prob))

    # Fallback to full-frame classification only if no tighter contour box matched
    if not detections:
        h, w = frame.shape[:2]
        full_prob = classifier.predict(frame, (0, 0, w, h))
        if full_prob >= CNN_THRESHOLD:
            detections.append((0, 0, w, h, full_prob))

    detections = merge_overlapping_boxes(detections)
    confirmed = len(detections) > 0
    vis = draw_overlay(frame, detections, confirmed, fps=0.0, model_name=classifier.mode, sound_on=False)

    print(f"[IMAGE] {image_path.name} -> {len(detections)} drone(s) detected.")
    for idx, (x1, y1, x2, y2, prob) in enumerate(detections, start=1):
        print(f"  #{idx}: bbox=({x1}, {y1}, {x2}, {y2}), confidence={prob * 100:.1f}%")

    if confirmed:
        snap = save_snapshot(vis, prefix="image_detect")
        print(f"[INFO] Saved annotated output to: {snap}")

    if not headless:
        cv2.imshow("Simple Drone Detection (Image)", vis)
        print("Press any key on the image window to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    return 0


def run_video_mode(
    source: int | str,
    classifier: DroneClassifier,
    email_cfg: EmailConfig,
    loop_video: bool = True,
    headless: bool = False,
    sound_enabled: bool = True,
    max_seconds: float = 0.0,
) -> int:
    """Run real-time drone detection on webcam or video file."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Could not open video source: {source}")
        return 1

    bg_subtractor = cv2.createBackgroundSubtractorMOG2(
        history=60, varThreshold=28, detectShadows=False
    )
    recorder = VideoClipRecorder()
    history: deque[bool] = deque(maxlen=TEMPORAL_WINDOW)
    last_alert_time = 0.0
    last_email_record_time = 0.0
    last_snapshot_path: Path | None = None
    email_threads: list[threading.Thread] = []
    paused = False
    status_msg = ""
    status_until = 0.0
    t_start = time.time()
    prev_time = time.perf_counter()
    fps = 0.0
    last_frame: np.ndarray | None = None
    last_vis: np.ndarray | None = None

    def dispatch_email(video_path: Path, conf: float, snap_path: Path | None) -> None:
        if not email_cfg.is_configured():
            return
        t = threading.Thread(
            target=send_video_email,
            args=(video_path, email_cfg, conf, snap_path),
            daemon=False,
        )
        t.start()
        email_threads.append(t)

    print(f"[INFO] Running detection on source={source} | Model={classifier.mode}")
    if email_cfg.is_configured():
        print(f"[INFO] SMTP email alerts enabled -> {email_cfg.receiver_email}")
    else:
        print("[INFO] SMTP email alerts disabled (fill .env from .env.example to enable).")
    if not headless:
        print("[INFO] Controls: Q=Quit, S=Snapshot, R=Record 5s, E=Email Clip, P=Pause, A=Sound")

    try:
        while True:
            if max_seconds > 0 and (time.time() - t_start) >= max_seconds:
                break

            if not paused:
                ok, frame = cap.read()
                if not ok:
                    if loop_video and isinstance(source, str):
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    break

                # Resize very large frames for fast CPU processing
                if frame.shape[1] > 960:
                    scale = 960.0 / frame.shape[1]
                    frame = cv2.resize(frame, (960, int(frame.shape[0] * scale)))

                last_frame = frame

                # Stage 1: OpenCV moving-object candidates
                candidates = find_moving_candidates(frame, bg_subtractor)

                # Stage 2: Verify each candidate with lightweight CNN
                raw_detections: list[tuple[int, int, int, int, float]] = []
                for box in candidates:
                    prob = classifier.predict(frame, box)
                    if prob >= CNN_THRESHOLD:
                        raw_detections.append((*box, prob))

                detections = merge_overlapping_boxes(raw_detections)

                # Stage 3: Temporal confirmation (reduce single-frame flicker)
                history.append(len(detections) > 0)
                confirmed = sum(history) >= TEMPORAL_MIN_HITS

                now = time.time()
                best_conf = detections[0][4] * 100.0 if detections else 0.0
                if confirmed and detections and (now - last_alert_time) >= ALERT_COOLDOWN_SEC:
                    last_alert_time = now
                    print(f"[ALERT] Drone confirmed! Confidence: {best_conf:.1f}%")
                    if sound_enabled:
                        play_alert_beep()

                # Calculate live FPS
                curr_time = time.perf_counter()
                dt = max(1e-4, curr_time - prev_time)
                fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                prev_time = curr_time

                msg = status_msg if now < status_until else ""
                last_vis = draw_overlay(
                    frame,
                    detections,
                    confirmed,
                    fps,
                    classifier.mode,
                    sound_enabled,
                    is_recording=recorder.is_recording,
                    status_msg=msg,
                )

                # Auto-save snapshot and start a 5s video clip recording on confirmation
                if confirmed and detections and last_alert_time == now:
                    snap_path = save_snapshot(last_vis, prefix="drone_alert")
                    last_snapshot_path = snap_path
                    print(f"[SNAPSHOT] Saved: {snap_path.name}")
                    status_msg = f"Saved {snap_path.name}"
                    status_until = now + 2.5

                    if not recorder.is_recording and (now - last_email_record_time) >= EMAIL_COOLDOWN_SEC:
                        last_email_record_time = now
                        recorder.start(
                            prefix="drone_alert",
                            confidence=best_conf,
                            snapshot_path=snap_path,
                        )

                # Feed annotated frame into recorder; email once clip finishes
                finished_clip = recorder.push_frame(last_vis)
                if finished_clip is not None:
                    dispatch_email(finished_clip, recorder.confidence, recorder.snapshot_path)
                    status_msg = f"Clip saved: {finished_clip.name}"
                    status_until = time.time() + 2.5

            if not headless and last_vis is not None:
                cv2.imshow("Simple Drone Detection System", last_vis)
                key = cv2.waitKey(20) & 0xFF
                if key in (ord("q"), 27):  # Q or ESC
                    break
                if key == ord("p"):
                    paused = not paused
                elif key == ord("a"):
                    sound_enabled = not sound_enabled
                    status_msg = f"Sound {'ON' if sound_enabled else 'OFF'}"
                    status_until = time.time() + 2.0
                elif key == ord("s") and last_vis is not None:
                    snap_path = save_snapshot(last_vis, prefix="manual")
                    last_snapshot_path = snap_path
                    print(f"[SNAPSHOT] Saved manual snapshot: {snap_path.name}")
                    status_msg = f"Saved {snap_path.name}"
                    status_until = time.time() + 2.5
                elif key == ord("r") and not recorder.is_recording:
                    if recorder.start(prefix="manual_clip", confidence=0.0, snapshot_path=last_snapshot_path):
                        status_msg = "Recording 5s clip..."
                        status_until = time.time() + 2.5
                elif key == ord("e"):
                    if recorder.last_saved_path and recorder.last_saved_path.exists():
                        if email_cfg.is_configured():
                            dispatch_email(recorder.last_saved_path, recorder.confidence, last_snapshot_path)
                            status_msg = "Sending email..."
                        else:
                            print("[EMAIL] Configure SENDER_EMAIL, SENDER_PASSWORD, RECEIVER_EMAIL in .env first.")
                            status_msg = "Set .env for email"
                        status_until = time.time() + 2.5
                    else:
                        status_msg = "No recorded clip yet"
                        status_until = time.time() + 2.0
            elif headless and last_frame is not None:
                time.sleep(0.01)

    except KeyboardInterrupt:
        pass
    finally:
        # Finalize any active recording and send before shutting down
        if recorder.is_recording:
            finished_clip = recorder.stop()
            if finished_clip is not None:
                dispatch_email(finished_clip, recorder.confidence, recorder.snapshot_path)
        for t in email_threads:
            t.join(timeout=20.0)
        cap.release()
        if not headless:
            cv2.destroyAllWindows()

    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple Beginner-Friendly Drone Detection System")
    parser.add_argument(
        "--source",
        default=None,
        help="Camera index (e.g. 0) or path to a video file",
    )
    parser.add_argument(
        "--image",
        default=None,
        help="Path to a single image file to detect drones",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run using the built-in sample video (samples/demo_drone_feed.mp4)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without opening an OpenCV display window",
    )
    parser.add_argument(
        "--no-sound",
        action="store_true",
        help="Disable alert beep sound",
    )
    parser.add_argument(
        "--no-email",
        action="store_true",
        help="Disable automatic SMTP email video alerts",
    )
    parser.add_argument(
        "--email-to",
        default=None,
        help="Override recipient email address (defaults to RECEIVER_EMAIL in .env)",
    )
    parser.add_argument(
        "--test-email",
        "--email-test",
        dest="email_test",
        action="store_true",
        help="Test SMTP settings in .env by sending a test email, then exit",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Automatically stop after N seconds (useful for quick tests)",
    )
    return parser.parse_args()


def main() -> int:
    load_env_file()
    args = parse_args()
    email_cfg = EmailConfig.from_env(receiver_override=args.email_to, enabled=not args.no_email)

    if args.email_test:
        if not email_cfg.is_configured():
            print("[EMAIL ERROR] Configure SENDER_EMAIL, SENDER_PASSWORD, and RECEIVER_EMAIL in .env first.")
            return 1
        print(f"[EMAIL TEST] Connecting to {email_cfg.smtp_host}:{email_cfg.smtp_port} as {email_cfg.sender_email}...")
        return 0 if send_video_email(None, email_cfg, is_test=True) else 1

    classifier = DroneClassifier(DEFAULT_TFLITE_MODEL, DEFAULT_KERAS_MODEL)

    if args.image:
        return run_image_mode(Path(args.image), classifier, headless=args.headless)

    if args.source is not None:
        source: int | str = int(args.source) if args.source.isdigit() else args.source
        loop_video = False
    elif args.demo or DEFAULT_DEMO_VIDEO.exists():
        if not DEFAULT_DEMO_VIDEO.exists():
            print(f"[ERROR] Demo video not found at {DEFAULT_DEMO_VIDEO}")
            return 1
        source = str(DEFAULT_DEMO_VIDEO)
        loop_video = True
    else:
        source = 0
        loop_video = False

    return run_video_mode(
        source=source,
        classifier=classifier,
        email_cfg=email_cfg,
        loop_video=loop_video,
        headless=args.headless,
        sound_enabled=not args.no_sound,
        max_seconds=args.max_seconds,
    )


if __name__ == "__main__":
    raise SystemExit(main())
