"""
SafeStore AI — Main Application
Real-time robbery and forced surrender detection.

Usage:
  python main.py                     # webcam
  python main.py --source 0          # webcam explicit
  python main.py --source rtsp://... # IP CCTV camera
  python main.py --no-model          # pose only, skip LSTM

Controls while running:
  Q = Quit
  R = Reset threat score
  S = Save snapshot manually
  P = Pause / Resume
"""
import cv2, time, argparse, os, sys, numpy as np
from datetime import datetime
from dotenv import load_dotenv
load_dotenv()

sys.path.insert(0, os.path.dirname(__file__))

from ai_engine.pose_extractor    import PoseExtractor
from ai_engine.threat_engine     import SmartThreatEngine
from ai_engine.hud               import draw_hud
from models.violence_lstm        import PoseClassifier
from models.weapon_detector      import WeaponDetector
from models.appearance_detector  import AppearanceDetector
from alerts.alert_system         import trigger_alert
from database.models             import init_db

THRESHOLD    = float(os.getenv("VIOLENCE_THRESHOLD", "0.80"))
SNAP_DIR     = os.path.join(os.path.dirname(__file__), "snapshots")
WINDOW_TITLE = "SafeStore AI  |  Q=Quit  R=Reset  S=Snap  P=Pause"


def parse_args():
    p = argparse.ArgumentParser(description="SafeStore AI")
    p.add_argument("--source",   default=os.getenv("CAMERA_SOURCE", "0"))
    p.add_argument("--no-model", action="store_true",
                   help="Run without LSTM (pose skeleton only)")
    return p.parse_args()


def open_camera(source):
    """Try multiple backends to open camera reliably on Windows."""
    try:
        src = int(source)
    except ValueError:
        # RTSP URL — open directly
        cap = cv2.VideoCapture(source)
        if cap.isOpened():
            print(f"[CAMERA] Opened RTSP: {source}")
            return cap
        return None

    backends = [
        (cv2.CAP_DSHOW, "DirectShow"),
        (cv2.CAP_MSMF,  "Media Foundation"),
        (cv2.CAP_ANY,   "Auto"),
    ]
    for idx in [src, 0, 1, 2]:
        for backend, name in backends:
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                ret, frame = cap.read()
                if ret and frame is not None:
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    cap.set(cv2.CAP_PROP_FPS, 15)
                    print(f"[CAMERA] Opened index {idx} via {name}")
                    return cap
                cap.release()
    return None


def main():
    args = parse_args()

    print("\n" + "="*60)
    print("   SafeStore AI — Robbery & Surrender Detection System")
    print("="*60)
    print(f"   Camera    : {args.source}")
    print(f"   Threshold : {THRESHOLD:.0%}")
    print(f"   Store     : {os.getenv('STORE_NAME', 'Not configured')}")
    print(f"   Location  : {os.getenv('STORE_LOCATION', 'Not configured')}")
    print("="*60 + "\n")

    # Initialize database
    init_db()

    # ── Load all AI components ─────────────────────────────────────────────
    print("[INIT] Loading components...\n")

    extractor  = PoseExtractor()
    engine     = SmartThreatEngine(window=15, alert_threshold=THRESHOLD)
    weapon_det = WeaponDetector()
    appear_det = AppearanceDetector()

    pose_clf = None
    if not args.no_model:
        pose_clf = PoseClassifier()
        if not pose_clf.loaded:
            print("\n[WARN] LSTM model not trained yet — action detection disabled")
            print("[WARN] To train: python utils/collect_data.py → python train.py\n")
            pose_clf = None

    print("\n[INIT] All components loaded\n")

    # ── Open camera ────────────────────────────────────────────────────────
    print("[CAMERA] Searching for camera...")
    cap = open_camera(args.source)
    if cap is None:
        print("\n[ERROR] Cannot open camera!")
        print("Fixes:")
        print("  1. Close Chrome and other apps to free RAM")
        print("  2. Check Device Manager — is webcam enabled?")
        print("  3. Try unplugging and replugging webcam")
        print("  4. Set CAMERA_SOURCE in .env to correct index (0, 1, or 2)")
        sys.exit(1)

    print("[RUNNING] Detection started.\n")
    print("  Keys: Q=Quit  R=Reset  S=Snapshot  P=Pause\n")

    # ── Runtime state ──────────────────────────────────────────────────────
    frame_count   = 0
    t_prev        = time.time()
    fps           = 0.0
    paused        = False
    paused_frame  = None
    action_result = None
    appear_result = None
    weapon_result = None
    threat = {
        "score": 0.0, "risk_level": "LOW", "alert": False,
        "color": (0, 220, 0), "weapon_detected": False,
        "action_label": "Waiting...", "appear_label": "—",
        "weapon_label": None, "action_score": 0,
        "appear_score": 0, "weapon_score": 0, "surrender_count": 0,
    }
    alert_active = False

    try:
        while True:
            if not paused:
                ret, frame = cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue

                frame_count += 1
                now    = time.time()
                fps    = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
                t_prev = now

                # ── Layer 1: Pose extraction + LSTM action ─────────────────
                keypoints, _ = extractor.extract(frame)
                if pose_clf is not None:
                    action_result = pose_clf.update(keypoints)

                # ── Layer 2: Appearance (every 10 frames for speed) ────────
                if frame_count % 10 == 0:
                    appear_result = appear_det.classify(frame)

                # ── Layer 3: Weapon (every 5 frames) ──────────────────────
                if frame_count % 5 == 0:
                    weapon_result = weapon_det.detect(frame)

                # ── Combine all 3 layers ───────────────────────────────────
                threat = engine.update(action_result, appear_result, weapon_result)

                # ── Draw skeleton with threat color ────────────────────────
                extractor.draw_skeleton(frame, color=threat["color"])

                # ── Draw weapon bounding boxes ─────────────────────────────
                if weapon_result:
                    frame = weapon_det.draw(frame, weapon_result)

                # ── Draw HUD overlay ───────────────────────────────────────
                frame = draw_hud(frame, threat, fps, frame_count)

                # ── Trigger alert if threshold crossed ─────────────────────
                if threat["alert"] and not alert_active:
                    alert_active = True
                    trigger_alert(threat, frame.copy(), SNAP_DIR)
                    print(f"[ALERT] ROBBERY DETECTED! Score={threat['score']:.0%}")
                elif not threat["alert"]:
                    alert_active = False

            # ── Display frame ──────────────────────────────────────────────
            display = paused_frame if paused else frame
            if paused and display is not None:
                cv2.putText(display, "PAUSED — Press P to resume",
                            (10, display.shape[0] // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 200, 255), 2)
            if display is not None:
                cv2.imshow(WINDOW_TITLE, display)

            # ── Key handler ────────────────────────────────────────────────
            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                print("\n[EXIT] Quit by user.")
                break

            elif key == ord("r"):
                engine.reset()
                if pose_clf:
                    pose_clf.reset()
                alert_active  = False
                action_result = None
                appear_result = None
                weapon_result = None
                print("[RESET] Threat score cleared.")

            elif key == ord("s"):
                os.makedirs(SNAP_DIR, exist_ok=True)
                ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = os.path.join(SNAP_DIR, f"manual_{ts}.jpg")
                cv2.imwrite(path, frame)
                print(f"[SNAP] Saved: {path}")

            elif key == ord("p"):
                paused = not paused
                if paused:
                    paused_frame = frame.copy()
                print("[PAUSED]" if paused else "[RESUMED]")

    except KeyboardInterrupt:
        print("\n[EXIT] Interrupted by user.")

    finally:
        cap.release()
        extractor.close()
        cv2.destroyAllWindows()
        print("[DONE] SafeStore AI stopped.")


if __name__ == "__main__":
    main()
