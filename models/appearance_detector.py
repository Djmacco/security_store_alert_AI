"""SafeStore AI — Appearance Detector (Layer 2)"""
import numpy as np, cv2, os

APPEAR_LABELS = ["face_visible_normal","face_masked","fully_concealed"]
APPEAR_RISK   = {"face_visible_normal":0.0,"face_masked":0.6,"fully_concealed":0.8}
MODEL_PATH    = os.path.join(os.path.dirname(__file__), "saved", "appearance_yolo.pt")


class AppearanceDetector:
    def __init__(self, model_path=MODEL_PATH):
        self.model=None; self.loaded=False
        self._load(model_path)

    def _load(self, path):
        if not os.path.exists(path):
            print(f"[APPEAR] No model at {path} — using fallback color detection"); return
        try:
            from ultralytics import YOLO
            self.model=YOLO(path); self.loaded=True
            print(f"[APPEAR] Model loaded")
        except Exception as e:
            print(f"[APPEAR] Load failed: {e}")

    def classify(self, frame):
        if self.loaded: return self._yolo(frame)
        return self._fallback(frame)

    def _yolo(self, frame):
        try:
            res=self.model(frame, verbose=False)
            probs=res[0].probs; idx=int(probs.top1); conf=float(probs.top1conf)
            lbl=APPEAR_LABELS[idx] if idx < len(APPEAR_LABELS) else "face_visible_normal"
            return {"label":lbl,"confidence":conf,"risk":APPEAR_RISK.get(lbl,0.0)}
        except Exception:
            return self._default()

    def _fallback(self, frame):
        hsv=cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        top=hsv[:frame.shape[0]//3,:,:]
        dark=cv2.inRange(top,np.array([0,0,0]),np.array([180,255,60]))
        ratio=np.sum(dark>0)/(dark.size+1e-6)
        lbl = "fully_concealed" if ratio>0.6 else "face_masked" if ratio>0.35 else "face_visible_normal"
        return {"label":lbl,"confidence":float(ratio),"risk":APPEAR_RISK.get(lbl,0.0),"fallback":True}

    def _default(self):
        return {"label":"face_visible_normal","confidence":1.0,"risk":0.0}
