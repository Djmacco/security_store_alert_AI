"""SafeStore AI — Weapon Detector (Layer 3)"""
import numpy as np, cv2, os

WEAPON_LABELS = ["knife","gun","machete","stick","bottle"]
WEAPON_RISK   = {"knife":0.8,"gun":1.0,"machete":0.9,"stick":0.5,"bottle":0.3}
MODEL_PATH    = os.path.join(os.path.dirname(__file__), "saved", "weapon_yolo.pt")


class WeaponDetector:
    def __init__(self, model_path=MODEL_PATH, confidence=0.5):
        self.model=None; self.loaded=False; self.confidence=confidence
        self._load(model_path)

    def _load(self, path):
        if not os.path.exists(path):
            print(f"[WEAPON] No model at {path} — run train_weapons.py"); return
        try:
            from ultralytics import YOLO
            self.model=YOLO(path); self.loaded=True
            print(f"[WEAPON] Model loaded")
        except Exception as e:
            print(f"[WEAPON] Load failed: {e}")

    def detect(self, frame):
        if not self.loaded: return self._none()
        try:
            res=self.model(frame, conf=self.confidence, verbose=False)
            detected=[]
            for box in res[0].boxes:
                cls=int(box.cls[0]); conf=float(box.conf[0])
                if cls < len(WEAPON_LABELS):
                    lbl=WEAPON_LABELS[cls]
                    x1,y1,x2,y2=map(int,box.xyxy[0])
                    detected.append({"weapon":lbl,"confidence":conf,
                                     "risk":WEAPON_RISK.get(lbl,0.5),"box":(x1,y1,x2,y2)})
            if not detected: return self._none()
            top=max(detected, key=lambda x:x["risk"])
            return {"detected":True,"weapon":top["weapon"],"confidence":top["confidence"],
                    "risk":top["risk"],"all":detected,"box":top["box"]}
        except Exception as e:
            return self._none()

    def draw(self, frame, result):
        if not result.get("detected"): return frame
        for item in result.get("all",[]):
            x1,y1,x2,y2=item.get("box",(0,0,0,0))
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),3)
            cv2.putText(frame,f"WEAPON:{item['weapon']} {item['confidence']:.0%}",
                        (x1,y1-8),cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,0,255),2)
        return frame

    def _none(self):
        return {"detected":False,"weapon":None,"confidence":0.0,"risk":0.0,"all":[]}
