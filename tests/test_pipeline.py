"""
Test 3: Full pipeline with simulated outputs (no trained model needed).
Run: python tests/test_pipeline.py

Keys:
  N = Normal Activity      S = Surrender Pose (hands up)
  T = Threatening Aggressor R = Robbery In Progress
  W = Weapon+Masked         Q = Quit  R_key = Reset
"""
import cv2, numpy as np, sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ai_engine.pose_extractor import PoseExtractor
from ai_engine.threat_engine  import SmartThreatEngine
from ai_engine.hud            import draw_hud

SIMS = {
    ord("n"): {
        "action":  {"label":"Normal Activity",       "confidence":0.95},
        "appear":  {"label":"face_visible_normal",   "risk":0.0},
        "weapon":  {"detected":False,"weapon":None,  "risk":0.0},
    },
    ord("s"): {
        "action":  {"label":"Surrender Pose",        "confidence":0.92},
        "appear":  {"label":"face_visible_normal",   "risk":0.0},
        "weapon":  {"detected":False,"weapon":None,  "risk":0.0},
    },
    ord("t"): {
        "action":  {"label":"Threatening Aggressor", "confidence":0.88},
        "appear":  {"label":"face_masked",           "risk":0.6},
        "weapon":  {"detected":False,"weapon":None,  "risk":0.0},
    },
    ord("r"): {
        "action":  {"label":"Robbery In Progress",   "confidence":0.95},
        "appear":  {"label":"fully_concealed",       "risk":0.8},
        "weapon":  {"detected":False,"weapon":None,  "risk":0.0},
    },
    ord("w"): {
        "action":  {"label":"Weapon Pointed",        "confidence":0.91},
        "appear":  {"label":"face_masked",           "risk":0.6},
        "weapon":  {"detected":True,"weapon":"knife","risk":0.8,
                    "all":[{"weapon":"knife","confidence":0.88,
                            "risk":0.8,"box":(100,100,220,320)}]},
    },
}

def main():
    extractor = PoseExtractor()
    engine    = SmartThreatEngine(window=10, alert_threshold=0.75)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap = cv2.VideoCapture(0)

    current = SIMS[ord("n")]
    t_prev  = time.time()
    frames  = 0
    alerts  = []

    print("\n" + "="*55)
    print("  SafeStore AI — Full Pipeline Test")
    print("="*55)
    print("  N=Normal    S=Surrender   T=Threatening")
    print("  R=Robbery   W=Weapon+Mask  Q=Quit  SPACE=Reset")
    print("="*55 + "\n")

    while True:
        ret, frame = cap.read()
        if not ret: break

        frames += 1
        now    = time.time()
        fps    = 1.0 / max(now - t_prev, 1e-6)
        t_prev = now

        # Extract pose
        keypoints, _ = extractor.extract(frame)

        # Update threat engine with simulated values
        threat = engine.update(
            current["action"],
            current["appear"],
            current["weapon"],
        )

        # Draw skeleton + weapon box + HUD
        extractor.draw_skeleton(frame, color=threat["color"])

        if current["weapon"].get("detected"):
            for item in current["weapon"].get("all", []):
                x1,y1,x2,y2 = item["box"]
                cv2.rectangle(frame,(x1,y1),(x2,y2),(0,0,255),2)
                cv2.putText(frame,"KNIFE",(x1,y1-8),
                            cv2.FONT_HERSHEY_SIMPLEX,0.6,(0,0,255),2)

        frame = draw_hud(frame, threat, fps, frames)

        # Key legend bottom left
        h, w = frame.shape[:2]
        legend = ["N=Normal","S=Surrender","T=Threat","R=Robbery","W=Weapon","SPACE=Reset","Q=Quit"]
        for i, k in enumerate(legend):
            cv2.putText(frame, k, (10, h-20-i*18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (160,160,160), 1)

        if threat["alert"]:
            ts = time.strftime("%H:%M:%S")
            alerts.append(ts)
            print(f"🚨 ALERT [{ts}] Score={threat['score']:.2f} Level={threat['risk_level']}")

        cv2.imshow("SafeStore AI — Pipeline Test", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"): break
        elif key == ord(" "):
            engine.reset()
            current = SIMS[ord("n")]
            print("[RESET]")
        elif key in SIMS:
            current = SIMS[key]
            print(f"[SIM] {current['action']['label']}")

    cap.release(); extractor.close(); cv2.destroyAllWindows()
    print(f"\n✅ Test complete | Frames:{frames} | Alerts:{len(alerts)}")

if __name__ == "__main__":
    main()
