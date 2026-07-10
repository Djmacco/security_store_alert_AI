"""Test 2: Pose skeleton detection. Run: python tests/test_pose.py"""
import cv2, numpy as np, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ai_engine.pose_extractor import PoseExtractor

print("Loading pose extractor...")
extractor = PoseExtractor()
cap       = cv2.VideoCapture(0, cv2.CAP_DSHOW)
if not cap.isOpened():
    cap = cv2.VideoCapture(0)

detected = 0
print("✅ Ready. Stand in front of camera. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    keypoints, _ = extractor.extract(frame)
    non_zero     = np.count_nonzero(keypoints)
    if non_zero > 10:
        detected += 1
        extractor.draw_skeleton(frame, color=(0,255,100))
        cv2.putText(frame, f"✅ Person detected! Keypoints:{len(keypoints)}",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
    else:
        cv2.putText(frame, "❌ No person — move closer or improve lighting",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0,0,255), 2)
    cv2.imshow("Pose Test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break

cap.release(); extractor.close(); cv2.destroyAllWindows()
print(f"✅ Pose test done. Frames with person: {detected}")
