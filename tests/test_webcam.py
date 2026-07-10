"""Test 1: Webcam only. Run: python tests/test_webcam.py"""
import cv2, time

print("Testing webcam...")
backends = [(cv2.CAP_DSHOW,"DirectShow"),(cv2.CAP_MSMF,"MSMF"),(cv2.CAP_ANY,"Auto")]
cap = None
for idx in [0, 1, 2]:
    for backend, name in backends:
        c = cv2.VideoCapture(idx, backend)
        if c.isOpened():
            ret, f = c.read()
            if ret and f is not None:
                print(f"✅ Camera {idx} works via {name}!")
                cap = c; break
            c.release()
    if cap: break

if cap is None:
    print("❌ No camera found — close other apps and retry")
    exit(1)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
t0 = time.time(); frames = 0
print("Camera open. Press Q to quit.")

while True:
    ret, frame = cap.read()
    if not ret: break
    frames += 1
    fps = frames / max(time.time()-t0, 1e-6)
    cv2.putText(frame, f"WEBCAM OK  FPS:{fps:.1f}  Press Q to quit",
                (10,35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,0), 2)
    cv2.imshow("Webcam Test", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"): break

cap.release(); cv2.destroyAllWindows()
print(f"✅ Webcam test passed! Avg FPS: {frames/max(time.time()-t0,1):.1f}")
