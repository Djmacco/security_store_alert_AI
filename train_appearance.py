"""
SafeStore AI — Appearance Classifier Training (Layer 2)

PLACE YOUR BALACLAVA/MASKED FACE DATASET HERE:
  data/yolo_appearance/train/images/  ← training images
  data/yolo_appearance/train/labels/  ← YOLO .txt label files
  data/yolo_appearance/valid/images/
  data/yolo_appearance/valid/labels/
  data/yolo_appearance/test/images/
  data/yolo_appearance/test/labels/

Classes:
  0: face_visible_normal  ← normal customer face visible
  1: face_masked          ← balaclava, scarf over face, mask
  2: fully_concealed      ← completely covered (balaclava + hood + glasses)

Download: universe.roboflow.com → search "balaclava detection"

Usage: python train_appearance.py
"""
import os, shutil

BASE_DIR  = os.path.dirname(__file__)
YAML_PATH = os.path.join(BASE_DIR, "data", "yolo_appearance", "appearance.yaml")
OUT_PATH  = os.path.join(BASE_DIR, "models", "saved", "appearance_yolo.pt")
EPOCHS    = 50
IMG_SIZE  = 640


def check_data():
    train_img = os.path.join(BASE_DIR, "data", "yolo_appearance", "train", "images")
    valid_img = os.path.join(BASE_DIR, "data", "yolo_appearance", "valid", "images")
    if not os.path.exists(train_img):
        return 0, 0
    ti = len([f for f in os.listdir(train_img)
              if f.lower().endswith((".jpg", ".jpeg", ".png"))])
    vi = len([f for f in os.listdir(valid_img)
              if f.lower().endswith((".jpg", ".jpeg", ".png"))]) \
         if os.path.exists(valid_img) else 0
    return ti, vi


def main():
    print("\n" + "="*60)
    print("  SafeStore AI — Appearance Classifier Training (Layer 2)")
    print("="*60)
    print("\n  Appearance classes:")
    print("    0: face_visible_normal  ← safe, regular customer")
    print("    1: face_masked          ← balaclava or scarf over face")
    print("    2: fully_concealed      ← completely covered")
    print("\n  Dataset location:")
    print("    data/yolo_appearance/train/images/ ← your balaclava images")
    print("    data/yolo_appearance/train/labels/ ← YOLO .txt labels")
    print("    data/yolo_appearance/valid/images/")
    print("    data/yolo_appearance/valid/labels/")
    print("    data/yolo_appearance/test/images/")
    print("    data/yolo_appearance/test/labels/\n")

    ti, vi = check_data()

    if ti == 0:
        print("[ERROR] No appearance images found!")
        print("Steps to get appearance dataset:")
        print("  1. Go to universe.roboflow.com")
        print("  2. Search: 'balaclava detection' or 'face mask detection'")
        print("  3. Download in YOLOv8 format")
        print("  4. Copy to data/yolo_appearance/")
        print("  5. Run this script again")
        print("\nOR take photos yourself:")
        print("  face_visible_normal/ ← photo of friend with face visible")
        print("  face_masked/         ← photo with scarf/mask over face")
        print("  fully_concealed/     ← balaclava + hood + dark glasses")
        print("  Then label using: pip install labelImg → labelImg")
        return

    print(f"[DATA] Train: {ti} images  |  Valid: {vi} images")

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] Run: python -m pip install ultralytics")
        return

    yaml_content = f"""path: {os.path.join(BASE_DIR, 'data', 'yolo_appearance').replace(chr(92), '/')}
train: train/images
val:   valid/images
test:  test/images

nc: 3
names:
  0: face_visible_normal
  1: face_masked
  2: fully_concealed
"""
    with open(YAML_PATH, "w") as f:
        f.write(yaml_content)
    print(f"[YAML] Updated: {YAML_PATH}")

    print(f"\n[TRAIN] Starting appearance classifier training...")
    print(f"  Epochs  : {EPOCHS}")
    print(f"  ImgSize : {IMG_SIZE}\n")

    model = YOLO("yolov8n.pt")
    model.train(
        data     = YAML_PATH,
        epochs   = EPOCHS,
        imgsz    = IMG_SIZE,
        batch    = 8,
        name     = "appearance_classifier",
        project  = os.path.join(BASE_DIR, "logs"),
        patience = 15,
        augment  = True,
    )

    best = os.path.join(BASE_DIR, "logs", "appearance_classifier", "weights", "best.pt")
    if os.path.exists(best):
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        shutil.copy(best, OUT_PATH)
        print(f"\n[DONE] ✅ Appearance model saved: {OUT_PATH}")
    else:
        print(f"\n[WARN] Check: logs/appearance_classifier/weights/")


if __name__ == "__main__":
    main()
