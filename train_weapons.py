"""
SafeStore AI — Weapon Detector Training

PLACE YOUR WEAPON DATASET HERE:
  data/yolo_weapons/train/images/  ← training images
  data/yolo_weapons/train/labels/  ← YOLO .txt label files
  data/yolo_weapons/valid/images/  ← validation images
  data/yolo_weapons/valid/labels/
  data/yolo_weapons/test/images/   ← test images
  data/yolo_weapons/test/labels/

Update data/yolo_weapons/weapons.yaml if your class names differ.
Download datasets from: universe.roboflow.com
Search: "knife detection" or "weapon detection" → format: YOLOv8

Usage: python train_weapons.py
"""
import os, shutil

BASE_DIR  = os.path.dirname(__file__)
YAML_PATH = os.path.join(BASE_DIR, "data", "yolo_weapons", "weapons.yaml")
OUT_PATH  = os.path.join(BASE_DIR, "models", "saved", "weapon_yolo.pt")
EPOCHS    = 60
IMG_SIZE  = 640


def check_data():
    train_img = os.path.join(BASE_DIR, "data", "yolo_weapons", "train", "images")
    valid_img = os.path.join(BASE_DIR, "data", "yolo_weapons", "valid", "images")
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
    print("  SafeStore AI — Weapon Detector Training (Layer 3)")
    print("="*60)
    print("\n  Weapon classes: knife | gun | machete | stick | bottle")
    print("\n  Dataset location:")
    print("    data/yolo_weapons/train/images/ ← put images here")
    print("    data/yolo_weapons/train/labels/ ← put .txt labels here")
    print("    data/yolo_weapons/valid/images/")
    print("    data/yolo_weapons/valid/labels/")
    print("    data/yolo_weapons/test/images/")
    print("    data/yolo_weapons/test/labels/\n")

    ti, vi = check_data()

    if ti == 0:
        print("[ERROR] No weapon images found!")
        print("Steps to get weapon dataset:")
        print("  1. Go to universe.roboflow.com")
        print("  2. Search: 'knife detection' or 'weapon detection'")
        print("  3. Click Download → choose format: YOLOv8")
        print("  4. Copy images to data/yolo_weapons/train/images/")
        print("  5. Copy labels to data/yolo_weapons/train/labels/")
        print("  6. Same for valid/ and test/")
        print("  7. Run this script again")
        return

    print(f"[DATA] Train: {ti} images  |  Valid: {vi} images")

    try:
        from ultralytics import YOLO
    except ImportError:
        print("[ERROR] Run: python -m pip install ultralytics")
        return

    # Write absolute path into yaml
    yaml_content = f"""path: {os.path.join(BASE_DIR, 'data', 'yolo_weapons').replace(chr(92), '/')}
train: train/images
val:   valid/images
test:  test/images

nc: 5
names:
  0: knife
  1: gun
  2: machete
  3: stick
  4: bottle
"""
    with open(YAML_PATH, "w") as f:
        f.write(yaml_content)
    print(f"[YAML] Updated: {YAML_PATH}")

    print(f"\n[TRAIN] Starting weapon detection training...")
    print(f"  Epochs  : {EPOCHS}")
    print(f"  ImgSize : {IMG_SIZE}")
    print(f"  Starting from COCO pretrained weights (already knows some weapons)\n")

    model   = YOLO("yolov8n.pt")
    model.train(
        data     = YAML_PATH,
        epochs   = EPOCHS,
        imgsz    = IMG_SIZE,
        batch    = 8,
        name     = "weapon_detector",
        project  = os.path.join(BASE_DIR, "logs"),
        patience = 20,
        augment  = True,
        hsv_v    = 0.4,
        fliplr   = 0.5,
    )

    best = os.path.join(BASE_DIR, "logs", "weapon_detector", "weights", "best.pt")
    if os.path.exists(best):
        os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
        shutil.copy(best, OUT_PATH)
        print(f"\n[DONE] ✅ Weapon model saved: {OUT_PATH}")
        print("Now run: python main.py")
    else:
        print(f"\n[WARN] Could not find best.pt")
        print(f"Check: logs/weapon_detector/weights/")


if __name__ == "__main__":
    main()
