# SafeStore AI 🔒
**Real-Time Robbery & Forced Surrender Detection System**

Detects criminals forcing store owners to surrender money using 3-layer AI detection.
Sends instant SMS alert to owner and police when robbery is detected.

---

## The Goal
Detect this specific scenario:
```
Criminal enters store → Points weapon → Forces owner to raise hands
       ↓
AI detects surrender pose + weapon + masked face
       ↓
INSTANT SMS to owner + police while robbery is happening
```

---

## Project Structure
```
SafeStoreAI/
│
├── main.py                    ← RUN THIS to start detection
├── train.py                   ← Train LSTM action model
├── train_weapons.py           ← Train weapon detector
├── train_appearance.py        ← Train appearance classifier
├── requirements.txt
├── .env.example               ← Copy to .env, add your details
│
├── ai_engine/
│   ├── pose_extractor.py      ← MediaPipe body keypoints
│   ├── threat_engine.py       ← Combines 3 layers into threat score
│   └── hud.py                 ← Live display overlay
│
├── models/
│   ├── violence_lstm.py       ← LSTM neural network
│   ├── weapon_detector.py     ← YOLOv8 weapon detection
│   ├── appearance_detector.py ← YOLOv8 appearance classification
│   └── saved/                 ← Trained model weights go here
│
├── alerts/
│   └── alert_system.py        ← SMS via Africa's Talking
│
├── database/
│   └── models.py              ← Alert history database
│
├── utils/
│   ├── collect_data.py        ← Record training data from webcam
│   └── process_videos.py      ← Convert videos to .npy sequences
│
├── tests/
│   ├── test_webcam.py         ← Test 1: camera works
│   ├── test_pose.py           ← Test 2: skeleton detection
│   ├── test_pipeline.py       ← Test 3: full system simulation
│   └── test_model.py          ← Test 4: trained model accuracy
│
└── data/
    │
    ├── sequences/             ← AUTO-GENERATED .npy training files
    │   ├── normal_activity/
    │   ├── surrender_pose/
    │   ├── threatening_aggressor/
    │   ├── robbery_in_progress/
    │   └── weapon_pointed/
    │
    ├── videos/                ← DROP YOUR TRAINING VIDEOS HERE
    │   ├── normal_activity/   ← peaceful store activity (.avi .mp4 .mpg)
    │   ├── surrender_pose/    ← hands up videos
    │   ├── threatening_aggressor/ ← criminal forcing someone
    │   ├── robbery_in_progress/   ← full robbery scene
    │   └── weapon_pointed/    ← weapon aimed at person
    │
    ├── yolo_weapons/          ← DROP WEAPON DATASET HERE (YOLO format)
    │   ├── train/
    │   │   ├── images/        ← weapon training images
    │   │   └── labels/        ← YOLO .txt annotation files
    │   ├── valid/
    │   │   ├── images/
    │   │   └── labels/
    │   ├── test/
    │   │   ├── images/
    │   │   └── labels/
    │   └── weapons.yaml
    │
    └── yolo_appearance/       ← DROP BALACLAVA DATASET HERE (YOLO format)
        ├── train/
        │   ├── images/        ← balaclava/masked face images
        │   └── labels/
        ├── valid/
        │   ├── images/
        │   └── labels/
        ├── test/
        │   ├── images/
        │   └── labels/
        └── appearance.yaml
```

---

## Setup

### 1. Install dependencies
```powershell
python -m pip install -r requirements.txt
```

### 2. Configure .env
```powershell
Copy-Item .env.example .env
# Edit .env with your store name, location, phone number
```

### 3. Test webcam
```powershell
python tests/test_webcam.py
```

### 4. Test pose detection
```powershell
python tests/test_pose.py
```

### 5. Test full pipeline (no model needed)
```powershell
python tests/test_pipeline.py
```

---

## Training

### Step 1 — Collect action data (webcam)
```powershell
python utils/collect_data.py
```
| Key | Action | What to do |
|-----|--------|-----------|
| N | Normal Activity | Walk around, serve customer normally |
| S | Surrender Pose | Raise BOTH hands HIGH above head |
| T | Threatening Aggressor | Point forcefully, walk aggressively |
| R | Robbery In Progress | With friend — one threatens, one surrenders |
| W | Weapon Pointed | Point object (phone/bottle) aggressively |

Collect **40 sequences per class**.

### Step 2 — OR process your video files
```powershell
# Drop videos into data/videos/<class>/ then run:
python utils/process_videos.py
```

### Step 3 — Train LSTM model
```powershell
python train.py
```
Good results: Val accuracy > 80%

### Step 4 — Train weapon detector
```powershell
# First place weapon dataset in data/yolo_weapons/
python train_weapons.py
```

### Step 5 — Train appearance classifier
```powershell
# First place balaclava dataset in data/yolo_appearance/
python train_appearance.py
```

---

## Run Live Detection
```powershell
# Webcam
python main.py

# IP Camera
python main.py --source rtsp://admin:password@192.168.1.64:554/stream

# Test without trained model
python main.py --no-model
```

---

## Detection Classes

### LSTM Actions (Layer 1)
| Class | Risk | Meaning |
|-------|------|---------|
| normal_activity | 0.0 | Safe — regular store behavior |
| surrender_pose | 0.90 | ROBBERY — owner has hands raised |
| threatening_aggressor | 0.75 | Criminal forcing someone |
| robbery_in_progress | 0.95 | Full robbery scenario |
| weapon_pointed | 0.85 | Weapon aimed at person |

### Appearance (Layer 2)
| Class | Risk | Meaning |
|-------|------|---------|
| face_visible_normal | 0.0 | Regular customer |
| face_masked | 0.6 | Balaclava or face covering |
| fully_concealed | 0.8 | Completely covered |

### Weapons (Layer 3)
| Class | Risk |
|-------|------|
| bottle | 0.3 |
| stick | 0.4 |
| knife | 0.8 |
| machete | 0.9 |
| gun | 1.0 |

---

## Alert System (Africa's Talking)
Configure in .env:
```
AFRICAS_TALKING_API_KEY=your_key
AFRICAS_TALKING_USERNAME=sandbox
ALERT_PHONE_NUMBER=+237600000000
```
SMS is sent to your phone the moment robbery is detected.

---

## All Commands
```powershell
# Setup
python -m pip install -r requirements.txt

# Testing (run in order)
python tests/test_webcam.py
python tests/test_pose.py
python tests/test_pipeline.py
python tests/test_model.py

# Data collection
python utils/collect_data.py
python utils/process_videos.py

# Training
python train.py
python train_weapons.py
python train_appearance.py

# Run system
python main.py
```
