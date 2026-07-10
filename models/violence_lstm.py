"""SafeStore AI — LSTM Model for robbery/surrender detection."""
import torch
import torch.nn as nn
import numpy as np
import os

SEQUENCE_LENGTH = 20
INPUT_SIZE      = 33 * 3   # 99
MODEL_PATH      = os.path.join(os.path.dirname(__file__), "saved", "violence_lstm.pth")

CLASSES = ["normal_activity","surrender_pose","threatening_aggressor",
           "robbery_in_progress","weapon_pointed"]
LABELS  = [c.replace("_"," ").title() for c in CLASSES]


class ViolenceLSTM(nn.Module):
    def __init__(self, input_size=INPUT_SIZE, hidden_size=256,
                 num_layers=3, num_classes=len(CLASSES), dropout=0.4):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size, hidden_size=hidden_size,
            num_layers=num_layers, batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Linear(hidden_size, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64),          nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(64, num_classes),
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.classifier(out[:, -1, :])


class PoseClassifier:
    def __init__(self, model_path=MODEL_PATH, device=None):
        self.device   = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.sequence = []
        self.loaded   = False
        self.labels   = LABELS
        self.model    = None
        self._load(model_path)

    def _load(self, path):
        if not os.path.exists(path):
            print(f"[MODEL] No weights at {path} — run train.py first.")
            return
        try:
            state = torch.load(path, map_location=self.device)
            num_classes = len(CLASSES)
            for key, val in state.items():
                if "classifier" in key and val.dim() == 2 and val.shape[1] == 64:
                    num_classes = val.shape[0]
                    break
            self.model = ViolenceLSTM(num_classes=num_classes).to(self.device)
            self.model.load_state_dict(state)
            self.model.eval()
            self.loaded = True
            print(f"[MODEL] Loaded ({num_classes} classes)")
        except Exception as e:
            print(f"[MODEL] Load error: {e}")

    def update(self, keypoints: np.ndarray):
        self.sequence.append(keypoints.flatten()[:INPUT_SIZE])
        if len(self.sequence) > SEQUENCE_LENGTH:
            self.sequence.pop(0)
        if len(self.sequence) == SEQUENCE_LENGTH:
            return self._predict()
        return None

    def _predict(self):
        if self.model is None:
            return None
        seq    = np.array(self.sequence, dtype=np.float32)
        tensor = torch.tensor(seq).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = torch.softmax(self.model(tensor), dim=1).squeeze().cpu().numpy()
        if probs.ndim == 0:
            probs = np.array([float(probs)])
        idx    = int(np.argmax(probs))
        labels = self.labels[:len(probs)]
        result = {"label": labels[idx] if idx < len(labels) else "Unknown",
                  "confidence": float(probs[idx])}
        for i, lbl in enumerate(labels):
            result[lbl.lower().replace(" ","_")] = float(probs[i])
        return result

    def reset(self):
        self.sequence.clear()
