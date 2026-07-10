"""Test 4: Trained LSTM model. Run AFTER train.py. python tests/test_model.py"""
import numpy as np, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from models.violence_lstm import PoseClassifier, LABELS, SEQUENCE_LENGTH

print("\n" + "="*50 + "\n  SafeStore AI — Model Test\n" + "="*50)
clf = PoseClassifier()
if not clf.loaded:
    print("❌ No trained model — run: python train.py first"); exit(1)
print("✅ Model loaded!\n")

tests = [
    ("Random input (30 frames)",  [np.random.rand(99).astype(np.float32) for _ in range(SEQUENCE_LENGTH)]),
    ("Zero input (still body)",   [np.zeros(99)                           for _ in range(SEQUENCE_LENGTH)]),
    ("Hands raised (surrender)",  [np.random.rand(99).astype(np.float32)*0.8+0.1 for _ in range(SEQUENCE_LENGTH)]),
]
for name, frames in tests:
    clf.reset(); result=None
    for kp in frames: result = clf.update(kp)
    print(f"── {name} ──")
    if result:
        print(f"  Label      : {result['label']}")
        print(f"  Confidence : {result['confidence']:.2%}")
    print()

print("="*50)
print("✅ Model tests complete. Run: python main.py")
