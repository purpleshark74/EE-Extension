"""Experiment settings. Change things here, not inside the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"          # scikit-learn caches LFW here (not committed to git)
RESULTS_DIR = ROOT / "results"    # CSVs and example images go here

# Exposure shifts in photographic stops (EV).
# -1 = half the light reaching the camera, +1 = double, 0 = original photo.
# This replaces the editor's "-100 to +100" slider from the essay, which had no physical meaning.
EV_LEVELS = [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]

# Recognition models to compare (all run through DeepFace).
# "Dlib" is the model your essay used via face_recognition, but it needs the dlib
# package, which is slow to install on a Mac. Add it later if you want a direct baseline.
MODELS = ["ArcFace", "Facenet512", "VGG-Face"]

# Face detector. "opencv" is a Haar Cascade, the detector your essay described.
# Later, compare it with "retinaface" or "mtcnn" to see whether detection or
# recognition is what breaks first under bad lighting.
DETECTOR = "opencv"

# Sanity check size: number of LFW pairs (half same-person, half different-person).
SANITY_PAIRS = 20
RANDOM_SEED = 42
