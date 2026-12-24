"""Load face pairs from Labeled Faces in the Wild (LFW) via scikit-learn.

The first call downloads about 200 MB into data/. Each pair is two photos that
are either the same person (genuine pair) or two different people (impostor pair).
Impostor pairs are what let us measure false accepts, which the essay never tested.
"""
import numpy as np
from sklearn.datasets import fetch_lfw_pairs

from config import DATA_DIR


def _to_bgr_uint8(img: np.ndarray) -> np.ndarray:
    img = np.asarray(img, dtype=np.float32)
    if img.max() <= 1.0:          # some scikit-learn versions scale to 0-1
        img = img * 255.0
    img = np.clip(np.round(img), 0, 255).astype(np.uint8)
    return np.ascontiguousarray(img[..., ::-1])   # RGB -> BGR, which DeepFace/OpenCV expect


def load_pairs(n_pairs: int, seed: int, subset: str = "test"):
    """Return a balanced random sample of pairs as a list of dicts:
    {"pair_id", "same_person", "reference", "probe"} with BGR uint8 images.
    """
    lfw = fetch_lfw_pairs(subset=subset, color=True, resize=1.0, slice_=None,
                          data_home=str(DATA_DIR), download_if_missing=True)
    rng = np.random.default_rng(seed)
    same_idx = np.flatnonzero(lfw.target == 1)
    diff_idx = np.flatnonzero(lfw.target == 0)
    half = n_pairs // 2
    chosen = np.concatenate([rng.choice(same_idx, half, replace=False),
                             rng.choice(diff_idx, n_pairs - half, replace=False)])
    pairs = []
    for i in sorted(chosen):
        pairs.append({
            "pair_id": int(i),
            "same_person": bool(lfw.target[i] == 1),
            "reference": _to_bgr_uint8(lfw.pairs[i, 0]),   # the "enrolled" photo, never altered
            "probe": _to_bgr_uint8(lfw.pairs[i, 1]),       # the photo shown at the gate, exposure varied
        })
    return pairs
