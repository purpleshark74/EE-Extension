"""Step 1: check the whole pipeline works end to end on a small sample.

For each LFW pair, the reference photo is enrolled at normal exposure, then the
probe photo is shown at every exposure level in config.EV_LEVELS. Every attempt
is logged to results/sanity_check.csv, so no results are filled in by hand.

Run:  python sanity_check.py
"""
import time

import cv2
import numpy as np
import pandas as pd

import config
from src.embed import cosine_distance, get_embedding
from src.exposure import apply_exposure, fraction_clipped
from src.lfw import load_pairs


def save_examples(pair, out_dir):
    """Save one probe photo at every exposure level, for the write-up's figures."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for ev in config.EV_LEVELS:
        img = apply_exposure(pair["probe"], ev)
        cv2.imwrite(str(out_dir / f"pair{pair['pair_id']}_ev{ev:+d}.jpg"), img)


def main():
    config.RESULTS_DIR.mkdir(exist_ok=True)
    print(f"Loading {config.SANITY_PAIRS} LFW pairs (first run downloads the dataset)...")
    pairs = load_pairs(config.SANITY_PAIRS, config.RANDOM_SEED)
    save_examples(pairs[0], config.RESULTS_DIR / "examples")

    rows = []
    for model in config.MODELS:
        start = time.time()
        print(f"\nModel: {model}  (first use downloads its weights)")
        for n, pair in enumerate(pairs, 1):
            ref_emb, _ = get_embedding(pair["reference"], model, config.DETECTOR)
            for ev in config.EV_LEVELS:
                probe_img = apply_exposure(pair["probe"], ev)
                probe_emb, conf = get_embedding(probe_img, model, config.DETECTOR)
                both_found = ref_emb is not None and probe_emb is not None
                rows.append({
                    "model": model,
                    "detector": config.DETECTOR,
                    "pair_id": pair["pair_id"],
                    "same_person": pair["same_person"],
                    "ev": ev,
                    "reference_detected": ref_emb is not None,
                    "probe_detected": probe_emb is not None,
                    "face_confidence": conf,
                    "clipped_fraction": round(fraction_clipped(probe_img), 4),
                    "distance": cosine_distance(ref_emb, probe_emb) if both_found else np.nan,
                })
            print(f"  pair {n}/{len(pairs)}", end="\r")
        print(f"  done in {time.time() - start:.0f}s        ")

    df = pd.DataFrame(rows)
    out = config.RESULTS_DIR / "sanity_check.csv"
    df.to_csv(out, index=False)
    print(f"\nSaved {len(df)} rows to {out}")

    # Quick look: does the gap between genuine and impostor distances shrink at the extremes?
    # If it does, the model can no longer tell people apart, whatever threshold you pick.
    valid = df[df["reference_detected"]]
    dist = valid.pivot_table(index=["model", "ev"], columns="same_person",
                             values="distance", aggfunc="mean")
    summary = pd.DataFrame({
        "detection_rate": valid.groupby(["model", "ev"])["probe_detected"].mean(),
        "genuine_dist": dist.get(True),
        "impostor_dist": dist.get(False),
    })
    summary["gap"] = summary["impostor_dist"] - summary["genuine_dist"]
    summary = summary.round(3)
    pd.set_option("display.width", 120)
    print("\n", summary.to_string())


if __name__ == "__main__":
    main()
