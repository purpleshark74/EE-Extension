# Lighting Robustness of Face Recognition Systems

Follow-up to my IB Extended Essay (2023). The essay tested one face recognition
pipeline on 2 people with editor-adjusted exposure. This project asks:

> How do real and simulated lighting changes affect the false accept and false
> reject rates of modern face recognition models?

## What changed from the essay

| Essay (2023) | This project |
|---|---|
| 2 people, 42 test images | Hundreds of LFW pairs, then 38 people under 64 real lighting conditions (Extended Yale B) |
| Exposure from a photo editor slider (-100 to +100) | Exposure in photographic stops, simulated in linear light with sensor clipping |
| One model (dlib, via face_recognition) | ArcFace, FaceNet512 and VGG-Face via DeepFace |
| Yes/no results typed into a table by hand | Every attempt logged automatically with its raw distance |
| Only checked whether the right person was recognised | Also tests impostors: does bad lighting make false accepts more likely? |
| Detection and recognition failures mixed together | Logged separately |

## Setup (Windows)

Run these in PowerShell, from the project folder:

```powershell
py -3.12 -m venv .venv            # 3.11 or 3.12; TensorFlow may lag behind the newest Python
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

- **No `py` command, or no Python 3.12?** With Miniconda or Anaconda, open the Anaconda
  Prompt and use this in place of the first two lines:
  `conda create -n face-lighting python=3.12`, then `conda activate face-lighting`.
- **"Running scripts is disabled on this system"?** Run
  `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again.
  This only affects the current PowerShell window.
- **GPU:** TensorFlow 2.11 and later runs on the CPU only on native Windows.
  Using an NVIDIA GPU needs WSL2. The sanity check is small enough for a CPU.

## Step 1: sanity check

```powershell
python sanity_check.py
```

On the first run this downloads LFW (about 200 MB) and each model's weights,
so it takes a while. It then:

- enrols 20 reference photos at normal exposure,
- shows each matching probe photo at every exposure level from -5 to +5 stops,
- writes every attempt to `results/sanity_check.csv`,
- saves one probe photo at each exposure level to `results/examples/`,
- prints a summary per model and exposure level.

**What to look for:** at 0 EV, `genuine_dist` should be clearly lower than
`impostor_dist` (a positive `gap`). If the gap shrinks towards zero at the
extremes, the model can no longer tell people apart, whatever threshold is chosen.

## Project layout

```
config.py          all experiment settings
sanity_check.py    step 1
src/exposure.py    exposure simulation
src/lfw.py         loads LFW face pairs
src/embed.py       face detection, embeddings and distances
```

## Datasets

- **LFW:** Huang et al., *Labeled Faces in the Wild*, 2007. Downloaded through scikit-learn.
- **Extended Yale B** (step 2): Georghiades, Belhumeur and Kriegman, *From Few to Many*, PAMI 2001;
  Lee, Ho and Kriegman, PAMI 2005. Research use only. Images are not redistributed in this repo.
