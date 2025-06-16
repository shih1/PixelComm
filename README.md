# Conv-TasNet Voice Separation Pipeline

This repo is a minimal CLI wrapper around a pretrained [Conv-TasNet](https://arxiv.org/abs/1809.07454) model using the [Asteroid](https://github.com/asteroid-team/asteroid) framework, for speaker separation of mono audio mixtures.

## ✅ What It Does

Given a mono `.wav` file containing overlapping speech (e.g. multiple people talking at once), this script separates it into individual speaker tracks using a 2-speaker Conv-TasNet model trained on Libri2Mix.

- Input: `test_audio_zero.wav` — a mix of **three people** saying "zero".
- Output: Two separated `.wav` files, located in the `separated` folder.
- Also included: `separatedSum.wav`, which is the sum of the separated tracks with **left and right channels phase-inverted**.

---

## 📁 Files

| File                  | Description                                                          |
| --------------------- | -------------------------------------------------------------------- |
| `test_audio_zero.wav` | Original test input, 3 voices saying “zero”.                         |
| `separated/`          | Folder with two separated `.wav` files.                              |
| `separatedSum.wav`    | L+R sum of separated files, phase-inverted. Useful for null testing. |

---

## 🔍 Null Test Behavior

To verify the quality of separation, a **null test** has been precomputed:

- `separatedSum.wav` is the **sum of the separated stems** (from the `separated/` folder), phase-aligned to cancel against the original.
- When you play `test_audio_zero.wav` and the separated stems **together**, you hear **almost nothing**, only the phase diff case by the separation
- This means the separated stems, when summed, reconstruct the original input nearly perfectly — minus subtle phase/spectral artifacts.
- Any audible residue indicates minor imperfections introduced by the separation algorithm.
