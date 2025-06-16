# Conv-TasNet Voice Separation Pipeline

This repo is a minimal CLI wrapper around a pretrained [Conv-TasNet](https://arxiv.org/abs/1809.07454) model using the [Asteroid](https://github.com/asteroid-team/asteroid) framework, for speaker separation of mono audio mixtures.

## ✅ What It Does

Given a mono `.wav` file containing overlapping speech (e.g. multiple people talking at once), this script separates it into individual speaker tracks using a 2-speaker Conv-TasNet model trained on Libri2Mix.

- Input: `test_audio_zero.wav` — a mix of **three people** saying "zero".
- Output: Two separated `.wav` files, located in the `separated` folder.
- Also included: `separatedSum.wav`, which is the sum of the separated tracks with **left and right channels phase-inverted**.

---

## 📁 Files

| File                  | Description                                                        |
| --------------------- | ------------------------------------------------------------------ |
| `test_audio_zero.wav` | Original test input — 3 voices saying “zero”.                      |
| `separated/`          | Folder containing two separated `.wav` files (individual sources). |
| `separatedSum.wav`    | Sum of the separated files. Used for manual null testing.          |

---

## 🔍 Null Test Behavior

To evaluate the quality of source separation, a **null test** can be performed manually:

1. Load both `test_audio_zero.wav` and `separatedSum.wav` into a DAW or audio editor.
2. **Invert the phase** of either file.
3. Play both files **simultaneously**.

If the separation is accurate:

- The two signals will nearly cancel out.
- ✅ You should hear **almost nothing**, aside from small phase or spectral artifacts.

Any audible residue indicates minor imperfections introduced by the separation model.

> This null test provides a simple way to verify that the separated stems reconstruct the original mix with high fidelity.
