#!/usr/bin/env python
"""
conv_tasnet_pipeline.py – CLI wrapper around Hugging Face + Asteroid Conv‑TasNet (2-speaker, 8 kHz).

Dependencies
------------
    pip install asteroid huggingface_hub torch torchaudio soundfile numpy

Usage
-----
    python conv_tasnet_pipeline.py --input my_call.wav --output stems --device cpu
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from typing import List

import numpy as np
import soundfile as sf
import torch
import torchaudio
from asteroid.models import ConvTasNet

PRETRAINED_MODEL = "mpariente/ConvTasNet_WHAM_sepclean"  # 8kHz, 2-speaker separation

class AudioSeparationPipeline:
    SAMPLE_RATE = 8000

    def __init__(self, model_id: str = PRETRAINED_MODEL, device: str = "auto") -> None:
        self.device = self._select_device(device)
        print(f"Loading pretrained Conv‑TasNet from '{model_id}' …")
        self.model = ConvTasNet.from_pretrained(model_id).to(self.device).eval()

        # Probe to detect number of speakers
        with torch.no_grad():
            dummy_input = torch.randn(1, 1, self.SAMPLE_RATE).to(self.device)
            dummy_output = self.model(dummy_input)
            self.num_speakers = dummy_output.shape[1]

    def _select_device(self, device: str) -> torch.device:
        if device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(device)

    def _load_and_resample(self, path: str) -> torch.Tensor:
        wav, sr = torchaudio.load(path)
        if wav.shape[0] > 1:
            wav = wav.mean(dim=0, keepdim=True)
        if sr != self.SAMPLE_RATE:
            wav = torchaudio.functional.resample(wav, sr, self.SAMPLE_RATE)
        wav = wav / wav.abs().max()
        return wav.to(self.device)

    @torch.no_grad()
    def separate(self, in_path: str, out_dir: str = "separated") -> List[str]:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        mixture = self._load_and_resample(in_path).unsqueeze(0)

        print(f"Separating '{in_path}' …")
        t0 = time.time()
        est_sources = self.model.separate(mixture)
        elapsed = time.time() - t0
        duration = mixture.shape[-1] / self.SAMPLE_RATE
        print(f"Done in {elapsed:.2f}s | RTF: {duration / elapsed:.2f}×")

        stems = []
        base = Path(in_path).stem
        for i in range(self.num_speakers):
            out_path = os.path.join(out_dir, f"{base}_speaker_{i + 1}.wav")
            audio_np = est_sources[0, i].cpu().numpy()
            sf.write(out_path, audio_np, self.SAMPLE_RATE, subtype="PCM_16")
            stems.append(out_path)
            print(f"→ {out_path}")
        return stems

def main() -> None:
    ap = argparse.ArgumentParser(description="Separate speech with pretrained Conv‑TasNet (Asteroid)")
    ap.add_argument("--input", type=str, required=True, help="Path to input .wav file")
    ap.add_argument("--output", type=str, default="separated", help="Output directory for stems")
    ap.add_argument("--device", type=str, default="auto", help="Compute device ('cpu', 'cuda', or 'auto')")
    ap.add_argument("--model", type=str, default=PRETRAINED_MODEL, help="Hugging Face model ID")
    args = ap.parse_args()

    pipeline = AudioSeparationPipeline(model_id=args.model, device=args.device)
    pipeline.separate(args.input, args.output)

if __name__ == "__main__":
    main()
