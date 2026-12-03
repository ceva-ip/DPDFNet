#!/usr/bin/env python3
"""Convert mono 48 kHz audio to the manifest consumed by compare_streams.py.

The CI clips mix a public-domain LibriVox reading with recorded noise.
HushMic credits stephan for the café ambience, C40115 for the keyboard,
and Gravity Sound for the fan. See their source credits and licenses at
https://github.com/Fovty/HushMic/blob/ede5673734f4bd8f3676c1195464bb0b146ddb8a/docs/demo/ASSETS.md.
"""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from enhance_wav import spectra


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("clips", nargs="+", type=Path)
    args = parser.parse_args()
    if len({clip.stem for clip in args.clips}) != len(args.clips):
        parser.error("Audio clips must have distinct stems")

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    cases = []
    for clip in args.clips:
        audio, rate = sf.read(clip, dtype="float32", always_2d=True)
        if rate != 48000 or audio.shape[1] != 1 or not len(audio) or not np.isfinite(audio).all():
            raise ValueError(f"Expected nonempty finite mono 48 kHz audio at {clip}")

        frames = args.manifest.with_name(f"{clip.stem}.f32").resolve()
        with frames.open("wb") as output:
            for hops, frame in enumerate(spectra(audio[:, 0]), start=1):
                frame.tofile(output)
        cases.append({
            "id": clip.stem,
            "path": str(frames),
            "sha256": hashlib.sha256(frames.read_bytes()).hexdigest(),
            "hops": hops,
        })
    args.manifest.write_text(json.dumps({"cases": cases}, indent=2) + "\n")


if __name__ == "__main__":
    main()
