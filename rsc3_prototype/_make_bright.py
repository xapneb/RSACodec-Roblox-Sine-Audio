"""Build the fixture the mask line is missing: 15 s of real audio that is still alive above 13 kHz.

`cat15` is `cat.wav`'s first 15 seconds, and that window is dead above about 12 kHz - loudest bin
past 16 kHz: -97 dBFS. So every threshold change ever measured on it came out neutral for a reason
that has nothing to do with hearing. This slides the same source 5 s at a time, keeps the 15 s
window with the most HF, writes it next to the other fixtures (gitignored, like every wav here),
and prints what is in it in dBFS, calibrated: a sine at -3 dBFS has to read -3 dBFS.

Needs `cat.wav` in this checkout, which `*.wav` keeps out of git. If it is missing, say so and use
`refsine.py` to synthesize something bright instead - do not run the HF arms against `cat15` and
report a null.
"""
import os
import sys
import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "rsc3_prototype", "cat.wav")
OUT = os.path.join(HERE, "_cat15hf.wav")
SEC = 15


def mono(x):
    return x.mean(axis=1) if x.ndim > 1 else x


def peaks(x, sr, win):
    """Peak bin per band, in dBFS, over every `win`-sample frame of the file."""
    x = mono(x)
    w = np.hanning(win)
    f = np.fft.rfftfreq(win, 1.0 / sr) / 1000.0
    bands = ((12, 14), (14, 16), (16, 18), (18, 20), (20, 24))
    out = {b: [] for b in bands}
    for s in range(0, x.shape[0] - win, win):
        X = np.abs(np.fft.rfft(x[s:s + win] * w)) * 2.0 / (win * w.mean())
        db = 20 * np.log10(np.maximum(X, 1e-12))
        for b in bands:
            m = (f >= b[0]) & (f < b[1])
            out[b].append(db[m].max())
    return {b: np.array(v) for b, v in out.items()}


def main():
    if not os.path.exists(SRC):
        sys.exit(f"missing {SRC}: this fixture is cut from it, and *.wav is gitignored")
    sr, x = wavfile.read(SRC)
    xs = x.astype(np.float64) / 32768.0
    print(f"source {os.path.basename(SRC)} {x.shape[0] / sr:.1f}s, per 1 s frame:")
    for b, v in peaks(xs, sr, 16384).items():
        print(f"  {b[0]}-{b[1]} kHz  peak {v.max():6.1f} dBFS  median {np.median(v):6.1f}")
    best, bestv = None, -1e18
    for t in range(0, int(x.shape[0] / sr) - SEC, 5):
        v = peaks(xs[int(t * sr):int((t + SEC) * sr)], sr, 16384)[(16, 18)].max()
        if v > bestv:
            best, bestv = t, v
    seg = xs[int(best * sr):int((best + SEC) * sr)]
    wavfile.write(OUT, sr, x[int(best * sr):int((best + SEC) * sr)])
    print(f"brightest {SEC} s window: {SRC}@{best}s, 16-18k peak {bestv:.1f} dBFS -> {OUT}")
    for b, v in peaks(seg, sr, 8192).items():
        print(f"  {b[0]}-{b[1]} kHz  peak {v.max():6.1f} dBFS  median {np.median(v):6.1f}"
              f"  frames over a -64 dBFS floor: {100 * np.mean(v > -64.0):.0f}%")


if __name__ == "__main__":
    main()
