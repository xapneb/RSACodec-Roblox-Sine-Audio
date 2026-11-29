"""
Three rulers on one bit of difference, measured through files, for the two fill arms.

Flat fill versus shaped fill is a question about a noise floor in the dead bands above the shape
cutoff, and gain-fitted ES structurally prefers silence, so it is not evidence (see README,
"Rulers"). What is left is the audible ledger: sum max(0, E_bin - THR_bin) over the ERROR spectrum,
where THR is the mask of the ORIGINAL, shared by both arms so neither is graded against its own
curve. And now a third one, because the ledger has a blind spot this comparison lives in: EAR
scores excitation per auditory filter against the original and never sees the allocator's threshold,
so it can report on a high band that the pooled ledger buries under 0-10 kHz error power.

This goes through the CLIs, because a harness that re-implements the decoder can be self-consistent
and still wrong. Same file, same target, one bit apart.
"""
import os
import subprocess
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(os.path.dirname(HERE), "rsc2_testing_lab")
PY = sys.executable
sys.path.insert(0, HERE)
import rsc3_codec as r3
import rsc3_ear as ear

N2 = 4096


def read_wav(p):
    w = wave.open(p, "rb")
    sr = w.getframerate()
    raw = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768.0
    w.close()
    return raw.reshape(-1, 2), sr


# The shape field is the default now, so the flat arm is the one that has to be named. Left the
# other way round, `[]` and `--fill-shape` encode the same file and this prints one arm twice.
#
# Four arms, and the two that look like padding are the reason to read the numbers at all. EAR is
# built to undo a specific bias - it says so: noise that restores a band's spectrum reads as worse
# than the hole it replaced in ES - so it is not a neutral judge of "should there be something in
# this band". Two controls decide whether its verdict means anything. `off` is the floor: if silence
# scores about the same as the shipped fill, then whatever EAR is reacting to is not the high band.
# `loud` is the false positive: a fill leveled at the band's own energy ignores the mask, so if EAR
# ranked that ABOVE the capped one it would be rewarding energy, and every dB this table reports for
# the shape field would be borrowed from a scheme that puts hiss where the mask said silence.
ARMS = (("off", ["--no-fill"]), ("flat", ["--no-fill-shape"]),
        ("shape", []), ("loud", ["--fill-mode", "mean"]))
print(f"{'file':>10} {'arm':>6} {'kbit/s':>8} {'fit ES':>8} {'audible dB':>11}   "
      f"{'audible frac':>12} {'EAR':>7} {'worst':>7}")
for src in ("cam15.wav", "ij15.wav"):
    for target in (10.0,):
        seen = {}
        for arm, extra in ARMS:
            tmp, wav = "_sa.rsc3", "_sa.wav"
            subprocess.run([PY, "-u", "-B", os.path.join(".", "rsc3_encode.py"),
                            os.path.join(LAB, src), "-o", tmp, "--bitrate", str(target), *extra],
                           cwd=HERE, capture_output=True, text=True, check=True)
            subprocess.run([PY, "-u", "-B", os.path.join(".", "rsc3_decode.py"), tmp, "-o", wav],
                           cwd=HERE, capture_output=True, text=True, check=True)
            x, sr = read_wav(os.path.join(LAB, src))
            y, _ = read_wav(wav)
            size = os.path.getsize(tmp)
            n = min(len(x), len(y))
            x, y = x[:n], y[:n]
            lo = 3 * N2
            g = (float(np.dot(x[lo:-N2, 0], y[lo:-N2, 0]))
                 / max(float(np.dot(y[lo:-N2, 0], y[lo:-N2, 0])), 1e-300))
            es = 10 * np.log10(float(np.mean(x[lo:-N2, 0] ** 2))
                               / max(float(np.mean((x[lo:-N2, 0] - g * y[lo:-N2, 0]) ** 2)),
                                     1e-300))
            A = r3.amplitude(r3.analyse(x[:, 0], N2)[0], N2)
            nf, nc = A.shape
            THR = np.array([10 ** (0.1 * r3.threshold_dbfs(
                20 * np.log10(np.maximum(np.abs(A[i]), 1e-30)), sr, nc, True))
                for i in range(nf)])
            E = r3.amplitude(r3.analyse(y[:, 0] - x[:, 0], N2)[0], N2) ** 2
            sl = slice(3, nf - 1)
            aud = float(np.maximum(0.0, E[sl] - THR[sl]).sum())
            # EAR takes the original as the reference and the decoded file as the test, and fits its
            # own gain before scoring, refusing the fit when the correlation is too low to mean
            # anything. Report the fit alongside the score: a file that is hot is allowed to look
            # clean to a ratio, and the gain column is what stops that being a secret.
            #
            # And report the split, because the total is the number a noise injection can farm. EAR
            # is 0.01 for hiss 20 dB under a band (its own self-test says so), so putting low-level
            # noise anywhere is nearly free on this ruler while a hole is expensive. `miss` is what
            # a fill can buy; `over` is what it pays. A drop in the total that is entirely `miss`,
            # with `over` unmoved, is a fill that restored a pattern. A drop that `over` paid for
            # with a bigger one somewhere else is a codec learning to game the score.
            rec = ear.score(x, y, sr)
            print(f"{src:>10} {arm:>6} "
                  f"{size * 8 / (n / sr) / 1000.0 / 2:8.2f} {es:8.2f} "
                  f"{10 * np.log10(aud / ((nf - 4) * nc) + 1e-300):11.1f}   "
                  f"{100 * aud / max(float(E[sl].sum()), 1e-300):11.1f}%  "
                  f"{rec['ear']:7.2f} {rec['worst']:7.2f}  "
                  f"miss {rec['miss']:6.2f} over {rec['over']:5.2f}"
                  + ("   gain refused" if rec["gain_rejected"] else ""))
            seen[arm] = rec
            for f in (tmp, wav):
                if os.path.exists(f):
                    os.remove(f)
        # Say what the table means, in the same breath as printing it. This one is not a style
        # choice: the EAR column on its own reads like a verdict for the fill, and the arm that wins
        # it is the one the mask audit convicts. A future reader who runs this without the audit next
        # to it should not have to work that out from four numbers.
        if seen.get("loud", {}).get("ear", 1e9) < seen.get("shape", {}).get("ear", -1e9):
            print(f"  EAR ranks {src}'s mask-illegal arm BEST (loud {seen['loud']['ear']:.2f} vs "
                  f"shape {seen['shape']['ear']:.2f}): this ruler is ordering the files by how much "
                  f"noise they inject, not by how well they hide it. The move is all in miss; over "
                  f"never charges for it.")
        print()
