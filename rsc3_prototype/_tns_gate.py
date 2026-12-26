"""Which frame gate the prediction filter should ship with, measured.

The mask-relative rule replaced a flat ceiling without being measured, and it filtered nothing.
This asks each rule the same question on the same fixtures at the same byte count: how many frames
does it keep, and what does the ear-facing number do when it does.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import librosa

import rsc3_codec as r3
import rsc3_ear as ear
import rsc3_encode as enc
import rsc3_stream as st

N2 = 4096
TARGET_BPF = float(os.environ.get("TNS_BPF", 1024))
DUR = float(os.environ.get("TNS_DUR", "6"))
FIXTURES = [("_cat15", "_cat15.wav"), ("_cat15hf", "_cat15hf.wav"),
            ("_soup15", "_soup15.wav"), ("hold", "hold.wav"), ("bike", "bike.wav")]


def encode_at(A, sr, budget, thr, tns=None):
    p, rc = enc.encode_channel(A, sr, budget, psycho=True, want_cost=False, fill=True,
                               mode="safe", shape=True, build_recon=True,
                               A_db=20.0 * np.log10(np.maximum(np.abs(A), 1e-30)), thr=thr,
                               pvq=True, pvq_compact=True, pvq_refine=False, fold=True,
                               tns=tns)
    return len(p), rc


def rate_match(A, sr, thr, tns, target_bpf, nfr, hint=None):
    target = target_bpf * nfr / 8.0
    lo, hi = (1, 16384) if hint is None else (max(1, int(hint) - 64), int(hint) + 64)
    best = lo
    for _ in range(14 if hint is None else 7):
        mid = (lo + hi) // 2
        n, _ = encode_at(A, sr, mid, thr, tns)
        if n <= target:
            best, lo = mid, mid + 1
        else:
            hi = mid - 1
    n, rc = encode_at(A, sr, best, thr, tns)
    return n * 8.0 / nfr, n * 8.0, best, rc


def main():
    arms = [("off", None, None)]
    # The mask-relative rule read through both lenses, and the rule it replaced. Where band and bin
    # agree, the lens does not matter; where they disagree, `worst` says which one is protecting.
    for margin in (12.0, 24.0, r3.TNS_BAND_MARGIN_DB):
        arms.append((f"band m{margin:g}", "band", margin))
        arms.append((f"bin  m{margin:g}", "bin", margin))
    arms.append(("flat none", "flat", 1e9))
    # The order the frame's field is *written* with, not the order the fit uses. The CLI derives it
    # from n2 and only trims it down by --tns-order, so a 2-tap fit inside an n2=4096 block pays the
    # wider count field; measuring with the narrower one prints side info that is cheaper than the
    # bytes on disk. (EAR is unaffected, because the arm is rate-matched against a payload that
    # already contains the field; this is only about what the column says.)
    field_order = st.tns_order(N2)
    fit_order = min(st.tns_order(N2), r3.TNS_ORDER)
    for name, path in FIXTURES:
        if not os.path.exists(path):
            print(f"== {name}  SKIP")
            continue
        x, sr = librosa.load(path, sr=48000, mono=True, duration=DUR)
        x = np.ascontiguousarray(x, np.float64)
        nfr = st.frame_count(len(x), N2)
        A = r3.amplitude(r3.analyse(x, N2)[0], N2)
        nc = A.shape[1]
        # `geometry` publishes the padded geometry and nothing else; `main` has the global WIDTH line
        # that goes with it, and a probe that calls geometry without that line runs 16-bin bands
        # against a codec that writes 32. This is the exact mistake auto_width's docstring warns
        # about, so it is set here the way main sets it, and it is why this probe's numbers were
        # never comparable to anything that came out of the CLI.
        enc.WIDTH = enc.auto_width(TARGET_BPF)
        r3.BAND_WIDTH = enc.WIDTH
        enc.geometry(N2, sr, enc.WIDTH, erb=False)
        A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
        thr_a = r3.threshold_dbfs(A_db, sr, nc, psycho=True)
        print(f"== {name}  {sr} Hz  {nfr} frames  n2={N2}  width={enc.WIDTH}  dur={DUR:g}s",
              flush=True)
        hint = None
        base = None
        for tag, mode, arg in arms:
            if mode is None:
                k, thr = None, thr_a
            else:
                k, thr, _hot = enc.tns_prepare(A, A_db, thr_a, sr, order=fit_order, gate=mode,
                                               margin=arg)
                if thr is None:
                    thr = thr_a
            bpf, nbytes, plane, rec = rate_match(A, sr, thr, k, TARGET_BPF, nfr, hint)
            if hint is None:
                hint = plane
            y = np.ascontiguousarray(r3.synthesise(rec * (N2 / 4.0), N2, len(x)))
            r = ear.score_mono(x, y, sr)
            if base is None:
                base = r["ear"]
            en = 100.0 * float(np.mean(st.tns_enabled(k))) if k is not None else 0.0
            side = st.tns_field_bits(k, field_order) / nfr if k is not None else 0.0
            print(f"  {tag:<12} b/f={bpf:7.1f} bytes={nbytes:8,.0f} ear={r['ear']:6.3f}"
                  f" ({r['ear'] - base:+.3f}) miss={r['miss']:6.3f} over={r['over']:6.3f}"
                  f" worst={r['worst']:6.2f} es={r['es']:6.3f} frames={en:5.1f}%"
                  f" side={side:5.1f} b/f plane={plane}", flush=True)
        del x, A, rec


if __name__ == "__main__":
    main()
