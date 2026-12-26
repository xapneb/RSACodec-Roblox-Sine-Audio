"""_tns_probe.py - does frequency-axis prediction shaping buy anything, in equal bytes?

The claim under test is the mechanism, not the score: a prediction filter along frequency, run
before the quantiser and inverted after the reconstruction, is supposed to push the same error
under the peaks the mask already hides. If that is true it shows up as a better EAR at the same
payload. If it is not true it shows up as the same EAR for a worse one, because the side info is
charged inside the budget.

Two things are measured, and only the first one is the arbiter:
  * EAR, rate-matched. Diagnostic. A shape change that reads as a smaller error is not proof.
  * The reconstructed error against the *decoded* frame, not the encoder's opinion of it: the
    recon comes out of reconstruct_bands with the inverse filter in it, which is what the decoder
    will run.

The arms differ by the three dials that could matter, and nothing else:
  order  how many taps. Past some point an order-8 prediction of a 2048-bin envelope says nothing
         the block can use and the frame pays bits for it.
  gate   the prediction gain a frame needs before it gets a filter. This is the transient gate,
         and a low one lets a smeared block take a filter that pre-echoes.
  shift  whether the threshold follows the response. The mechanism says it must; the arm says
         whether the encoder believes the mechanism.
"""
from __future__ import annotations

import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import librosa

import rsc3_codec as r3
import rsc3_ear as ear
import rsc3_encode as enc
import rsc3_stream as st

N2 = 4096
TARGET_BPF = float(os.environ.get("TNS_BPF", 1024))
FIXTURES = [("_cat15", "_cat15.wav"), ("_cat15hf", "_cat15hf.wav"),
            ("_soup15", "_soup15.wav")]
# The lab's own long fixtures, when this checkout has them. They are not the same claim as the
# 15-second cuts: a mechanism that pays on a cut can still fail on a full track.
EXTRA = ("bike", "cat", "lan", "no", "pix", "sneeze", "hold")
FIXTURES += [(f, f + ".wav") for f in EXTRA]


def fit(A, order, gate, mode, cap, smooth=0):
    """The filter, on the grid, in the shape the frame will carry."""
    k, gain = r3.tns_analysis(A, order, mode=mode, min_gain_db=gate, cap=cap, smooth=smooth)
    kq = st.tns_quantise(k, order=order)[0]
    return kq, gain


def audible_error(X, Xd, thr_db):
    """Error energy that sits above the masking threshold, in dB of the total error.

    The mechanism's own number, and the reason to read it before the EAR. An error that moves from
    above the mask to under it has not been reduced at all, and a smaller error that lands in an
    audible place is not an improvement, so this is what separates "shaped" from "redistributed".
    """
    err = 20.0 * np.log10(np.maximum(np.abs(X - Xd), 1e-30))
    p = 10.0 ** (err / 10.0)
    tot = float(p.sum())
    if tot <= 0.0:
        return -990.0
    return float(10.0 * np.log10(float(p[err > np.broadcast_to(thr_db, err.shape)].sum()) / tot))


def encode_at(A, sr, budget, thr, tns=None):
    """One payload, at the plane count given, with the reconstruction the decoder will hear."""
    p, rc = enc.encode_channel(A, sr, budget, psycho=True, want_cost=False, fill=True,
                               mode="safe", shape=True, build_recon=True,
                               A_db=20.0 * np.log10(np.maximum(np.abs(A), 1e-30)), thr=thr,
                               pvq=True, pvq_compact=True, pvq_refine=False, fold=True,
                               tns=tns)
    return len(p), rc


def rate_match(A, sr, thr, tns, target_bpf, nfr, hint=None):
    """The largest plane count whose payload lands under the target. Charged honestly: the
    prediction coefficients and the mid/side mask are inside `len(p)`, so the ladder is buying
    them with the same bytes as everything else.

    `hint` is a plane count an earlier arm settled on. The window around it is wide in the units
    that matter and short in the units that cost time: TNS moves a plane count by a few, and an
    arm that needed 64 planes more than the baseline is a different codec rather than the same one
    with a filter. `hit_edge` then says the bracket did not hold and the number is not comparable.
    """
    target = target_bpf * nfr / 8.0
    if hint is None:
        lo, hi = 1, 16384
    else:
        lo, hi = max(1, int(hint) - 64), int(hint) + 64
    best = lo
    for _ in range(14 if hint is None else 7):
        mid = (lo + hi) // 2
        n, _ = encode_at(A, sr, mid, thr, tns)
        if n <= target:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    # The last `lo` of a bisection is one probe past what was verified, and encoding it lands a few
    # bytes over the line. An arm that pays for its own side info out of the overshoot is not rate
    # matched, so the search keeps the plane it actually checked.
    n, rc = encode_at(A, sr, best, thr, tns)
    edge = hint is not None and (best >= hint + 64 or best <= max(1, hint - 65))
    return n * 8.0 / nfr, n, best, rc, edge


def main():
    # n2 is the knob that decides whether the mechanism has any work left to do. A block wide
    # enough to name every partial already knows its own envelope bin by bin, and a codec that
    # pays for band-level gain words has modelled the same curve a prediction filter would fit.
    # The standards put TNS on 1024-sample blocks for that reason, so the coarse geometry is the
    # arm that decides whether the feature is worth shipping, not the fine one.
    n2, nch = int(os.environ.get("TNS_N2", N2)), 1
    dur = float(os.environ.get("TNS_DUR", "15"))
    fix = os.environ.get("TNS_FIX", "")
    quick = os.environ.get("TNS_QUICK", "")
    for name, path in FIXTURES:
        if fix and fix != name:
            # An explicit path overrides the fixture list, so a file this checkout does not carry
            # (a lab transient, for instance) can be probed without editing the file.
            if fix.endswith(".wav"):
                name, path = os.path.splitext(os.path.basename(fix))[0], fix
            else:
                continue
        if not os.path.exists(path):
            print(f"== {name}  SKIP ({path} not in this checkout)")
            continue
        x, sr = librosa.load(path, sr=48000, mono=True, duration=dur)
        x = np.ascontiguousarray(x, np.float64)
        nfr = st.frame_count(len(x), n2)
        A0 = r3.amplitude(r3.analyse(x, n2)[0], n2)
        # `geometry` publishes WIDTH_PAD, and the `global WIDTH` line lives in main(). A probe that
        # calls geometry without that line codes at the module default of 16 bins while the encoder
        # writes 32, so every number it prints is about a file nobody ships. Set it the way main does.
        enc.WIDTH = enc.auto_width(TARGET_BPF)
        r3.BAND_WIDTH = enc.WIDTH
        enc.geometry(n2, sr, enc.WIDTH, erb=False)
        nc = A0.shape[1]
        print(f"== {name}  {sr} Hz  {nfr} frames  n2={n2}  width={enc.WIDTH} "
              f"order={st.tns_order(n2)}  dur={dur}", flush=True)

        thr_a = r3.threshold_dbfs(20.0 * np.log10(np.maximum(np.abs(A0), 1e-30)),
                                 sr, nc, psycho=True)

        # Baseline. Everything after this has to beat this number at this byte count.
        t0 = time.time()
        bpf, nbytes, hint, rec, _ = rate_match(A0, sr, thr_a, None, TARGET_BPF, nfr)
        base = ear.score_mono(x, np.ascontiguousarray(r3.synthesise(rec * (n2 / 4.0), n2,
                                                                    len(x))), sr)
        print(f"  off              b/f={bpf:7.1f}  bytes={nbytes:8d}  ear={base['ear']:6.3f}"
              f" miss={base['miss']:6.3f} over={base['over']:6.3f} worst={base['worst']:6.2f}"
              f" es={base['es']:6.3f} plane={hint} aud={audible_error(A0, rec, thr_a):7.1f} dB"
              f"  t={time.time() - t0:5.1f}s", flush=True)

        order = st.tns_order(n2)
        caps = [float(v) for v in os.environ.get("TNS_CAP", "12.0,98.0").split(",")]
        # (order, prediction-gain gate, what is predicted, envelope smoothing in bins).
        # Signed coefficients with no smoothing is the only formulation that measured a flat-ish
        # response, so it is what gets tested; the envelope fits are here to show what the response
        # ceiling is protecting against rather than to be chosen from.
        arms = [(order, 6.0, "signed", 1), (order, 0.0, "signed", 1), (2, 0.0, "signed", 1),
                (order, 0.0, "db", 8)]
        if quick:
            # The single arm the sweep left standing: a low-order fit of the signed coefficients,
            # with no response ceiling, because that is the only configuration that ever measured
            # a real gain. One order and one mode so the answer is not an accident of the bracket.
            arms = [(2, 0.0, "signed", 1)]
        shifts = [int(v) for v in os.environ.get("TNS_SHIFT", "1,0").split(",")]
        for order_i, gate, mode, sm in arms:
            kq, gain = fit(A0, order_i, gate, mode, 0.98, smooth=sm)
            for cap in caps:
                # The ceiling is applied here, not inside encode_channel, so an arm can name it.
                # Both readings are the same arithmetic, and this way the arm says what it did.
                r3.TNS_MAX_BOOST_DB = 1e9
                kk = kq.copy()
                kk[st.tns_boost_db(kk, nc) > cap] = 0.0
                en = st.tns_enabled(kk)
                resp = st.tns_response_db(kk, nc)
                cost = st.tns_field_bits(kk, order_i) / float(nfr)
                for shift in shifts:
                    thr = thr_a + shift * resp
                    t0 = time.time()
                    bpf, nbytes, _, rec, edge = rate_match(A0, sr, thr, kk, TARGET_BPF, nfr,
                                                           hint)
                    y = np.ascontiguousarray(r3.synthesise(rec * (n2 / 4.0), n2, len(x)))
                    r = ear.score_mono(x, y, sr)
                    d = r["ear"] - base["ear"]
                    # The sub-parts read before the total: pre-echo is a time story and shaping is
                    # a frequency story, and a mechanism that is a wash on the total is decided by
                    # which part it moves.
                    print(f"  on o{order_i} g{gate:4.0f} {mode}/s{sm} c{cap:5.1f}"
                          f" sh{shift:+d}  "
                          f"b/f={bpf:7.1f}  bytes={nbytes:8d}  ear={r['ear']:6.3f} ({d:+.3f})"
                          f" miss={r['miss']:6.3f}({r['miss'] - base['miss']:+.3f})"
                          f" over={r['over']:6.3f}({r['over'] - base['over']:+.3f})"
                          f" worst={r['worst']:6.2f}({r['worst'] - base['worst']:+.2f})"
                          f" es={r['es']:6.3f}"
                          f" aud={audible_error(A0, rec, thr_a):7.1f}"
                          f" side={cost:5.1f} b/f"
                          f" frames={100.0 * en.mean():5.1f}%"
                          f" gain={float(np.mean(gain[gain > 0])) if gain.any() else 0.0:5.1f} dB"
                          f"{'  !edge' if edge else ''}  t={time.time() - t0:5.1f}s", flush=True)
        del x, rec


if __name__ == "__main__":
    main()
