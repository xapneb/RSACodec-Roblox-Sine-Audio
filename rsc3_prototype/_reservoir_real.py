"""What does a real encode, through the shipping codec, deliver for a bit reservoir?

Two earlier probes priced the reservoir off the same field estimator and agreed on +2 to +4 dB at
low rate on sparse material. Neither one wrote a file. A model arm cannot see the noise fill, the
shape words, band folding, the mid/side decision, or a decoder, and the shipping defaults turn all
four on: a gain that survives pricing and dies on the way to the speaker is this codec's most
common failure mode, so this measures the file.

Two arms, same audio, same shipped flags, each landed by its own control:

  uniform      the plane count the rate search would pick. What ships today.
  reservoir    one price threshold charged across the whole file, so a frame buys planes for as
               long as its own prices clear it. Cheapest rule that got the gain, and the one whose
               depth map is legal on the grammar already in use.

Both arms go through `encode_channel`, so the fill words, shape words, fold, the mid/side mask and
the reconstruction are the encoder's own. ES is `main`'s: synthesise the reconstruction the decoder
will produce, compare against the source over the interior, no playback gain.

Rate is matched on the *bytes written*, not on the nominal target. A reservoir moves the cost of
the per-frame count field - the probes found it gets cheaper when the counts move - and matching
on a target would let that discount pass as quality. The predictor is the encoder's own `_price_bpf`
and it is checked against the file after, because a rate model that lies is how every number below
stops meaning anything.

Run:  python _reservoir_real.py
Env:  FIX="_cat15.wav,_soup15.wav"  BR="12,24,64"  DUR=15
"""
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import librosa

import rsc3_codec as r3
import rsc3_encode as enc
import rsc3_stream as st

N2 = 4096


def priced(A, A_db, thr, sr, budget, floor_db, fill, shape, mode):
    """What the writer says this channel costs per frame at this dial."""
    return enc._price_bpf(A, A_db, thr, sr, budget, fill, shape, mode, pvq=False,
                          floor_db=floor_db)


def interior(x):
    """The samples a synthesis window reaches. Anything outside it is not a fair test."""
    lo = 3 * N2
    hi = x.size - N2
    if hi <= lo:
        raise ValueError("clip too short to score past the analysis windows")
    return slice(lo, hi)


def sample_es(y, x):
    """ES against the source, on samples that have already been synthesised."""
    s = interior(x)
    ref = x[s]
    return 10.0 * math.log10(float(np.mean(ref ** 2)) /
                             max(float(np.mean((y[s] - ref) ** 2)), 1e-300))


def measure(rec, x, sr):
    """`main`'s quality number, on the reconstruction the decoder will hand the speaker."""
    y = r3.synthesise(np.asarray(rec, np.float64) * (N2 / 4.0), N2, x.size)
    s = interior(x)
    ref = x[s]
    err = float(np.mean((y[s] - ref) ** 2))
    sig = float(np.mean(ref ** 2))
    den = float(np.mean(y[s] ** 2))
    fit = float(np.mean(y[s] * ref) / den) if den > 0 else 1.0
    fitterr = float(np.mean((ref - fit * y[s]) ** 2))
    return (10.0 * math.log10(sig / max(err, 1e-300)),
            10.0 * math.log10(sig / max(fitterr, 1e-300)),
            20.0 * math.log10(max(abs(fit), 1e-12)))


def total_bits(price_bpf, nfr):
    """What the model says this file costs, in bits.

    `bpf` is per frame and the frame count is exact, so the file is their product. Multiplying in
    the frame rate instead prices a file of the wrong length, and a bisection against that lands
    at the empty end of the dial, which is the bug this function exists to make impossible.
    """
    return price_bpf * nfr

def arm(A, A_db, thr, sr, nfr, budget, floor_db, fill, shape, mode, fold):
    payload, recon = enc.encode_channel(A, sr, budget, psycho=True, fill=fill, mode=mode,
                                        shape=shape, build_recon=True, A_db=A_db, thr=thr,
                                        fold=fold, floor_db=floor_db)
    return payload, recon


def decode_back(payload, nfr, sr, budget, x):
    """Read this arm back with the shipping decoder and return its samples.

    The header is packed the way `main` packs it, so nothing here is a private contract: the
    decoder gets its flags from the file, derives the geometry from sr and n2, and is told nothing
    about how the planes were distributed. That is the test. A file whose per-frame plane counts
    move can only survive if every frame states its own depth, which is what the count field claims
    to do and what nobody had asked of a real encode before now.
    """
    import tempfile

    import rsc3_decode as dec
    flags = st.FILL_FLAG | st.SHAPE_FLAG | st.FOLD_FLAG
    # The budget field is printed by the decoder and read by nobody, so for a reservoir file,
    # whose dial is a price and not a count, this probe just parks it at a non-negative number.
    # What a shipping encoder would put there is a design question this file has not answered.
    h = st.pack_header(sr, 1, N2, enc.WIDTH, x.size, max(0, int(budget)), [len(payload)],
                       flags=flags)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "arm.rsc3")
        with open(path, "wb") as f:
            f.write(h)
            f.write(payload)
        blob = open(path, "rb").read()
        got = st.unpack_header(blob)
        off = got["body_off"]
        chan = blob[off:off + got["lens"][0]]
        assert got["nch"] == 1 and got["n2"] == N2
        X = dec.decode_channel(chan, nfr, N2, got["width"],
                               fill=bool(got["flags"] & st.FILL_FLAG),
                               shape=bool(got["flags"] & st.SHAPE_FLAG),
                               sr=got["sr"], fold=bool(got["flags"] & st.FOLD_FLAG))
        return r3.synthesise(X * (N2 / 4.0), N2, x.size)


def main():
    dur = float(os.environ.get("DUR", "15"))
    rates = [float(v) for v in os.environ.get("BR", "12,24,64").split(",")]
    clips = os.environ.get("FIX", "_cat15.wav,_soup15.wav").split(",")
    for clip in clips:
        p = clip if os.path.isabs(clip) else os.path.join(HERE, clip)
        if not os.path.exists(p):
            print(f"SKIP {clip}", flush=True)
            continue
        x, sr = librosa.load(p, sr=48000, mono=True, duration=dur)
        x = np.ascontiguousarray(x, np.float64)
        hop = N2 // 2
        frate = sr / hop
        for kbps in rates:
            target_bpf = kbps * 1000.0 / frate
            enc.WIDTH = enc.auto_width(target_bpf)
            r3.BAND_WIDTH = enc.WIDTH
            enc.geometry(N2, sr, enc.WIDTH, erb=False)
            A = r3.amplitude(r3.analyse(x, N2)[0], N2)
            nfr, nc = A.shape
            A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
            thr = r3.threshold_dbfs(A_db, sr, nc, psycho=True)
            cap = int(nc * st.MAX_BITS)

            # uniform: the largest plane count the file can afford.
            ub_max = target_bpf * nfr
            lo, hi = 1, cap
            pu = 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if priced(A, A_db, thr, sr, mid, None, True, True, "safe") * nfr <= ub_max:
                    pu = mid
                    lo = mid + 1
                else:
                    hi = mid - 1

            up, urec = arm(A, A_db, thr, sr, nfr, pu, None, True, True, "safe", True)
            ub = len(up) * 8

            # reservoir: same bytes, dialled on the file rather than on a plane count. A higher
            # floor clears fewer prices, so the bisection walks the same monotone function down
            # and lands just inside the uniform arm's bytes.
            lo3, hi3 = -280.0, 130.0
            for _ in range(60):
                mid = 0.5 * (lo3 + hi3)
                v = priced(A, A_db, thr, sr, 0, mid, True, True, "safe")
                if total_bits(v, nfr) > ub:
                    lo3 = mid
                else:
                    hi3 = mid
                if hi3 - lo3 < 1e-9:
                    break
            tau = hi3

            rp, rrec = arm(A, A_db, thr, sr, nfr, 0, tau, True, True, "safe", True)
            rb = len(rp) * 8

            dep_u = enc.band_bits(A, sr, pu, psycho=True, A_db=A_db, thr=thr)
            dep_r = enc.band_bits(A, sr, 0, psycho=True, A_db=A_db, thr=thr, floor_db=tau)
            pu_f = dep_u.sum(axis=1)
            pr_f = dep_r.sum(axis=1)

            ue, ue_fit, ug = measure(urec, x, sr)
            re_, re_fit, rg = measure(rrec, x, sr)
            pred_u = priced(A, A_db, thr, sr, pu, None, True, True, "safe")
            pred_r = priced(A, A_db, thr, sr, 0, tau, True, True, "safe")

            # What the shipping decoder makes of these payloads. A file that reads back one bit
            # off lands the ES in the gutter from that frame onward, so agreement is the gate and
            # not a nicety: it is what separates "the grammar allows it" from "the grammar allows
            # it and somebody wrote it down wrong".
            yu = r3.synthesise(np.asarray(urec, np.float64) * (N2 / 4.0), N2, x.size)
            yr = r3.synthesise(np.asarray(rrec, np.float64) * (N2 / 4.0), N2, x.size)
            du = decode_back(up, nfr, sr, pu, x)
            dr = decode_back(rp, nfr, sr, tau, x)
            s = interior(x)
            agree_u = 10.0 * math.log10(float(np.mean(yu[s] ** 2)) /
                                        max(float(np.mean((du[s] - yu[s]) ** 2)), 1e-300))
            agree_r = 10.0 * math.log10(float(np.mean(yr[s] ** 2)) /
                                        max(float(np.mean((dr[s] - yr[s]) ** 2)), 1e-300))
            dec_u, dec_r = sample_es(du, x), sample_es(dr, x)
            au = "exact" if float(np.max(np.abs(du[s] - yu[s]))) < 1e-12 else f"{agree_u:.2f} dB"
            ar = "exact" if float(np.max(np.abs(dr[s] - yr[s]))) < 1e-12 else f"{agree_r:.2f} dB"

            print(f"\n== {os.path.basename(clip)}  {nfr} frames  target {kbps:4.0f} kbit/s  "
                  f"width {enc.WIDTH}  uniform budget {pu} planes", flush=True)
            print(f"   uniform    {ub / 8:9,.0f} B  {ub / (x.size / sr) / 1e3:6.2f} kbit/s   "
                  f"model {total_bits(pred_u, nfr) / 8:9,.0f} B   "
                  f"depth {pu_f.mean():5.1f} b/f ({pu_f.min():3.0f}..{pu_f.max():3.0f})   "
                  f"ES {ue:6.2f} dB  decoded {dec_u:6.2f}   "
                  f"round trip {au}", flush=True)
            print(f"   reservoir  {rb / 8:9,.0f} B  {rb / (x.size / sr) / 1e3:6.2f} kbit/s   "
                  f"model {total_bits(pred_r, nfr) / 8:9,.0f} B   "
                  f"depth {pr_f.mean():5.1f} b/f ({pr_f.min():3.0f}..{pr_f.max():3.0f})   "
                  f"ES {re_:6.2f} dB  decoded {dec_r:6.2f}   "
                  f"round trip {ar}   tau {tau:.2f} dB", flush=True)
            print(f"   rate {100.0 * (rb - ub) / max(ub, 1):+7.3f}%   "
                  f"ES {re_ - ue:+6.2f} dB   decoded ES {dec_r - dec_u:+6.2f} dB   "
                  f"fitted ES {re_fit - ue_fit:+6.2f} dB   "
                  f"silent frames {int((pr_f == 0).sum())}/{nfr}   "
                  f"depth p10/p50/p90 uniform {np.percentile(pu_f, [10, 50, 90]).round(1)} "
                  f"reservoir {np.percentile(pr_f, [10, 50, 90]).round(1)}", flush=True)


if __name__ == "__main__":
    main()
