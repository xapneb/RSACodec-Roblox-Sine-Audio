"""
Bands that carry signal and got no bits, and which of the two doors shut on them.

The allocator decides twice. First whether a bin is for sale at all: a bin is priced when it clears
its own masking threshold, and its band's floor cannot buy it more cheaply than that, so a bin the
mask put under the line never enters the auction. Then a frame-sized auction buys the highest-priced
planes until the frame's budget is gone, and a band's depth is the deepest of its bins. A dead band
is therefore out for one of two reasons, and they want different fixes: a band whose every bin was
masked is the mask being right, and a band that was for sale and lost is a rate decision.

Three things this had to get right before its numbers meant anything, all learned the hard way:

* `--pvq` is off by default, so a plain `python rsc3_encode.py x.wav` prices **coefficients**, and
  the auditory-filter share that pyramids rank with is not in that path at all. An earlier revision
  subtracted `ear_filter_share_db` because it assumed the pyramid path, and reported a shortfall
  this codec never made.
* A band's depth is the max over its bins, so "this band has 3 bits" means its loudest bin has 3,
  not that the band bought three planes.
* `runpy` gives the encoder its own module globals, so geometry read off this import afterwards is
  the default and not what ran. The band width therefore comes off the writer's own calls, and the
  encoder's globals are re-set from it before anything is asked of it.

The guard is the shipped function: `band_bits` is called on the recorded geometry and its depths
must match what the writer wrote, so if the codec and this probe ever part ways it says so on the
console instead of quietly diagnosing a codec that no longer exists.

The mask dump across the band axis rides along because it is the same per-band readout, and no HF
question is answerable without knowing what the masker said.

Usage:  python _dead_signal.py SRC [--bitrate 24] [--frame 100] [--above -80] [--no-dump]
"""
import argparse
import contextlib
import io
import os
import re
import runpy
import sys
import tempfile
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import librosa

import rsc3_codec as r3
import rsc3_encode as enc
import rsc3_stream as st

N2 = 4096
STEP = 6.02


def encode_and_record(src, bitrate, erb):
    """The shipped encoder, with its band depths and its frame budget kept."""
    x, _ = librosa.load(src, sr=48000, mono=False)
    x = np.asarray(x, np.float64)
    ch = x if x.ndim == 1 else x[0]
    fd, wav = tempfile.mkstemp(prefix="dead_sig_", suffix=".wav")
    os.close(fd)
    fd, stream = tempfile.mkstemp(prefix="dead_sig_", suffix=".rsc3")
    os.close(fd)
    fd, dec = tempfile.mkstemp(prefix="dead_sig_", suffix=".wav")
    os.close(fd)
    with wave.open(wav, "wb") as wv:
        wv.setnchannels(1)
        wv.setsampwidth(2)
        wv.setframerate(48000)
        wv.writeframes(np.clip(np.round(ch * 32767.0), -32768, 32767).astype("<i2").tobytes())

    wrote = {}
    saved = st.reconstruct_bands

    def rec_band(E, b, mant, levels=None, frame=0, width=16, shape=None, pulses=None):
        if np.ndim(E) == 1:
            wrote[int(frame)] = np.asarray(b, np.int64).ravel()
            wrote["width"] = int(width)
        return saved(E, b, mant, levels, frame, width=width, shape=shape, pulses=pulses)

    st.reconstruct_bands = rec_band
    buf = io.StringIO()
    try:
        sys.argv = ["rsc3_encode.py", wav, "-o", stream, "--bitrate", str(bitrate), "--no-ms"]
        if erb:
            sys.argv += ["--erb-bands"]
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            runpy.run_path(os.path.join(HERE, "rsc3_encode.py"), run_name="__main__")
    finally:
        st.reconstruct_bands = saved
        for gone in (wav, stream, dec):
            os.unlink(gone)
    text = buf.getvalue()
    got = re.search(r"budget (\d+(?:\.\d+)?) b/f", text)
    if got is None:
        raise SystemExit("the encoder printed no frame budget, so there is no price to charge at")
    nfr = max(k for k in wrote if isinstance(k, int)) + 1
    if len([k for k in wrote if isinstance(k, int)]) != nfr:
        raise SystemExit("band depths came back for fewer frames than the encoder wrote")
    return ch, np.stack([wrote[k] for k in range(nfr)]), wrote["width"], float(got.group(1))


def price_table(A_db, thr, level, planes):
    """Every plane's price, as `allocate` ranks them: the band's loudest bin floored at that bin's
    threshold, less 6.02 dB a plane, and -inf where the bin's own mask would not allow the sale."""
    p = (np.maximum(level[:, :, None], thr)[:, :, :, None]
         - STEP * (planes - 1.0)[None, None, None, :])
    legal = (thr[:, :, :, None] < p) & (A_db[:, :, :, None] > thr[:, :, :, None])
    return np.where(legal, p, -np.inf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--bitrate", type=int, default=24)
    ap.add_argument("--frame", type=int, default=100)
    ap.add_argument("--above", type=float, default=-80.0, help="dBFS, what counts as carrying signal")
    ap.add_argument("--no-dump", dest="dump", action="store_false",
                    help="census only, no per-band table for one frame")
    ap.add_argument("--erb", action="store_true", help="ERB-rate bands, as --erb-bands")
    a = ap.parse_args()

    src = a.src if os.path.isabs(a.src) else os.path.join(HERE, a.src)
    ch, bits, width, budget = encode_and_record(src, a.bitrate, a.erb)
    sr = 48000
    A = r3.amplitude(r3.analyse(np.ascontiguousarray(ch), N2)[0], N2)[:bits.shape[0]]
    nfr, nc = A.shape
    nb = bits.shape[1]
    if width * nb != nc:
        raise SystemExit(f"{width} bins over {nb} bands is not {nc} coefficients. The ragged ERB "
                         "grid does not have one width, and this probe prices a flat one, so use "
                         "it without --erb-bands until the geometry is carried per band.")
    enc.WIDTH = r3.BAND_WIDTH = width
    enc.geometry(N2, sr, width, erb=a.erb)

    A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    thr = r3.threshold_dbfs(A_db, sr, nc, psycho=True)[:nfr]
    thr3 = thr.reshape(nfr, nb, width)
    A3 = A_db.reshape(nfr, nb, width)
    level = A3.max(axis=2)
    hz = (np.arange(nb) + 0.5) * width * float(sr) / (2.0 * nc)
    planes = np.arange(1, int(r3.MAX_BITS_PER_COEF) + 1, dtype=np.float64)

    b_again = np.clip(np.asarray(enc.band_bits(A, sr, int(budget), True, A_db=A_db, thr=thr,
                                               pvq=False), np.int64), 0, st.MAX_BITS)
    caveat = ""
    if not np.array_equal(b_again, bits):
        d = int((b_again != bits).sum())
        w = int(np.abs(b_again - bits).max())
        # Reported, not explained. Reproducing these frames takes a slightly *larger* budget, which
        # means the writer's price table carried more prices than this probe rebuilds. A tie at the
        # auction rank was the first guess and it is wrong, so the note says only what was measured.
        caveat = (f"\n  NOTE band_bits re-solved here disagrees with the writer in {d} of "
                  f"{bits.size} band-frames by at most {w} plane, and needs a larger budget to "
                  f"reproduce them, so the writer priced more planes than this table shows. The "
                  f"cause is not identified here, and nothing below turns on it.")

    floor = -np.partition(-price_table(A3, thr3, level, planes).reshape(nfr, -1),
                          min(int(budget), nc * planes.size - 1), axis=1)[:, 0].reshape(-1)

    dead = bits <= 0
    sig = level > a.above
    both = dead & sig
    # A bin is for sale when it clears its own threshold, so a band is if any of its bins do. The
    # mask worth printing is the one belonging to the bin that sets the band's price: its loudest.
    peak = np.argmax(np.abs(A.reshape(nfr, nb, width)), axis=2)
    mask = np.take_along_axis(thr3, peak[:, :, None], axis=2)[:, :, 0]
    saleable = (A3 > thr3).any(axis=2)
    closed = both & ~saleable
    outbid = both & saleable
    gap = floor[:, None] - level
    # Where the threshold is the floor and not a mask, nothing is masked: a bin there is for sale
    # because it clears -120 rather than because a masker was cleared out of its way. A band is on the
    # floor when every one of its bins is, which is the same question as "did any masker reach here".
    floor_bin = thr3 <= r3.QUIET_FLOOR_DBFS + 1e-9
    floor_band = floor_bin.all(axis=2)
    edge = np.array([hz[k] for k in range(nb)])
    regions = [(2e3, 4e3, "2-4k"), (4e3, 8e3, "4-8k"), (8e3, 14e3, "8-14k"), (14e3, 2.4e4, "14-24k")]

    print(f"{os.path.basename(src)}  {nfr} frames  {a.bitrate} kbit/s  "
          f"{width}-bin bands x {nb}   --no-ms, one channel   budget {budget:.0f} b/f{caveat}")
    print(f"  frame floor median {float(np.median(floor)):6.1f} dB   "
          f"dead bands still carrying more than {a.above:.0f} dBFS: {int(both.sum())} of "
          f"{int(both.size)}")
    print(f"    closed by the mask          {int(closed.sum()):6d}   "
          f"for sale, lost the auction {int(outbid.sum()):6d}")
    if outbid.any():
        s = gap[outbid]
        print(f"      outbid by median {float(np.median(s)):5.1f} dB "
              f"({float(np.median(s)) / STEP:.1f} planes), "
              f"p10 {float(np.percentile(s, 10)):5.1f}, p90 {float(np.percentile(s, 90)):5.1f}")
        print("      by region:", "  ".join(
            f"{lab} {int(outbid[:, (edge >= lo) & (edge < hi)].sum())}"
            for lo, hi, lab in regions))
    if floor_band.any():
        print(f"      no masker reached this band, its threshold is {r3.QUIET_FLOOR_DBFS:.0f} "
              f"dBFS: {int(floor_band.sum())} of {int(floor_band.size)} band-frames "
              f"({float(floor_band.mean()) * 100:.0f}%)")
        print("      by region:", "  ".join(
            f"{lab} {float(floor_band[:, (edge >= lo) & (edge < hi)].mean()) * 100:3.0f}%"
            for lo, hi, lab in regions))

    if a.dump:
        fr = min(a.frame, nfr - 1)
        print(f"\nframe {fr}   dead bands carrying signal   (the floor here is {floor[fr]:.1f} dB)")
        print("  band    kHz   own dBFS   its mask   for sale  short by  why")
        rows = [k for k in range(nb) if dead[fr, k] and sig[fr, k]]
        if not rows:
            print(f"   nothing: every dead band here carried less than {a.above:.0f} dBFS")
        for k in rows:
            why = "mask closed every bin" if not saleable[fr, k] else "lost the auction"
            print(f"  {k:4d}  {hz[k] / 1e3:6.2f}  {level[fr, k]:8.1f}  {mask[fr, k]:9.1f}"
                  f"  {bool(saleable[fr, k])!s:9s} {gap[fr, k]:8.1f}  {why}")
        print("   own dBFS is the band's loudest bin, which is what its price is; its mask is that"
              "\nbin's own threshold, and short by is how far under the frame's floor the band sat.")

    print("\nmask across the band axis, frame "
          f"{min(a.frame, nfr - 1)}. slope is dB per ERB, so a per-octave error shows up")
    print("as a number that is not what the masker's own constants say:")
    print("  band    kHz     ERBs   mean thr   slope dB/ERB")
    z = 21.4 * np.log10(1.0 + 0.006 * hz)
    prev = None
    fr = min(a.frame, nfr - 1)
    for k in range(nb):
        m = float(thr3[fr, k].mean())
        slope = "        -" if prev is None else f"{(m - prev) / max(z[k] - z[k - 1], 1e-9):9.2f}"
        print(f"  {k:4d}  {hz[k] / 1e3:6.2f}  {z[k]:6.2f}  {m:9.1f}   {slope}")
        prev = m


if __name__ == "__main__":
    main()
