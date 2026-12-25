"""
Decode is the side that ships, so it is the side that has to be fast.

The encoder is allowed to be slow: nobody runs it on a user's machine. The decoder runs inside
Roblox, per frame, and nothing measured so far says what it costs. This does, on a real file, split
into the parts that would have to be ported to Luau, because the answer decides which conversation
to have next:

  read_frame    - per-field bit extraction; becomes Luau bit-twiddling, and it is the part whose
                  shape changed when side info stopped being dense, and again when a pyramid field
                  started deriving its pulse counts instead of sending them;
  reconstruct   - mantissa x step, or a pyramid shape x gain, per band, which the decoder cannot
                  skip;
  synthesise    - the MDCT and overlap-add, already proved exact by transform_check.py.

If read_frame dominates, the port is cheap and mostly arithmetic. If synthesise dominates, the port
is a transform port and that is a different, larger conversation.

What gets timed is a payload that exists on disk, and every field it reads comes off that file's own
header. Both halves of that sentence are the fix: this probe used to build its payload in memory and
read it back with the field list it remembered, and once the frame grew the fill, the shape and the
pyramid it was reading a frame it had not written - the loop desynced on the first band and every
number it printed after that was the speed of a desync. A timing harness has to be told nothing, the
same as the decoder it is measuring.

  python _decode_speed.py                       # every payload in .perf_cache
  python _decode_speed.py .perf_cache/new_b24pvq.rsc3
"""
import glob
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rsc3_codec as r3
import rsc3_stream as st

REPS = 3


def one(path):
    with open(path, "rb") as f:
        blob = f.read()
    h = st.unpack_header(blob)
    n2, width, sr = h["n2"], h["width"], h["sr"]
    nfr = st.frame_count(h["n_samples"], n2)
    flags = h["flags"]
    fill = bool(flags & st.FILL_FLAG)
    shape = bool(flags & st.SHAPE_FLAG)
    fold = bool(flags & st.FOLD_FLAG)
    pvq = bool(flags & st.PVQ_FLAG)
    compact = pvq and bool(flags & st.PVQ_COMPACT_FLAG)
    ms = bool(flags & st.MS_FLAG)
    sblock = st.shape_block(flags)
    n_coef = n2 // 2
    nb = st.band_grid(n_coef, width)
    reg = st.shape_reg(sr, n2, width) if shape else None

    read = recon = synth = 0.0
    audio = h["n_samples"] / sr * h["nch"]
    for ci, L in enumerate(h["lens"]):
        payload = blob[h["body_off"]:h["body_off"] + L]
        h["body_off"] += L
        best = None
        for _ in range(REPS):
            # stage 1: the grammar. Everything about which fields exist came from the header above,
            # and the mid/side mask is part of a frame on channel 0 only, exactly as the writer put
            # it, so a probe that skipped it would be timing a shorter frame than the decoder reads.
            t0 = time.perf_counter()
            r = st.Reader(payload)
            pe = np.zeros(nb, np.int64)
            pb = np.zeros(nb, np.int64)
            frames = []
            for _ in range(nfr):
                mask = st.read_ms(r, nb) if ms and ci == 0 else None
                got = st.read_frame(r, pe, pb, width, fill=fill, shape=shape, reg=reg, pvq=pvq,
                                    sr=sr, n2=n2, sblock=sblock, pvq_compact=compact)
                frames.append(got + (mask,))
                pe, pb = got[0], got[1]
            t_read = time.perf_counter() - t0

            # stage 2: the reconstruction the decoder owes - mantissa times step, or shape times
            # gain, and the dead bands coming back as the shaped noise rather than silence.
            t0 = time.perf_counter()
            X = np.zeros((nfr, n_coef))
            for f in range(nfr):
                E, b, mant, codes, words, pulses, _mask = frames[f]
                X[f] = st.reconstruct_bands(E, b, mant, codes, f, width, shape=words,
                                           pulses=pulses, fold=fold).reshape(-1)
            t_recon = time.perf_counter() - t0

            # stage 3: synthesis, the part that is already exact
            t0 = time.perf_counter()
            y = r3.synthesise(X * (n2 / 4.0), n2, h["n_samples"])
            t_synth = time.perf_counter() - t0

            if best is None or t_read + t_recon + t_synth < sum(best):
                best = (t_read, t_recon, t_synth)
            assert float(np.sqrt(np.mean(X ** 2))) > 1e-6, (
                f"{os.path.basename(path)}: the read produced silence, which means this probe and "
                f"the file disagree about the grammar - fix the probe before believing its times")
        read += best[0]
        recon += best[1]
        synth += best[2]

    total = read + recon + synth
    print(f"\n{os.path.relpath(path, HERE)}   {sum(h['lens']):,} B payload   {nfr} frames   "
          f"{n2} block   {width} bins/band   {h['nch']}ch   budget {h['budget']} b/f"
          + ("   pvq" if pvq else "")
          + (" compact" if compact else ""))
    for name, t in (("read_frame", read), ("reconstruct", recon), ("synthesise", synth)):
        print(f"  {name:12s} {t:7.3f} s  {t / nfr * 1e3:6.3f} ms/frame   "
              f"{t / max(total, 1e-9) * 100:3.0f}%")
    print(f"  {'total':12s} {total:7.3f} s   {audio / max(total, 1e-9):5.1f}x realtime   "
          f"{total / audio * 1000:.2f} ms per audio-second/ch")


def main():
    files = sys.argv[1:] or sorted(glob.glob(os.path.join(HERE, ".perf_cache", "*.rsc3")))
    if not files:
        raise SystemExit("no payload to time. Run perf_check.py first - it leaves its six files in "
                         ".perf_cache - or name one on the command line.")
    print(f"decode cost, {len(files)} payload(s), best of {REPS} passes")
    for p in files:
        one(p if os.path.isabs(p) else os.path.join(HERE, p))


if __name__ == "__main__":
    main()
