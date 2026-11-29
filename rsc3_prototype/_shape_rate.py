"""
What the shape field costs, measured off files the shipped encoder writes.

The README carries a price for this field in bits per frame, and a price that came from a model of
the field rather than from a file is exactly the kind of number that goes stale without moving: the
region it prices moved from 14 kHz down to 2 kHz, the default word went 16 bands -> 4, a mask ceiling
was put under the levels, and the band width stopped being a constant. All four change the answer,
and none of them change this script's ability to run.

So nothing here is modelled. Each point is one `rsc3_encode.py` run; the geometry - block size, band
width, word span - is read back out of the header, and the bits are counted by walking the frames the
way `decode_channel` does, including the mid/side mask that sits in front of channel 0's payload. An
earlier version of this script took the block size as an argument and held its own copy of the width
rule; its 128 kbit/s rows then priced a 4096-sample block with 64-bin bands while the file that rate
actually writes is a different geometry, and nothing complained.

Usage:  python _shape_rate.py SRC RATE [RATE ...]      # RATE in kbit/s/ch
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
import rsc3_stream as st

if len(sys.argv) < 3:
    raise SystemExit(__doc__.rsplit("Usage:", 1)[-1])
src, rates = sys.argv[1], [float(v) for v in sys.argv[2:]]
path = src if os.path.isabs(src) or os.path.exists(src) else os.path.join(LAB, src)

tmp = "_shape_rate.rsc3"
for bpf in rates:
    cmd = [PY, "-u", "-B", os.path.join(".", "rsc3_encode.py"), path, "-o", tmp,
           "--bitrate", f"{bpf:.4g}"]
    p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
    if p.returncode:
        print((p.stdout + p.stderr)[-1500:])
        raise SystemExit(1)
    size = os.path.getsize(tmp)

    with open(tmp, "rb") as f:
        blob = f.read()
    h = st.unpack_header(blob)
    W, n2, sr = h["width"], h["n2"], h["sr"]
    nc = n2 // 2
    nb = st.band_grid(nc, W)
    nfr = st.frame_count(h["n_samples"], n2)
    flags = h["flags"]
    fill, shape, ms = (bool(flags & st.FILL_FLAG), bool(flags & st.SHAPE_FLAG),
                       bool(flags & st.MS_FLAG))
    sblock = st.shape_block(flags)
    if not shape:
        print(f"{bpf:6.1f} kbit/s: this file carries no shape field")
        continue
    reg = st.shape_reg(sr, n2, W)

    blobs, off = [], h["body_off"]
    for L in h["lens"]:
        blobs.append(blob[off:off + L])
        off += L
    n_chan = len(h["lens"])
    r = st.Reader(blobs[0])
    pe = np.zeros(nb, np.int64)
    pb = np.zeros(nb, np.int64)
    cost, lit = np.zeros(nfr, np.int64), np.zeros(nfr, np.int64)
    for f in range(nfr):
        if ms:
            st.read_ms(r, nb)
        # The shape field is the last thing in a frame, so its price is the difference between
        # reading the frame twice from the same bit offset - once told there is no shape field, once
        # told how wide a word it carries. `tell` gives the absolute offset and (i, acc, n) is the
        # whole reader state, so the second read starts at exactly the bit the first one started at.
        # This is the decoder's own arithmetic, not a formula for what the field ought to cost.
        snap = (r.i, r.acc, r.n)
        # Same guard for the predictors: if read_frame folds the frame into pe/pb in place, the
        # second read would predict from the first read's result and pull the wrong number of bits.
        pe0, pb0 = pe.copy(), pb.copy()
        e, b, _, _ = st.read_frame(r, pe0, pb0, W, fill=fill, shape=False, reg=reg, sr=sr, n2=n2)
        p1 = r.tell()
        r.i, r.acc, r.n = snap
        _, _, _, _, wd = st.read_frame(r, pe.copy(), pb.copy(), W, fill=fill, shape=True, reg=reg,
                                       sr=sr, n2=n2, sblock=sblock)
        cost[f] = r.tell() - p1
        lit[f] = int((np.asarray(wd) > 0).sum())
        # Carry the predictors forward, or every frame after the first is read with frame 0's
        # context and the walk desyncs into nonsense without raising.
        pe, pb = e, b
    per_frame = r.tell() / nfr
    # Two integrity checks on the walk, because a desync here would print a confident wrong price
    # rather than an error: it must land on the last bit of the payload, and its average must agree
    # with the field accounting the encoder printed for the same file.
    endbit, avail = r.tell(), len(blobs[0]) * 8
    enc_shape = next((ln.strip() for ln in p.stdout.splitlines() if " shape " in ln), "")
    print(f"   [walk ended at bit {endbit} of {avail}   "
          f"{'OK' if abs(endbit - avail) <= 7 else 'DESYNC - these numbers are garbage'}]"
          f"   encoder's own accounting: {enc_shape or 'not printed'}")
    n_s = h["n_samples"]
    print(f"{os.path.basename(src):12s} {bpf:6.1f} kbit/s target  ->  "
          f"{size * 8 / (n_s / sr) / 1000.0 / n_chan:6.2f} kbit/s/ch   "
          f"block {n2}   {W}-bin bands   {nb} bands   word {sblock} bands   {nfr} frames")
    print(f"   shape field {cost.mean():6.2f} b/f   "
          f"{100.0 * cost.mean() / per_frame:5.1f}% of ch0's {per_frame:.0f} b/f   "
          f"p50 {int(np.median(cost)):3d}   p90 {int(np.percentile(cost, 90)):3d}   "
          f"max {int(cost.max()):4d}   cheapest {int(cost.min()):3d}")
    print(f"   lit bands/frame {lit.mean():5.1f}   frames paying nothing "
          f"{int((cost == 0).sum())}/{nfr}")
os.remove(tmp)
