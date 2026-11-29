"""
Which field puts a dead band over its own mask, and at which band width.

`fill_audit.py` says the shipped shape arm puts 0 bins over the mask at 10 kbit/s. `_fill_verify.py`
says 17%. Both are reading real files, so one of them is holding an assumption the other is not.
The axes they differ on are the two this probe varies deliberately, because everything the README is
going to say about the filler's legality depends on which one matters:

    domain   fill_audit encodes a MONO downmix; the audit here reads the mid channel of the stereo
             file, which is the signal a stereo file's channel 0 payload actually codes.
    width    fill_audit pins --band-width 32. The encoder's auto rule picks 64 at this rate, so
             every one of its "0 bins over" numbers is about a geometry the default file does not
             have: half as many bands, twice as many bins in each, and a band's cap is the minimum
             threshold over its bins, so widening a band moves the cap.

Levels are taken nominally, the way the decoder writes them: `_write_run_levels` for the flat word
(one level and one straight slope across a whole run of dead bands), then `_write_shape_levels` over
it (a level per block, where code 0 means the run word stands). Nominal is the right domain here:
`fill_noise` is unit RMS per band, so the realised band power IS the written level, and the two
audits have no reason to disagree about a number - only about which bands they looked at.

Usage:  python _cap_local.py SRC RATE [--band-width W]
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
import rsc3_stream as st

EPS = 1e-9

src = sys.argv[1] if len(sys.argv) > 1 else "cam15.wav"
rate = sys.argv[2] if len(sys.argv) > 2 else "10"
extra = (["--band-width", sys.argv[sys.argv.index("--band-width") + 1]]
         if "--band-width" in sys.argv else [])

tmp = "_cap_local.rsc3"
cmd = [PY, "-u", "-B", os.path.join(".", "rsc3_encode.py"), os.path.join(LAB, src),
       "-o", tmp, "--bitrate", str(rate), *extra]
p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
if p.returncode:
    print((p.stdout + p.stderr)[-1500:])
    sys.exit(1)
print("  " + [t for t in p.stdout.splitlines() if "bands" in t][0].strip())

with open(tmp, "rb") as f:
    blob = f.read()
h = st.unpack_header(blob)
width, n2, sr = h["width"], h["n2"], h["sr"]
nc = n2 // 2
nb = st.band_grid(nc, width)
nfr = st.frame_count(h["n_samples"], n2)
flags = h["flags"]
fill, shape = bool(flags & st.FILL_FLAG), bool(flags & st.SHAPE_FLAG)
ms = bool(flags & st.MS_FLAG)
sblock = st.shape_block(flags)
reg = st.shape_reg(sr, n2, width) if shape else None

# Channel 0's payload, with the mask if it carries one. The payload is the mid band, so this walk
# takes the mask per frame exactly as the decoder does and keeps level and threshold in one domain.
blobs, off = [], h["body_off"]
for L in h["lens"]:
    blobs.append(blob[off:off + L])
    off += L
r = st.Reader(blobs[0])
pe = np.zeros(nb, np.int64)
pb = np.zeros(nb, np.int64)
FR, masks = [], []
for f in range(nfr):
    if ms:
        masks.append(st.read_ms(r, nb))
    got = st.read_frame(r, pe, pb, width, fill=fill, shape=shape, reg=reg, sr=sr, n2=n2,
                        sblock=sblock)
    if shape:
        e, b, m, lv, wd = got
    else:
        e, b, m, lv = got
        wd = np.zeros(nb, np.int64)
    FR.append((b, lv, np.asarray(wd, np.int64)))
    pe, pb = e, b

# The original, in the domain the payload codes: both channels analysed, then rotated by the mask
# that is inside the file, the way the encoder had it.
wf = wave.open(os.path.join(LAB, src), "rb")
ch, sr0 = wf.getnchannels(), wf.getframerate()
raw = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
wf.close()
x = raw.reshape(-1, ch) if ch > 1 else raw[:, None]
As = [r3.amplitude(r3.analyse(x[:, c], n2)[0], n2) for c in range(x.shape[1])]
Am = (st.ms_rotate(As[0], As[1], np.array(masks, np.uint8), width)[0] if ms else As[0])[:nfr]
thr = r3.threshold_dbfs(20.0 * np.log10(np.maximum(np.abs(Am), 1e-30)), sr, nc,
                        psycho=True)[:nfr].reshape(nfr, nb, width)
hz = (np.arange(nc) * (sr / n2)).reshape(nb, width).mean(axis=1)

GROUPS = ((0, 2e3), (2e3, 5e3), (5e3, 10e3), (10e3, 14e3), (14e3, 20e3), (20e3, 24e3))
GROUPS = ((0, 2e3), (2e3, 5e3), (5e3, 10e3), (10e3, 14e3), (14e3, 20e3), (20e3, 24e3))
made = {k: 0 for k in ("flat", "shape")}
over = dict(made)
worst = {k: 0.0 for k in ("flat", "shape")}
gap = {k: [] for k in ("flat", "shape")}
# Each band's own ceiling, the same formula the allocator's cap uses: its level, and no higher than
# the quietest bin in it can hide. Everything below asks "how far did what the stream plays sit
# above THIS band's own ceiling, and does the block it shares explain the gap".
CAP = np.maximum(thr.min(axis=2), st.FILL_FLOOR)
STEP = -st.FILL_FLOOR / ((1 << st.FILL_BITS) - 1)     # one word is 1.873 dB
exc_b, spread_b = [], []
reg_over = {k: np.zeros(len(GROUPS), np.int64) for k in ("flat", "shape")}
# A fresh array, not dict(reg_over): copying a dict of numpy arrays copies the REFERENCES, so the
# over column and the filled column were the same object and every region printed "over == filled".
# The tell was that the region totals came out bigger than the row total above them.
reg_made = {k: np.zeros(len(GROUPS), np.int64) for k in ("flat", "shape")}
BI = np.repeat(np.arange(len(hz)), width)        # which band each bin of a row belongs to
for f in range(nfr):
    b, lvs, wd = FR[f]
    flat = np.full(nb, np.nan)
    if lvs:
        st._write_run_levels(flat, st.dead_runs(b), lvs)
    allv = flat.copy()
    st._write_shape_levels(allv, wd)
    own = thr[f].reshape(-1)
    # Attribution for the shape field: the word is a per-BLOCK power mean, the cap is per-BAND, so a
    # quiet band inside a block with a loud neighbour plays at the block's level. Group the shape
    # region the same way shape_expand does and record, for every shape-lit band, how far the level
    # it actually plays sits above its own cap, and how much louder the loudest band in its block is
    # allowed to be. If the overshoot tracks the spread inside the block, the mechanism is the
    # averaging, not a broken cap.
    if (wd > 0).any():
        for r_ in st.dead_runs(b):
            sel = r_[reg[r_]]
            if sel.size == 0:
                continue
            blk = np.arange(sel.size) // sblock
            lv_own = allv[sel]
            cap_own = CAP[f][sel]
            hot = np.full(sel.size, -1e18)
            for k in np.unique(blk):
                m_ = blk == k
                hot[m_] = cap_own[m_].max()
            on = wd[sel] > 0
            if on.any():
                # cap_own and hot are already in `sel` order, so they take the `on` mask directly.
                # Indexing them with sel again is a silent wrong answer, not an error.
                exc_b.append(lv_own[on] - cap_own[on])
                spread_b.append(hot[on] - cap_own[on])
    for key, sel in (("shape", wd > 0), ("flat", ~np.isnan(flat) & ~(wd > 0))):
        if not sel.any():
            continue
        lvl = np.where(np.isnan(allv), -200.0, allv)
        m = np.repeat(sel, width)                      # bins belonging to bands this field wrote
        exc = (np.repeat(lvl, width) - own)[m]
        bad = exc > EPS
        made[key] += int(m.sum())
        over[key] += int(bad.sum())
        gap[key].append(exc)
        if bad.any():
            worst[key] = max(worst[key], float(exc[bad].max()))
        # Region split on the ALREADY masked excess. Masking a second time against a fresh boolean
        # of the same length is how the first version of this printed "over == filled" in every
        # region, which is the kind of wrong that only shows up when you add the two columns.
        hzb = hz[BI[m]]
        for i, (lo, hi) in enumerate(GROUPS):
            rm = (hzb >= lo) & (hzb < hi)
            reg_made[key][i] += int(rm.sum())
            reg_over[key][i] += int((exc[rm] > EPS).sum())

print(f"\n{os.path.basename(src)}  {rate} kbit/s  {width}-bin bands  {nb} bands  "
      f"{'mid' if ms else 'single'} domain   shape words span {sblock} bands")
print(f"  {'field':6s} {'bins filled':>12} {'over mask':>12} {'share':>7} {'worst':>8}   "
      f"{'p50':>7} {'p90':>7} {'p99':>7}")
for key in ("flat", "shape"):
    g = np.concatenate(gap[key]) if gap[key] else np.array([0.0])
    print(f"  {key:6s} {made[key]:12,} {over[key]:12,} "
          f"{100.0 * over[key] / max(made[key], 1):6.2f}% {worst[key]:8.1f}   "
          f"{np.median(g):7.1f} {np.percentile(g, 90):7.1f} {np.percentile(g, 99):7.1f}")
for key in ("flat", "shape"):
    print(f"  {key:6s} over/filled by region  " + "  ".join(
        f"{a / 1e3:.0f}-{b2 / 1e3:.0f}k {int(n):,}/{int(t):,}"
        for (a, b2), n, t in zip(GROUPS, reg_over[key], reg_made[key])))
if exc_b:
    e = np.concatenate(exc_b)
    sp = np.concatenate(spread_b)
    # One word is the rounding the encoder admits to; anything above cap beyond the block's own
    # spread has to come from somewhere else, and that remainder is the part this probe cannot
    # attribute to the averaging.
    res = e - (sp + STEP / 2.0)
    print(f"\n  shape-lit bands: {e.size:,}   over their OWN cap: {int((e > 0).sum()):,} "
          f"({100.0 * (e > 0).mean():.1f}%)   worst +{e.max():.1f} dB")
    print(f"    within-block cap spread on those bands: median {np.median(sp):.1f} dB  "
          f"p90 {np.percentile(sp, 90):.1f} dB  max {sp.max():.1f} dB")
    print(f"    excess minus (spread + half a word): median {np.median(res):+.1f} dB  "
          f"p99 {np.percentile(res, 99):+.1f} dB  max {res.max():+.1f} dB   "
          f"-> {'block averaging accounts for it' if np.percentile(res, 99) < 1.0 else 'UNEXPLAINED remainder'}")
os.remove(tmp)
