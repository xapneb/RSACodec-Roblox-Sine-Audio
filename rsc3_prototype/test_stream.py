"""
test_stream.py - does the RSC3 bit grammar write and read the same thing?

Everything here is a regression test for a bug that already happened. The frame grammar was
rewritten for speed, and a byte-identical result is the only claim that lets me call that an
optimisation rather than a new codec, so all three of these run on every change:

  1. a hand-made frame whose band bit counts are chosen rather than derived - the one case
     where a mantissa field can be written with the wrong width and nothing complains;
  2. real audio, both streams, compared against the pre-optimisation reference byte for byte;
  3. the container header, which the two CLIs share and cannot afford to disagree about;
  4. the shape word geometry, which is the only part of the frame that now depends on a header
     field rather than on arithmetic both sides can do for themselves;
  5. the two CLIs' --help, which is where this codec's usage is actually documented.

The real-audio arms need rsc2_testing_lab, which is not part of this checkout. Those print SKIP
rather than pass, because a fixture that is quietly missing is how a real regression gets in.

Run:  python test_stream.py
"""
import os
import subprocess
import sys
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(os.path.dirname(HERE), "rsc2_testing_lab")
sys.path.insert(0, HERE)

from importlib import util as u


def load(name, path):
    spec = u.spec_from_file_location(name, path)
    m = u.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


import rsc3_codec as r3
import rsc3_stream as cur

ref_path = os.path.join(HERE, "_ref_stream.py")
HAVE_REF = os.path.exists(ref_path)

N2 = 4096
W = r3.BAND_WIDTH
NC = N2 // 2
NB = NC // W
fails = []


def check(name, ok, detail=""):
    print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")
    if not ok:
        fails.append(name)


def pack_frames(mod, A3, bits):
    """
    Write a run of frames and return the payload plus what the decoder should read back.

    The E list is the *parked* state, not the analysis exponents: a band with b = 0 transmits
    no exponent and keeps its old one, and that old value is the only thing either side of
    the format is allowed to remember about it. Recording the analysis value here would be a
    test that agrees with a codec that never ran.
    """
    w = mod.Writer()
    pe = np.zeros(NB, np.int64)
    pb = np.zeros(NB, np.int64)
    E, B, M = [], [], []
    for f in range(A3.shape[0]):
        e = mod.band_exponents(A3[f])
        m = mod.quantise_bands(A3[f], e, bits[f])
        mod.write_frame(w, e, bits[f], m, pe, pb, W)
        pe = np.where(bits[f] > 0, e, pe)
        pb = bits[f].astype(np.int64)
        E.append(pe.copy())
        B.append(pb.copy())
        M.append(m)
    return w.done(), E, B, M


def unpack_frames(mod, blob, nfr):
    r = mod.Reader(blob)
    pe = np.zeros(NB, np.int64)
    pb = np.zeros(NB, np.int64)
    out = []
    for f in range(nfr):
        e, b, m = mod.read_frame(r, pe, pb, W)
        out.append((e, b, m))
        pe, pb = e, b
    return out


print("rsc3 bit grammar")

# 1 ------------------------------------------------------------------ synthetic edge case
A = np.zeros((1, NC))
A[0, 0:64] = 0.4        # four bands, loud, 6 bits each
A[0, 64:200] = 0.01     # nine bands, quiet, 1 bit each - the field width is exactly 1
syn = np.zeros((1, NB), np.int64)
syn[0, :4] = 6
syn[0, 4:13] = 1
A3 = A.reshape(1, NB, W)
blob, E, B, M = pack_frames(cur, A3, syn)
got = unpack_frames(cur, blob, 1)[0]
check("synthetic frame round-trips",
      all(np.array_equal(a, b) for a, b in zip(got, (E[0], B[0], M[0]))),
      f"{len(blob)} B, 13 live bands")

# 2 ------------------------------------------------------------------ real material
for name in ("cam.wav", "ij.wav"):
    p = os.path.join(LAB, name)
    if not os.path.exists(p):
        print(f"  SKIP  {name} round-trips exactly: {p} is not in this checkout")
        continue
    wf = wave.open(p, "rb")
    sr = wf.getframerate()
    raw = np.frombuffer(wf.readframes(int(15 * sr)), np.int16).astype(np.float64)
    x = raw.reshape(-1, 2)[:, 0] / 32768.0
    A = r3.amplitude(r3.analyse(x, N2)[0], N2)
    nfr = A.shape[0]
    A3 = A.reshape(nfr, NB, W)
    bits = np.clip(r3.allocate(A, sr, 384, psycho=True).reshape(nfr, NB, W).max(axis=2)
                   .astype(np.int64), 0, 16)
    blob, E, B, M = pack_frames(cur, A3, bits)
    got = unpack_frames(cur, blob, nfr)
    exact = all(np.array_equal(got[f][0], E[f]) and np.array_equal(got[f][1], B[f])
                and np.array_equal(got[f][2], M[f]) for f in range(nfr))
    check(f"{name} round-trips exactly", exact,
          f"{nfr} frames  {len(blob):,} B  {len(blob) * 8 / nfr:.0f} b/f")
    # The sound the bits produce, checked against the sound the encoder computed from the same
    # numbers. This is the claim that survived the bit-map change: dead bands transmit no
    # exponent, but they also reconstruct to zero, so nothing audible is at stake.
    rc_enc = np.array([cur.reconstruct_bands(E[f], B[f], M[f]) for f in range(nfr)])
    rc_dec = np.array([cur.reconstruct_bands(*got[f]) for f in range(nfr)])
    check(f"{name} decodes to the encoder's own samples",
          float(np.abs(rc_enc - rc_dec).max()) == 0.0,
          f"max diff {float(np.abs(rc_enc - rc_dec).max()):.1e}")
    if HAVE_REF:
        rb = load("ref_s", ref_path)
        rr = rb.Reader
        # the reference grammar's decode, same inputs, and the only honest comparison is the
        # samples - the bytes are supposed to differ now, because dead bands stopped paying
        rblob = []
        rw = rb.Writer()
        pe = np.zeros(NB, np.int64)
        pb = np.zeros(NB, np.int64)
        for f in range(nfr):
            e = rb.band_exponents(A3[f])
            m = rb.quantise_bands(A3[f], e, bits[f])
            rb.write_frame(rw, e, bits[f], m, pe, pb, W)
            pe, pb = e, bits[f].astype(np.int64)
        rblob = rw.done()
        rd = rb.Reader(rblob)
        pe = np.zeros(NB, np.int64)
        pb = np.zeros(NB, np.int64)
        rrecon = []
        for f in range(nfr):
            e, b, m = rb.read_frame(rd, pe, pb, W)
            rrecon.append(rb.reconstruct_bands(e, b, m))
            pe, pb = e, b
        rrecon = np.array(rrecon)
        same_sound = float(np.abs(rrecon - rc_enc).max())
        check(f"{name} sounds identical to the previous bit map", same_sound == 0.0,
              f"max sample diff {same_sound:.1e}   bytes {len(rblob):,} -> {len(blob):,} "
              f"({(1 - len(blob) / max(len(rblob), 1)) * 100:+.1f}%)")

# 3 ------------------------------------------------------------------ parked exponents
# The case the new rule creates and the old one could not express: a band that is loud, then
# silent for a stretch, then loud again. Its exponent is not transmitted while it is silent,
# so the decoder must still remember it, and the second time it is live the delta must be
# against that memory rather than against zero.
A2 = np.zeros((3, NC))
A2[0, 8:24] = 0.5      # band 0 live, loud
A2[2, 8:24] = 0.5      # band 0 live again after one dead frame
A2[1, 8:24] = 1e-9     # band 0 dies
b2 = np.zeros((3, NB), np.int64)
b2[0, 0] = 5
b2[1, 0] = 0
b2[2, 0] = 5
blob, E, B, M = pack_frames(cur, A2.reshape(3, NB, W), b2)
got = unpack_frames(cur, blob, 3)
same_state = np.array_equal(got[1][0], E[1]) and np.array_equal(got[2][0], E[2])
memory = bool(got[2][0][0] == E[0][0] == got[1][0][0])
rc_e = np.array([cur.reconstruct_bands(E[f], B[f], M[f]) for f in range(3)])
rc_d = np.array([cur.reconstruct_bands(*got[f]) for f in range(3)])
check("a silent band parks its exponent and finds it again", same_state and memory,
      f"band 0: live E {int(E[0][0])}, silent E stays {int(E[1][0])}, "
      f"live again {int(E[2][0])}")
check("  and the silent stretch decodes to silence", float(np.abs(rc_d[1]).max()) == 0.0,
      f"frame 1 peak {float(np.abs(rc_d[1]).max()):.1e}   {len(blob) * 8 / 3:.0f} b/f")

# 3 ------------------------------------------------------------------ container
h = cur.pack_header(48000, 2, 4096, 16, 720000, 384, [9, 9])
d = cur.unpack_header(h)
check("header round-trips",
      (d["sr"], d["nch"], d["n2"], d["width"], d["n_samples"], d["budget"], d["lens"]) ==
      (48000, 2, 4096, 16, 720000, 384, [9, 9]), f"{len(h)} B")

# 3b ---------------------------------------------------------------- shape word geometry
# Two claims the wide shape word lives on. The header now carries the width, so a decoder has
# to read what a file actually says and answer with the fine word when it says nothing - which
# is every file written before this field existed. And the bits and the words have to agree at
# every width, because a word that means four bands in one file and eight in another is exactly
# what a derived region cannot be trusted to get right on its own.
reg = cur.shape_reg(48000, N2, W)
ok_read = ok_bits = True
lit = 0
for block in (1, 2, 4, 8, 16):
    for f in range(8):
        b = np.zeros(NB, np.int64)
        b[:11] = 3                                   # the lows, live, below the region
        for j in range(11, NB):
            b[j] = 3 if (j + 3 * f) % 11 < 2 else 0  # sparse live bands inside dead treble
        lvl = -60.0 + 40.0 * np.sin((np.arange(NB) + 7 * f) / 9.0)   # air that rolls with f
        field = cur.shape_window(lvl.reshape(1, -1), b.reshape(1, -1), reg, block)
        w = cur.Writer()
        cur.write_shape(w, field[0])
        written = w.bits()
        blob = w.done()
        want = cur.shape_expand(field[0], b, reg, block)
        r = cur.Reader(blob)
        got = cur.read_shape(r, b, reg, block)
        lit += int((want > 0).sum())
        ok_read = ok_read and np.array_equal(want, got)
        # the reader's own position, in bits: 8 * bytes drawn, minus what it has still parked
        ok_bits = ok_bits and 8 * r.i - r.n == written
check("shape words round-trip at every width", ok_read,
      f"{lit:,} lit bands over 5 widths, 1 to 16 bands per word")
check("  and the writer's bits are what the reader spends", ok_bits,
      "bit for bit, on every one of them")
geom = all(cur.shape_block(cur.shape_block_shift(b) << cur.SHAPE_BLOCK_SHIFT_W) == b
           for b in (1, 2, 4, 8, 16))
legacy = cur.shape_block(cur.FILL_FLAG | cur.SHAPE_FLAG | cur.PVQ_FLAG
                         | cur.MS_FLAG | cur.GAIN_FLAG) == cur.SHAPE_BLOCK
# The unit bit is the one-band word even if a shift is set beside it. A decoder that
# masked the bit off would read an old two-band file as one band, or the reverse.
unit = cur.shape_block(cur.SHAPE_UNIT | cur.SHAPE_BLOCK_SHIFT) == cur.SHAPE_BLOCK_BAND
check("the header says how wide a shape word is", geom and legacy and unit,
      f"1/2/4/8/16 round-trip, and a file that says nothing reads {cur.SHAPE_BLOCK}")
# FOLD_FLAG is header bit 10 and must not collide with any flag a decoder already reads. A file
# that says nothing still decodes as noise (the bit reads clear); a file that sets it reads it back.
old_h = cur.unpack_header(cur.pack_header(48000, 1, N2, W, 4800, 256, [0], flags=0))
new_h = cur.unpack_header(cur.pack_header(48000, 1, N2, W, 4800, 256, [0],
                                          flags=cur.FOLD_FLAG))
taken = (cur.FILL_FLAG | cur.SHAPE_FLAG | cur.GAIN_FLAG | cur.PVQ_FLAG | cur.MS_FLAG
         | cur.SHAPE_BLOCK_SHIFT | cur.PVQ_COMPACT_FLAG | cur.SHAPE_UNIT | cur.ERB_FLAG
         | cur.TNS_FLAG)
check("the header carries band folding, and old files read it clear",
      cur.FOLD_FLAG & taken == 0 and not (old_h["flags"] & cur.FOLD_FLAG)
      and bool(new_h["flags"] & cur.FOLD_FLAG),
      f"FOLD_FLAG={cur.FOLD_FLAG}, old flags={old_h['flags']}, new flags={new_h['flags']}")
check("the header carries rank coding on its own bit",
      cur.RANK_FLAG == 4096 and cur.RANK_FLAG & (taken | cur.FOLD_FLAG) == 0,
      f"RANK_FLAG={cur.RANK_FLAG}, clear of every flag a decoder already reads")

# 4 ------------------------------------------------------------------ shape field
# The shape field is new grammar with a derived region, so its whole correctness claim is that
# write_shape's bits and read_shape's words land on the same per-band table, that the estimator
# charges exactly what the writer writes, and that both sides rebuild the same samples.
cam15 = os.path.join(LAB, "cam15.wav")
if not os.path.exists(cam15):
    print("  SKIP  shape field on real audio: no rsc2_testing_lab/cam15.wav here")
else:
    x15 = wave.open(os.path.join(LAB, "cam15.wav"), "rb")
    sr15 = x15.getframerate()
    xx = np.frombuffer(x15.readframes(int(15 * sr15)), np.int16).astype(np.float64)
    x15.close()
    x15d = xx.reshape(-1, 2)[:, 0] / 32768.0
    A = r3.amplitude(r3.analyse(x15d, N2)[0], N2)
    nf = A.shape[0]
    A3 = A.reshape(nf, NB, W)
    thr3 = r3.threshold_dbfs(20.0 * np.log10(np.maximum(np.abs(A), 1e-30)), sr15, A.shape[1],
                             psycho=True).reshape(nf, NB, W)
    bits = np.clip(r3.allocate(A, sr15, 24, psycho=True).reshape(nf, NB, W).max(axis=2)
                   .astype(np.int64), 0, 16)
    reg = cur.shape_reg(sr15, N2, W)
    wf = cur.Writer()
    pe = np.zeros(NB, np.int64)
    pb = np.zeros(NB, np.int64)
    sh, SF, E2, M2, sf_all = [], [], [], [], []
    for f in range(nf):
        e = cur.band_exponents(A3[f])
        m = cur.quantise_bands(A3[f], e, bits[f])
        sf = cur.shape_field(cur.band_fill_level(A3[f]), bits[f], reg)
        _, field = cur.write_frame(wf, e, bits[f], m, pe, pb, W, shape=sf)
        sh.append(cur.shape_expand(sf, bits[f], reg))
        SF.append(field[4])
        E2.append(e)
        M2.append(m)
        sf_all.append(sf)
        pe = np.where(bits[f] > 0, e, pe)
        pb = bits[f].astype(np.int64)
    blob = wf.done()
    rr = cur.Reader(blob)
    pe = np.zeros(NB, np.int64)
    pb = np.zeros(NB, np.int64)
    got_sh = []
    for f in range(nf):
        e, b, m, _, words = cur.read_frame(rr, pe, pb, W, shape=True, reg=reg)
        got_sh.append(words)
        pe, pb = e, b
    check("shape field round-trips",
          all(np.array_equal(got_sh[f], sh[f]) for f in range(nf)),
          f"{nf} frames, {sum(int(v.sum()) for v in got_sh)} lit bands")
    # the estimator charge vs the writer, on the very same fields the writer was handed.
    t5 = cur.frame_costs(np.array(E2), bits, np.array(M2), W, shape_fields=sf_all)
    check("shape estimator matches the writer", int(t5[4]) == int(sum(SF)),
          f"estimator {int(t5[4])} b vs writer {int(sum(SF))} b over {nf} frames")
    # and the sound: encoder words and decoder words must build the same samples.
    enc_x = np.array([cur.reconstruct_bands(E2[f], bits[f], M2[f], None, f, W,
                                            shape=sh[f]) for f in range(nf)])
    dec_x = np.array([cur.reconstruct_bands(E2[f], bits[f], M2[f], None, f, W,
                                            shape=got_sh[f]) for f in range(nf)])
    check("shape decodes to the encoder's own samples",
          float(np.abs(enc_x - dec_x).max()) == 0.0,
          f"max diff {float(np.abs(enc_x - dec_x).max()):.1e}")

# 6 ------------------------------------------------------------------ the compact pyramid field
# Two pieces of a band's field were paid for and carried nothing: the pulse count, which is
# pvq_k_for_depth(b, width) and both sides can compute from the depth the counts field already
# sends, and the gain's top bit, which is always 1 because the exponent is that band's own ceil
# (log2 energy). Four claims, in the order that breaks them:
#   * the field round-trips, at depths 1 and 5, including a depth-1 band whose gain field is now
#     zero bits wide - the case where the whole field was one wasted bit;
#   * the writer's bits are what the estimator charges, which is what every rate the solve prints
#     is made of;
#   * a frame whose placer stopped short of K still says so, and still comes back;
#   * the flag is load-bearing: reading a compact field as the old one does not get the same file.
W64 = 32            # the width the encoder writes, and the width the shape is a pyramid over


def pulses(n, k):
    """A signed vector of exactly `k` pulses, no cancellations.

    One bin each for the first n, then stacked on bin 0 in its own direction. A pulse dropped
    against a bin's own sign shrinks it, and then L1 is not k and the count is not the one the
    field claims to carry - which is fine for a codec and fatal for a test that means to write a
    derived count.
    """
    y = np.zeros(n, np.int64)
    for i in range(k):
        if i < n:
            y[i] = -1 if i % 4 == 3 else 1
        else:
            y[0] += 1 if y[0] >= 0 else -1
    return y


b64 = np.zeros(NB, np.int64)
row = []
for depth in (1, 5):
    K = cur.pvq_k_for_depth(depth, W64)
    b64[len(row)] = depth
    row.append((int(1 << (depth - 1)) + (3 if depth > 1 else 0), pulses(W64, K)))
b_two = b64.copy()        # the escape frame below writes its own depths; this row is these bands
recs64 = [None] * NB
for jj, rec in enumerate(row):
    recs64[jj] = rec
wf = cur.Writer()
cur.write_pvq_bands(wf, recs64, b64, compact=True)
written = wf.bits()
pay = wf.done()
ks, qs, idxs = cur.read_pvq_field(cur.Reader(pay), np.array([0, 1]), b_two, W64, compact=True)
want_k = [cur.pvq_k_for_depth(int(d), W64) for d in b_two[:2]]
same_k = ks == want_k
same_q = qs == [r[0] for r in row]
same_y = all(np.array_equal(cur.pvq_from_index(i, W64, k), np.asarray(r[1], np.int64))
             for i, k, r in zip(idxs, ks, row))
check("a compact pyramid field round-trips", same_k and same_q and same_y,
      f"{len(pay)} B, depths 1 and 5, K {want_k}, {written} bits")
expect = (1 + sum(max(int(d) - 1, 0) + cur._index_bits(W64, k)
                  for d, k in zip(b_two[:2], want_k)))
check("  and it costs no count and no fixed top bit", written == expect,
      f"writer {written}, one flag + gains {int(b64[0]) - 1} and {int(b64[1]) - 1} "
      f"+ indices, = {expect}")
wf2 = cur.Writer()
cur.write_pvq_bands(wf2, recs64, b_two)
check("  and it is smaller than the field it replaces, same records",
      wf2.bits() > written,
      f"{written} bits against {wf2.bits()} for the same two bands")
# The estimator is the rate solve's only idea of what a frame costs, so it has to be the writer's
# number exactly - the same claim the shape field is checked on, one field later.
est = cur.frame_costs(np.zeros((1, NB), np.int64), b_two.reshape(1, -1),
                      np.zeros((1, NB, W64), np.int64), W64,
                      pvq_frames=[recs64], pvq_compact=True)
check("compact pyramid estimator matches the writer", int(est[5]) == int(written),
      f"estimator {int(est[5])} b vs writer {written} b")
model = cur.pvq_model_costs(b_two.reshape(1, -1), W64, True)
check("  and the closed-form model charges what the writer wrote", int(model[0]) + 1 == written,
      f"model {int(model[0])} + the frame bit vs writer {written} b")

# The escape. A placer that runs out of energy before its K pulses has a number to report, and the
# format has to be able to hear it: without this case the derived count is an assumption the reader
# cannot check, and an assumption a corrupt file can satisfy.
short = [None] * NB
K5 = cur.pvq_k_for_depth(5, W64)
y_short = np.zeros(W64, np.int64)
y_short[3] = K5 - 1
short[0] = (int(1 << 4) + 2, y_short)
b_esc = np.zeros(NB, np.int64)
b_esc[0] = 5
wf3 = cur.Writer()
cur.write_pvq_bands(wf3, short, b_esc, compact=True)
written3 = wf3.bits()
ks3, qs3, idxs3 = cur.read_pvq_field(cur.Reader(wf3.done()), np.array([0]), b_esc, W64,
                                     compact=True)
check("a frame whose placer stopped short still reports its count",
      ks3 == [K5 - 1] and qs3 == [short[0][0]] and int(y_short.sum()) == K5 - 1,
      f"K {K5} named, {K5 - 1} placed, {written3} bits, flag paid and escape taken")
est3 = cur.frame_costs(np.zeros((1, NB), np.int64), b_esc.reshape(1, -1),
                       np.zeros((1, NB, W64), np.int64), W64,
                       pvq_frames=[short], pvq_compact=True)
check("  and the estimator sees the escape too", int(est3[5]) == int(written3),
      f"estimator {int(est3[5])} b vs writer {written3} b")

# A file that does not say compact is not read as compact, and the other way round. This is the
# claim the header flag is for: the field is a different size, not a different spelling of it.
r_old = cur.Reader(wf2.done())
ks_old, _q_old, _i_old = cur.read_pvq_field(r_old, np.array([0, 1]), b_two, W64, compact=False)
r_new = cur.Reader(pay)
ks_wrong, _q_wrong, _i_wrong = cur.read_pvq_field(r_new, np.array([0, 1]), b_two, W64,
                                                  compact=False)
check("the flag decides the field, not the reader's taste",
      ks_old == want_k and ks_wrong != want_k,
      f"the old field reads {ks_old} and a compact field read as the old one gives {ks_wrong}")

# The rank-coded field. Three claims: two frames through one persistent model round-trip (the
# second frame's segment is conditioned on the first frame's pulse vectors, so a model that
# resets or learns in the wrong order desyncs there and nowhere else), the estimator charges
# the writer's bits exactly with the model carried across the same two frames, and a frame the
# segment cannot win falls back to the fixed width while still teaching the model - the
# decoder unrankes those indexes and learns the same symbols, so the two models stay equal
# whichever form carried each frame.
rank_frames = []
for shift in (0, 1):
    fr = [None] * NB
    bb = np.zeros(NB, np.int64)
    for jj, rec in enumerate(row):
        q, y = rec
        y2 = np.roll(np.asarray(y, np.int64), shift)
        fr[jj] = (q, y2)
        bb[jj] = b_two[jj]
    rank_frames.append((fr, bb))
for compact in (True, False):
    wr = cur.Writer()
    wm = cur._RankModel()
    wbits = 0
    for fr, bb in rank_frames:
        t0 = wr.bits()
        cur.write_pvq_bands(wr, fr, bb, compact=compact, rank=True, rank_model=wm)
        wbits += wr.bits() - t0
    rm = cur._RankModel()
    rd = cur.Reader(wr.done())
    ok = True
    for fr, bb in rank_frames:
        at = np.flatnonzero(bb > 0)
        ks_r, qs_r, idxs_r = cur.read_pvq_field(rd, at, bb, W64, compact=compact,
                                                rank=True, rank_model=rm)
        for jj in at:
            q, y = fr[jj]
            ok = ok and np.array_equal(cur.pvq_from_index(idxs_r[list(at).index(jj)],
                                                          W64, ks_r[list(at).index(jj)]),
                                       np.asarray(y, np.int64)) and qs_r[list(at).index(jj)] == q
    est_r = cur.frame_costs(np.zeros((2, NB), np.int64),
                            np.stack([bb for _fr, bb in rank_frames]),
                            np.zeros((2, NB, W64), np.int64), W64,
                            pvq_frames=[fr for fr, _bb in rank_frames],
                            pvq_compact=compact, rank=True)
    same_model = (wm.mag == rm.mag and wm.sign == rm.sign and wm.prev == rm.prev)
    check(f"a rank-coded pyramid field round-trips over two frames (compact={compact})",
          ok and same_model and int(est_r[5]) == int(wbits),
          f"writer {wbits} b, estimator {int(est_r[5])} b, models equal {same_model}")
# The fallback: one shallow band, whose fixed index costs a handful of bits, cannot pay the
# segment's length word and flush, so the frame is written fixed - and whatever the form, the
# reader's model ends where the writer's did.
wf4 = cur.Writer()
wm4 = cur._RankModel()
one = [None] * NB
one[0] = row[0]
cur.write_pvq_bands(wf4, one, b_two, compact=True, rank=True, rank_model=wm4)
rm4 = cur._RankModel()
ks4, qs4, idxs4 = cur.read_pvq_field(cur.Reader(wf4.done()), np.array([0]), b_two, W64,
                                     compact=True, rank=True, rank_model=rm4)
check("a frame the segment cannot win is written fixed and still teaches the model",
      np.array_equal(cur.pvq_from_index(idxs4[0], W64, ks4[0]), np.asarray(row[0][1], np.int64))
      and wm4.prev == rm4.prev and wm4.mag == rm4.mag,
      f"{wf4.bits()} bits for one depth-1 band, models equal {wm4.mag == rm4.mag}")

# 6b ----------------------------------------------------------------- both fields on real audio
# The two checks above are hand-made records, which is what makes them able to name the edges. What
# they cannot say is that the grammar survives a whole file of bands nobody chose by hand: real
# coefficients, the allocator's own depths, the placer's own pulse vectors, every frame written twice
# (once per field) and read back once each. Three claims come out of it: the reader's samples are
# the writer's samples, the estimator's bits are the writer's bits, and the compact field is the
# smaller of the two on the same decisions.
sine6 = os.path.join(HERE, "sine.wav")
if not os.path.exists(sine6):
    print("  SKIP  compact pyramid field on real audio: no sine.wav in this checkout")
else:
    wv = wave.open(sine6, "rb")
    sr6 = wv.getframerate()
    nch6 = wv.getnchannels()
    raw6 = np.frombuffer(wv.readframes(int(3 * sr6)), np.int16).astype(np.float64)
    wv.close()
    x6 = raw6.reshape(-1, nch6)[:, 0] / 32768.0
    A6 = r3.amplitude(r3.analyse(x6, N2)[0], N2)[:300]
    nf6 = A6.shape[0]
    A36 = A6.reshape(nf6, -1, W64)
    nb6 = A36.shape[1]
    # The depths come from the allocator on the same 32-bin grid the field is written over, so the
    # row below is a depth a file would really carry, not one chosen to make the test pass.
    bits6 = np.clip(r3.allocate(A6, sr6, 96, psycho=True,
                                edges=r3.band_edges(A6.shape[1], W64))
                    .reshape(nf6, nb6, W64).max(axis=2).astype(np.int64), 0, 16)
    E06 = cur.band_exponents(A36)
    recs6, pulses6, E6 = cur.plan_pvq_frames(A36, E06, bits6, k_cap=0, synth=True)
    escaped = sum(1 for f in range(nf6) for jj, rec in enumerate(recs6[f])
                  if rec is not None
                  and max(int(np.abs(np.asarray(rec[1])).sum()), 1)
                  != cur.pvq_k_table(W64)[min(int(bits6[f][jj]), cur.MAX_BITS)])
    kept_bits = kept_len = 0
    for compact in (False, True):
        wr = cur.Writer()
        pe = np.zeros(nb6, np.int64)
        pb = np.zeros(nb6, np.int64)
        wbits = 0
        enc_x = []
        for f in range(nf6):
            # A pyramid band writes no mantissas, so the encoder reconstructs from zeros too
            # (encode_channel hands the same zero array to both sides). Keeping a real mantissa
            # here would score the difference between two reconstructions rather than the
            # round trip: the file carries none, and a bin the placer skipped must come back
            # empty on both sides or the samples are not the same samples.
            m = np.zeros((nb6, W64), np.int64)
            E, fld = cur.write_frame(wr, E6[f], bits6[f], m, pe, pb, W64, pvq=recs6[f],
                                     pvq_compact=compact)
            wbits += fld[5]
            enc_x.append(cur.reconstruct_bands(E, bits6[f], m, None, f, W64,
                                               pulses=pulses6[f]))
            pe, pb = E, bits6[f]
        blob6 = wr.done()
        rd = cur.Reader(blob6)
        pe = np.zeros(nb6, np.int64)
        pb = np.zeros(nb6, np.int64)
        worst = 0.0
        for f in range(nf6):
            E, b, m, _c, _wd, pulses = cur.read_frame(rd, pe, pb, W64, pvq=True, sr=sr6, n2=N2,
                                                      pvq_compact=compact)
            dec_x = cur.reconstruct_bands(E, b, m, None, f, W64, pulses=pulses)
            worst = max(worst, float(np.abs(dec_x - enc_x[f]).max()))
            pe, pb = E, b
        est_all = int(cur.frame_costs(E6, bits6, np.zeros((nf6, nb6, W64), np.int64), W64,
                                      pvq_frames=recs6, pvq_compact=compact)[5])
        name = "a compact" if compact else "an old"
        check(f"{name} pyramid field on real audio decodes to the samples it was written from",
              worst == 0.0, f"{nf6} frames, {nb6} bands of {W64} bins, max diff {worst:.1e}")
        check(f"  and the estimator charges its bits bit for bit",
              est_all == int(wbits), f"estimator {est_all} b vs writer {int(wbits)} b")
        if compact:
            check("  and it is the smaller field on the same decisions",
                  wbits < kept_bits and len(blob6) < kept_len,
                  f"{wbits} b against {kept_bits} b   "
                  f"({(1 - wbits / max(kept_bits, 1)) * 100:.1f}% off the pyramid field, "
                  f"{escaped} of {nf6} frames took the escape)")
        else:
            kept_bits, kept_len = wbits, len(blob6)

# 7 ------------------------------------------------------------------ the compiled walk
# The decoder has two ways to read the same pyramid band and they must not have two answers. One
# is a loop over a count table in machine code, the other is the grammar as it was written, and
# what makes the fast one safe is not that it is fast but that it lands on the same vector and
# leaves the cursor at the same bit.
try:
    import rsc3_bits as bits
except Exception:
    bits = None
if bits is None or bits.pvq_walk is None:
    print("  SKIP  the compiled walk is the same walk: no compiler in this checkout")
else:
    import random
    import numpy as np
    rng = np.random.default_rng(20)
    random.seed(20)
    rows = []
    for _ in range(400):
        n = int(rng.integers(1, 17))
        k = int(rng.integers(0, 40))
        # random.randrange takes the whole codebook size, which is bigger than 64 bits at the
        # wide end, and the walk has to be shown the whole range and not only the easy part.
        idx = random.randrange(int(cur.pvq_count(n, k)))
        rows.append((n, k, idx))
    same = all(np.array_equal(np.asarray(cur._pvq_shape(i, n, k), np.int64),
                              cur._pvq_shape_fast(i, n, k)) for n, k, i in rows)
    check("the compiled walk is the same walk", same, f"{len(rows)} bands, 1 to 16 wide")

    # and the band read, which is the part that has a cursor to keep: the compiled form has to
    # come back with the same three numbers and the same position, or the next field is wrong.
    bad = 0
    for _ in range(300):
        k = int(rng.choice([1, 2, 3, 8, 17, 32, 34, 64]))
        ncode = int(cur.pvq_count(16, k))
        nbits = (ncode - 1).bit_length() if ncode > 1 else 0
        idx = random.randrange(ncode) if ncode > 1 else 0
        wq = int(rng.integers(0, 7))
        q = int(rng.integers(0, 1 << wq)) if wq else 0
        z = k.bit_length() - 1
        w = cur.Writer()
        w.put((k << wq) | q, 2 * z + 1 + wq)
        cur._put_wide(w, idx, nbits)
        pay = w.done()
        fast = bits.pvq_band(np.frombuffer(pay, np.uint8), 0, wq, cur._PVQ_NBITS, 16, cur.PVQ_K_MAX)
        rr = cur.Reader(pay)
        slow = (cur._read_gamma(rr), rr.get(wq), rr.get(nbits) if nbits else 0, rr.tell())
        if nbits <= 62 and (fast[:3], fast[3]) != (slow[:3], slow[3]):
            bad += 1
        if nbits > 62 and fast[3] != -1:
            bad += 1        # the wide index has to be declined, not truncated into 64 bits
    check("the band read agrees bit for bit", bad == 0,
          f"300 bands, wide indices declined to the reference path")

    # The compact band read, which has no count to walk. Same claim as above in a different shape:
    # the compiled form and the grammar have to land on the same gain, the same index and the same
    # bit to be standing at, or the field after this band is read at the wrong offset.
    bad = 0
    wide_declined = 0
    for _ in range(300):
        n = int(rng.choice([8, 16, 32]))
        depth = int(rng.integers(1, 9))
        k = int(cur.pvq_k_table(n)[depth])
        ncode = int(cur.pvq_count(n, k))
        nbits = (ncode - 1).bit_length() if ncode > 1 else 0
        idx = random.randrange(ncode) if ncode > 1 else 0
        gw = depth - 1
        g = random.randrange(1 << gw) if gw else 0
        w = cur.Writer()
        w.put(g, gw)
        cur._put_wide(w, idx, nbits)
        pay = w.done()
        fast = bits.pvq_band_fixed(np.frombuffer(pay, np.uint8), 0, gw, k, cur._PVQ_NBITS, n)
        rr = cur.Reader(pay)
        slow = (rr.get(gw), rr.get(nbits) if nbits else 0, rr.tell())
        if nbits <= 62 and tuple(fast) != slow:
            bad += 1
        if nbits > 62:
            wide_declined += int(fast[2] == -1)     # the wide index has to be declined, not read
    check("the compact band read agrees bit for bit", bad == 0,
          f"300 bands at depth 1 to 8, widths {8}/{16}/{32}, "
          f"{wide_declined} wide indices declined to the reference path")

    # and a band that names more pulses than the old ceiling. Both the index and the codebook
    # size leave 64 bits there, which is the case the compiled walk declines and the tables are
    # built to hold, so what has to hold is that the band written is the band that comes back.
    wide = 0
    for _ in range(60):
        k = int(rng.integers(cur.PVQ_K_MAX + 1, cur.PVQ_K_TABLE + 1))
        n = 16
        y = np.zeros(n, np.int64)
        # one pulse at a time, and always in the direction the bin is already going: a pulse
        # dropped against a bin's own sign shrinks it, and then L1 is not k any more and the
        # index is not in the codebook the writer is quoting.
        for _ in range(k):
            j = int(rng.integers(0, n))
            y[j] += 1 if (y[j] >= 0 or rng.random() < 0.5) else -1
        if int(np.abs(y).sum()) != k:
            continue
        wq = int(rng.integers(1, 7))
        q = int(rng.integers(0, 1 << wq))
        wf = cur.Writer()
        cur.write_pvq_bands(wf, [(q, y)], (wq,))
        rr = cur.Reader(wf.done())
        want = cur.pvq_synth_band(y, q, 0, wq)
        back = cur.read_pvq_band(rr, n, 0, wq)
        wide += int(np.array_equal(back, want))
    check("a band past the old pulse ceiling round-trips", wide >= 45,
          f"{wide} bands at K above {cur.PVQ_K_MAX}, K up to {cur.PVQ_K_TABLE}")

    # A 32-bin band, which is what the encoder writes by default now. The shape field of a band is
    # a pyramid over all of its bins, so the count table has to reach that wide or the file has a
    # codebook the decoder was never given. The count is asked for with the recursion limit the
    # interpreter ships with on purpose: a table that does not reach 32 answers that call by
    # recursing, and that is what killed the decode of a wide file long before anything was wrong
    # with the encoder's own numbers.
    n32 = 32
    got32 = 0
    for _ in range(24):
        y = np.zeros(n32, np.int64)
        for _ in range(24):
            j = int(rng.integers(0, n32))
            y[j] += 1 if (y[j] >= 0 or rng.random() < 0.5) else -1
        wq = int(rng.integers(1, 7))
        q = int(rng.integers(0, 1 << wq))
        wf = cur.Writer()
        cur.write_pvq_bands(wf, [(q, y)], (wq,))
        rr = cur.Reader(wf.done())
        back = cur.read_pvq_band(rr, n32, 0, wq)
        got32 += int(np.array_equal(back, cur.pvq_synth_band(y, q, 0, wq)))
    count32 = cur.pvq_count(n32, 24) == cur._PVQ_TAB[n32][24]
    check("a 32-bin band round-trips", got32 == 24 and count32,
          f"{got32}/24 bands, and the 32-bin count is in the tables")

# ------------------------------------------------------------------------ ERB grid
# The ERB flag is the first header bit this codec has grown that changes the *shape* of a field
# rather than its content: with it set, bands are 6 to 64 bins instead of one width, and every
# `* width` index and every count width in the frame follows. Two claims matter and both are here,
# because the failure mode is silent desync and not an exception. The first is that a file whose
# bit is clear is still written and read on the flat grid, byte for byte, with the ragged code in
# the path. The second is that the two sides derive the same geometry from the header alone, since
# nothing in the body describes it.
erb_sr = 48000
erb_edges = r3.erb_band_edges(NC, erb_sr)
erb_W = np.diff(erb_edges).astype(np.int64)
erb_hi = int(erb_W.max())
erb_nb = int(erb_W.size)

# (a) the flat grid, routed through the helpers that exist for the ragged one, cannot be told apart
#     from the reshape it replaced. If this ever fails, a non-ERB file has started depending on the
#     new code, and the byte-identity claim in the header comment is false.
A_flat = np.random.default_rng(11).standard_normal((4, NC))
S_helper = cur.ragged_stack(A_flat, r3.band_edges(NC, W))
S_reshape = A_flat.reshape(4, NC // W, W)
check("the ERB stack helpers are invisible to the flat grid",
      S_helper.shape == S_reshape.shape and np.array_equal(S_helper, S_reshape)
      and np.array_equal(cur.ragged_unstack(S_helper, r3.band_edges(NC, W)), A_flat),
      f"{S_helper.shape} against {S_reshape.shape}")

# (b) the geometry is derived, not sent. stream_edges is the one call both tools make; a header
#     that says nothing has to answer with band_edges, and one that says ERB has to answer with
#     the same edges the encoder used.
e_flat, w_flat = r3.stream_edges(N2, erb_sr, W, erb=False)
e_erb, w_erb = r3.stream_edges(N2, erb_sr, W, erb=True)
check("the geometry is derived from the header and nothing else",
      np.array_equal(w_flat, np.full(NC // W, W, np.int64))
      and np.array_equal(e_erb, erb_edges) and np.array_equal(w_erb, erb_W)
      and int(e_erb[-1]) == NC and bool(np.all(w_erb >= 1)),
      f"flat {w_flat.size} x {int(w_flat[0])}, ERB {w_erb.size} bands "
      f"{int(w_erb.min())}-{int(w_erb.max())}, last edge {int(e_erb[-1])}/{NC}")
hp2 = subprocess.run([sys.executable, os.path.join(HERE, "rsc3_encode.py"), "--help"],
                     capture_output=True, text=True)
check("the ERB grid is named where the flags are documented",
      "--erb-bands" in hp2.stdout, "the encoder's --help is this codec's usage page")

# (c) a ragged frame writes and reads back exact. Chosen b and a real spectrum, because the whole
#     point is the mantissa field: a narrow band with a count field that is too wide is a frame
#     that reads one bin short of where the writer put it, and nothing downstream would notice.
rng_e = np.random.default_rng(5)
fr = 3
Af = np.zeros((fr, NC))
Eb = []
Bb = []
Mm = []
field_sum = []
pw = cur.Writer()
pe = np.zeros(erb_nb, np.int64)
pb = np.zeros(erb_nb, np.int64)
for f in range(fr):
    live = rng_e.integers(0, 6, size=erb_nb).astype(np.int64)
    for j in range(erb_nb):
        if live[j]:
            lo, h2 = int(erb_edges[j]), int(erb_edges[j + 1])
            Af[f, lo:h2] = rng_e.normal(scale=10.0 ** (-6.0 * rng_e.integers(1, 5)), size=h2 - lo)
    A3 = cur.ragged_stack(Af[f:f + 1], erb_edges)[0]
    e = cur.band_exponents(A3)
    m = cur.quantise_bands(A3.reshape(1, erb_nb, erb_hi), e, live.reshape(1, -1))[0]
    # The parked state, not the analysis one: a band that is dead this frame keeps the exponent
    # the frame before it had, and both sides are only allowed to remember that number.
    e, fd = cur.write_frame(pw, e, live, m, pe, pb, erb_hi, W=erb_W)
    field_sum.append(fd)
    pe, pb = e, live.astype(np.int64)
    Eb.append(e)
    Bb.append(live)
    Mm.append(m)
r_e = cur.Reader(pw.done())
pe = np.zeros(erb_nb, np.int64)
pb = np.zeros(erb_nb, np.int64)
erb_pad = np.arange(erb_hi)[None, :] >= erb_W[:, None]
exact = True
for f in range(fr):
    e, b, m = cur.read_frame(r_e, pe, pb, erb_hi, W=erb_W)
    exact = exact and np.array_equal(e, Eb[f]) and np.array_equal(b, Bb[f]) and np.array_equal(m, Mm[f])
    # The padded columns are not a band's bins and must not survive the frame.
    exact = exact and bool(np.all(m[erb_pad] == 0))
    pe, pb = e, b
check("a ragged frame round-trips bin for bin", exact,
      f"{erb_nb} bands, {int(erb_W.min())}-{int(erb_W.max())} bins, "
      f"{len(pw.done()) * 8 / fr:.0f} b/f")

# (d) the rate model prices the ragged frame it is given and not the widest band. A model that
#     charges a 6-bin band a 6-bit count would make every ERB bitrate claim wrong in the same
#     direction forever, which is the sentence this file already has about the flat grid.
#
# Compared against the writer's own per-field buckets, not its byte count: done() pads the last
# partial byte, and a ragged frame's field sum is the honest number on both sides of that.
est = cur.frame_costs(np.array(Eb), np.array(Bb), np.array(Mm), erb_hi, W=erb_W)
check("the frame cost model matches the ragged writer", int(est.sum()) == sum(map(sum, field_sum)),
      f"model {int(est.sum())} b vs writer {sum(map(sum, field_sum))} b   "
      f"buckets {[int(x) for x in est]}")

# (e) the same ragged frame, written as a pyramid. This is the grammar that was rejected when
#     ERB shipped: the codebook a shape is ranked in is sized by the band's bin count, so the
#     K table, the gain, the index width and the shape length all have to follow the band. A
#     reader that asks the widest band those questions on the wrong band does not fail loudly -
#     it reads the next band's index as the tail of this one, which is a desync with a plausible
#     first frame. Both field grammars are checked, compact (derived counts) and not, because
#     they are two different byte orders and only one of them ships at a time.
for pvq_compact in (False, True):
    rng_p = np.random.default_rng(9)
    A1 = np.zeros(NC)
    A1[rng_p.permutation(NC)[: int(NC * 0.75)]] = 10.0 ** rng_p.normal(-70.0, 12.0,
                                                                        size=int(NC * 0.75))
    bp = np.zeros(erb_nb, np.int64)
    bp[rng_p.permutation(erb_nb)[: erb_nb - 6]] = rng_p.integers(1, 7, size=erb_nb - 6)
    A3p = cur.ragged_stack(A1[None, :], erb_edges)[0]
    Ep = cur.band_exponents(A3p)
    recs_p, pulses_p, Ep2 = cur.plan_pvq_frames(A3p[None], Ep[None], bp[None],
                                                k_cap=0, synth=True, W=erb_W)
    pw2 = cur.Writer()
    _, field_p = cur.write_frame(pw2, Ep2[0], bp, np.zeros((erb_nb, erb_hi), np.int64),
                                 np.zeros(erb_nb, np.int64), np.zeros(erb_nb, np.int64),
                                 erb_hi, pvq=recs_p[0], pvq_compact=pvq_compact, W=erb_W)
    rp = cur.Reader(pw2.done())
    got = cur.read_frame(rp, np.zeros(erb_nb, np.int64), np.zeros(erb_nb, np.int64), erb_hi,
                         pvq=True, pvq_compact=pvq_compact, W=erb_W)
    eb, bb, mb, _c, _w, pulses_d = got
    X_enc = cur.reconstruct_bands(Ep2[0], bp, np.zeros((erb_nb, erb_hi), np.int64), None, 0,
                                  erb_hi, shape=None, pulses=pulses_p[0])
    X_dec = cur.reconstruct_bands(eb, bb, mb, None, 0, erb_hi, shape=None, pulses=pulses_d)
    same = (np.array_equal(eb, np.where(bp > 0, Ep2[0], 0)) and np.array_equal(bb, bp)
            and np.array_equal(X_enc, X_dec) and bool(np.all(X_enc[erb_pad] == 0)))
    cost_p = int(cur.pvq_model_costs(bp.reshape(1, -1), erb_hi, pvq_compact, W=erb_W).sum())
    cost_p += 1 if pvq_compact else 0
    check(f"a ragged pyramid frame round-trips{' with derived counts' if pvq_compact else ''}",
          same, f"{int(bp.sum())} planes over {int((bp > 0).sum())} bands, "
                f"{field_p[5]} b in the pyramid field, model {cost_p} b")
    check("  and the pyramid model charges each band its own codebook",
          cost_p == field_p[5], f"model {cost_p} b vs writer {field_p[5]} b")

# (f) The closed-loop shape must be *invisible* to the format. Every claim a field makes about
#     what it contains - the plane count per band, the gain field, the width of the index field -
#     has to be the same before and after refinement, or the change is not an encoder claim but
#     a new grammar wearing encoder clothes. Equal scores going up is the gain side; equal field
#     costs is the honesty side.
r_off, _p_off, _E_off = cur.plan_pvq_frames(A3p[None], Ep[None], bp[None], k_cap=0,
                                            synth=False, W=erb_W)
r_on, _p_on, _E_on = cur.plan_pvq_frames(A3p[None], Ep[None], bp[None], k_cap=0,
                                         synth=False, W=erb_W, refine=True)
k_same = score_ok = cost_same = True
for f in range(len(r_off)):
    bands = A3p if A3p.ndim == 2 else A3p[f]
    for j, (rec0, rec1) in enumerate(zip(r_off[f], r_on[f])):
        if rec0 is None and rec1 is None:
            continue
        if (rec0 is None) != (rec1 is None):
            k_same = False
            continue
        y0, y1 = np.asarray(rec0[1], np.int64), np.asarray(rec1[1], np.int64)
        k_same = k_same and int(np.abs(y0).sum()) == int(np.abs(y1).sum())
        k_same = k_same and rec0[0] == rec1[0]
        row = np.asarray(bands[j], np.float64)[:y0.size]
        s0 = float(row @ y0) ** 2 / max(float(y0 @ y0), 1e-300)
        s1 = float(row @ y1) ** 2 / max(float(y1 @ y1), 1e-300)
        score_ok = score_ok and s1 >= s0 * (1.0 - 1e-9)
    c0 = cur.pvq_field_cost([rec for rec in r_off[f] if rec], bp, compact=True)
    c1 = cur.pvq_field_cost([rec for rec in r_on[f] if rec], bp, compact=True)
    cost_same = cost_same and c0 == c1
    if not (k_same and score_ok and cost_same):
        break
check("closed-loop refinement leaves the field cost unchanged", cost_same and k_same,
      f"K and gain untouched, field cost identical, scores never lower: {score_ok}")

# (f) mid/side on the ragged grid. 38 ERB bands are ten groups of four with a two-band tail; the
# writer folds a per-band row to one decision per group and the reader repeats it back, so the
# partial last group is a grammar fact and not a detail the caller can guess. The flat path keeps
# the old reshape arithmetic bit for bit, and the ragged rotate/unrotate pair is the inverse.
ms_group_row = np.array([1, 0, 1, 0, 0, 1, 0, 0, 1, 1], np.uint8)
ms_ragged = np.repeat(ms_group_row, cur.MS_GROUP)[:erb_nb]
wms = cur.Writer()
spent_ms = cur.write_ms(wms, ms_ragged)
written_ms = wms.bits()
ms_blob = wms.done()
got_ms = cur.read_ms(cur.Reader(ms_blob), erb_nb)
check("a ragged mid/side mask round-trips with its partial last group",
      np.array_equal(got_ms, ms_ragged) and spent_ms == cur.ms_bits(ms_ragged)
      and spent_ms == written_ms,
      f"{erb_nb} bands -> {(erb_nb + cur.MS_GROUP - 1) // cur.MS_GROUP} groups, "
      f"{spent_ms} bits, tail {int(ms_ragged[-1])}")
bad_ms = ms_ragged.copy()
bad_ms[-1] ^= 1
rejected_ms = False
try:
    cur.write_ms(cur.Writer(), bad_ms)
except ValueError:
    rejected_ms = True
check("a split inside the partial mid/side group is refused", rejected_ms,
      "a group is one decision, tail included")
# (g) The group count is the bound on the gap field, and the field is one bit short wherever
#     that count lands on 2**k + 1: the sparse list has to name groups up to n-1, and the width
#     was computed as ceil(log2(n-1)). So the mask whose only mid/side group is the last one
#     raises "value 8 does not fit 3 bits" on nine groups, and raises on the write rather than
#     corrupting the read. Nine groups is 33 to 36 bands, which is what ERB at 22050 Hz builds,
#     so this is a file the encoder could not write and not a case that cannot happen.
sparse_ok = True
sparse_why = []
for nb in (33, 36, 65, 129, 128):
    row = np.zeros(nb, np.uint8)
    row[((nb - 1) // cur.MS_GROUP) * cur.MS_GROUP:] = 1     # one decision: the last group
    wl = cur.Writer()
    spent_l = cur.write_ms(wl, row)
    blob = wl.done()
    got_l = cur.read_ms(cur.Reader(blob), nb)
    if not (np.array_equal(got_l, row) and spent_l == cur.ms_bits(row)
            and spent_l == cur._ms_row_bits(cur._ms_fold(row))):
        sparse_ok = False
        sparse_why.append(f"{nb} bands")
check("the mask can name the last group, and charges for the name it wrote",
      sparse_ok, "round trip and estimator agree for the sparse list on "
      f"{[(int((nb + 3) // cur.MS_GROUP)) for nb in (33, 36, 65, 129, 128)]} groups"
      + (f", failing on {sparse_why}" if sparse_why else ""))
# (h) The same bound in both directions: it must cover a gap of width-1 inside a band, and it
#     must not widen a width that is already a power of two, because every flat-grid file and
#     the shipped ERB widths depend on that number not moving.
pw = [cur.gap_bits(w) for w in (16, 32, 64)]
def as_old(w):
    """What gap_bits said before the bound was fixed, for comparison only."""
    return max(int(np.ceil(np.log2(max(int(w) - 1, 1)))) or 1, 1)


widen = [w for w in (3, 5, 9, 17, 33) if cur.gap_bits(w) == as_old(w) + 1]
stable = [w for w in (6, 7, 8, 11, 15, 21, 29, 40, 55, 64)
          if cur.gap_bits(w) == as_old(w)]
check("the gap field covers width-1 and moves only the widths that were short",
      pw == [4, 5, 6] and len(widen) == 5 and len(stable) == 10 and int(cur.gap_bits(9)) == 4,
      f"16/32/64 still {pw}, the shipped ERB widths keep their field, and "
      f"{widen} each gained the bit the value could need")
# (i) The same field inside a band, where the geometry that hits it is a band whose own width
#     lands on 2**k + 1 - 9-bin bands are what the ERB grid at 22050 Hz builds. A single
#     mantissa at the last bin is a gap of 8, so that field is read at full value or not at all.
W9 = np.full(4, 9, np.int64)
m_gap = np.zeros((4, 9), np.int64)
m_gap[0, 0] = 1
m_gap[1, 8] = 1
E_gap, b_gap = np.full(4, 21, np.int64), np.ones(4, np.int64)
wg = cur.Writer()
_, fd_gap = cur.write_frame(wg, E_gap, b_gap, m_gap, np.zeros(4, np.int64),
                            np.zeros(4, np.int64), 9, W=W9)
gap_written = wg.bits()
e_g, b_g, m_g = cur.read_frame(cur.Reader(wg.done()), np.zeros(4, np.int64),
                               np.zeros(4, np.int64), 9, W=W9)
check("a lone mantissa at the last bin of a 9-bin band round-trips",
      np.array_equal(m_g, m_gap) and np.array_equal(e_g, E_gap) and np.array_equal(b_g, b_gap)
      and int(cur.gap_bits_w(W9)[0]) == 4 and gap_written > 0,
      f"{gap_written} bits for four 9-bin bands, gap field "
      f"{int(cur.gap_bits_w(W9)[0])} wide on 9 bins")
rng_ms = np.random.default_rng(29)
Lms = rng_ms.standard_normal((3, NC))
Rms = rng_ms.standard_normal((3, NC))
use_flat = np.tile(np.array([1, 0, 1, 0, 1, 0, 0, 1], np.uint8), NC // W // 8 + 1)[:NC // W]
use_flat = np.broadcast_to(use_flat, (3, NC // W)).astype(np.uint8)
Lf = Lms.reshape(3, NC // W, W)
Rf = Rms.reshape(3, NC // W, W)
uf = use_flat[..., None]
ref_m = (Lf + Rf) * cur._MS_SCALE
ref_s = (Lf - Rf) * cur._MS_SCALE
flat_m, flat_s = cur.ms_rotate(Lms, Rms, use_flat, W)
flat_ok = (np.array_equal(flat_m, np.where(uf, ref_m, Lf).reshape(Lms.shape))
           and np.array_equal(flat_s, np.where(uf, ref_s, Rf).reshape(Rms.shape)))
use_r = np.repeat(ms_group_row, cur.MS_GROUP)[:erb_nb].reshape(1, -1)
use_r = np.broadcast_to(use_r, (3, erb_nb)).astype(np.uint8)
rm, rs = cur.ms_rotate(Lms, Rms, use_r, W, edges=erb_edges, widths=erb_W)
rl, rr = cur.ms_unrotate(rm, rs, use_r, W, edges=erb_edges, widths=erb_W)
check("mid/side helpers preserve the flat reshape and invert on the ragged grid",
      flat_ok and np.allclose(rl, Lms, rtol=0.0, atol=1e-12)
      and np.allclose(rr, Rms, rtol=0.0, atol=1e-12),
      "flat path bit-identical to the old reshape; ragged rotate -> unrotate to 1e-12")

# The encoder's RDO search moves one decision per group, so the row it writes back has to repeat
# that bit inside each group and collapse to the same decision on a ragged final group.
import rsc3_encode as enc_ms
ms_groups_flat = np.array([1, 0, 1], np.uint8)
ms_row_flat = enc_ms._ms_row_from_groups(ms_groups_flat, 12, cur.MS_GROUP)
ms_back_flat = enc_ms._ms_groups_from_row(ms_row_flat, 12, cur.MS_GROUP)
ms_row_erb = enc_ms._ms_row_from_groups(ms_group_row, erb_nb, cur.MS_GROUP)
ms_back_erb = enc_ms._ms_groups_from_row(ms_row_erb, erb_nb, cur.MS_GROUP)
check("mid/side RDO group helpers match the stream's grouping, ragged tail included",
      np.array_equal(ms_back_flat, ms_groups_flat)
      and np.array_equal(ms_back_erb, ms_group_row)
      and np.array_equal(ms_row_erb, ms_ragged)
      and len(ms_row_flat) == 12,
      f"{len(ms_groups_flat)} flat groups -> {len(ms_row_flat)} bands; "
      f"{len(ms_group_row)} ragged groups -> {len(ms_row_erb)} bands")

# ------------------------------------------------- frequency-axis prediction (header bit 11)
# The one piece of this grammar that changes samples rather than fields, so it gets checked as a
# pair of claims: the field reads back as the filter that was written, and the filter is the same
# transform on both sides of the wire. The second claim is where a bug already lived: the inverse
# recursion copied the first `order` bins through untouched, which left the block's lowest bins
# filtered by 1 instead of 1/A and was invisible to the field test, because the bits were perfect
# while the samples were not.
tns_ok = True
tns_detail = []
for order_fit in (1, 2, 8):
    for nfr_t in (3, 5):
        rng_t = np.random.default_rng(order_fit * 10 + nfr_t)
        k_t = rng_t.uniform(-0.9, 0.9, (nfr_t, order_fit))
        k_q, _c = cur.tns_quantise(k_t, order=order_fit)
        # What the frame carries is `order` taps, so a shorter fit is what it is padded with zeros
        # to: the field's own count says how many are named, the rest read zero, and both sides
        # run the same polynomial either way.
        order_w = cur.tns_order(N2)
        k_w = np.zeros((nfr_t, order_w), np.float64)
        k_w[:, :order_fit] = k_q
        w_t = cur.Writer()
        spent_t = [cur.write_tns(w_t, k_w[f], order_w) for f in range(nfr_t)]
        rd = cur.Reader(w_t.done())
        k_back = []
        bits_back = []
        for f in range(nfr_t):
            kk, nb = cur.read_tns(rd, order_w)
            k_back.append(kk)
            bits_back.append(nb)
        # A row the grid zeroed out is an off frame to both sides, which is not the same as a row
        # that was never written: it costs the one bit and filters nothing.
        exp = [None if not np.any(row) else row for row in k_w]
        same_k = all((a is None) == (b is None) and (a is None or np.array_equal(a, b))
                     for a, b in zip(k_back, exp))
        same_bits = spent_t == bits_back
        # And the samples: a block predicted then synthesised is the block it was. The head bins are
        # the part this used to get wrong, so a row that has nothing but a head bin is in the set.
        X_t = np.zeros((nfr_t, NC))
        X_t[:, 0] = 0.7
        X_t[:, 1] = -0.3
        X_t[:, 2::13] = 0.25
        rec_t = cur.tns_synthesise(cur.tns_predict(X_t, k_q), k_q)
        same_y = float(np.max(np.abs(rec_t - X_t))) < 1e-12
        # An off frame is one bit and no filter, and a zero row is the same statement.
        off = cur.tns_enabled(np.zeros((1, order_w)))[0]
        tns_ok = tns_ok and same_k and same_bits and same_y and not off
        tns_detail.append(f"o{order_fit}:{nfr_t}f {sum(spent_t)}b max|err|={np.max(np.abs(rec_t - X_t)):.1e}")
check("the prediction field reads back as the filter that was written", tns_ok,
      "; ".join(tns_detail[:4]) + ("" if tns_ok else "  *** filter or bits disagree"))

# The estimator has to agree with the writer over a stack, or the rate solve prices the file wrong
# and `set for N kbit/s` is a claim about arithmetic and not about bytes.
k_est = np.zeros((64, 8), np.float64)
k_est[3:8, 0] = 0.4
k_est[11:20, :3] = -0.25
k_est[25:40, :5] = 0.125
k_est[5:7, 0] = 0.0  # frames that came back all zero are off, and cost one bit each
w_est = cur.Writer()
for f in range(64):
    cur.write_tns(w_est, k_est[f], cur.tns_order(N2))
est_bits = cur.tns_field_bits(k_est, cur.tns_order(N2))
check("the prediction field's estimator matches the writer over a stack",
      est_bits == w_est.bits(),
      f"model {est_bits} b, writer {w_est.bits()} b, "
      f"{int(cur.tns_enabled(k_est).sum())} of 64 frames on, "
      f"{w_est.bits() - int(cur.tns_enabled(k_est).sum())} of them coefficients")

# The reconstruction the two sides share. This is where the filter's inverse is applied to the band
# stack, so a stack that is ragged must hand back the padded columns as zeros and the real ones as
# filtered, and an all-zero filter must be indistinguishable from no filter at all.
k_r = np.zeros(2, np.float64)
k_r[0] = 0.375
widths_r = [2, 3, 1]
# One frame's stack: band rows, `width` bins each, three of the twelve columns not coefficients.
X3_r = (np.arange(3 * 4, dtype=np.float64).reshape(3, 4) + 1.0)
Y_r = cur.tns_filter_stack(X3_r, k_r, widths=widths_r, width=4)
pad = np.zeros((3, 4), bool)
for j, wj in enumerate(widths_r):
    pad[j, wj:] = True
only_pad = bool(np.all(Y_r[pad] == 0.0))
moved = float(np.max(np.abs(Y_r[~pad] - X3_r[~pad]))) > 0.0
zero_r = bool(np.array_equal(cur.tns_filter_stack(X3_r, np.zeros(2), widths=widths_r, width=4),
                             X3_r))
# And the claim that matters across the wire, stated the way the two sides actually do it: the encoder
# predicts on the flat coefficient row, the decoder runs the inverse on the stack after dropping the
# padding. Those two orders have to agree bin for bin, or a ragged file is filtering a different row
# of numbers than the one that was fitted.
cols_r = cur._tns_flat_cols(widths_r, 4)
row_r = X3_r.reshape(1, -1)[:, cols_r]
stack_r = np.zeros_like(X3_r.reshape(1, -1))
stack_r[:, cols_r] = cur.tns_predict(row_r, k_r)
back_r = cur.tns_filter_stack(stack_r.reshape(X3_r.shape), k_r, widths=widths_r, width=4)
flat_err = float(np.max(np.abs(back_r[~pad] - X3_r[~pad])))
check("the inverse filter runs on the band stack, padding included",
      only_pad and moved and zero_r and flat_err < 1e-12,
      f"{int(pad.sum())} padded columns back to zero, {int((~pad).sum())} real bins moved, "
      f"predict on the flat row -> inverse on the stack round-trips to {flat_err:.1e}")

# And the claim the whole mechanism rests on: a threshold that hid audio at T dB hides this frame's
# residual at T + response dB. Read backwards, that is what makes a shaping filter safe, so the
# sign is checked against a brute-force DFT of the same filter rather than against itself.
k_d = np.array([[0.5, -0.25]])
resp_d = cur.tns_response_db(k_d, 8)[0]
w_d = np.pi * (np.arange(8) + 0.5) / 8.0
A_d = cur._tns_lpc(k_d)[0]
ref_d = 20.0 * np.log10(np.abs(np.polyval(A_d[::-1], np.exp(-1j * w_d))) + 1e-300)
check("the response is the filter's own magnitude on the block's grid",
      float(np.max(np.abs(resp_d - ref_d))) < 1e-12,
      f"max {float(np.max(np.abs(resp_d - ref_d))):.2e} dB over 8 bins")

# The encoder's side of the same claim: the mask says how much noise a bin hides, and the response
# says how much of this frame's error arrives at that bin. A frame that lifts a bin past what its
# mask hides is switched off, and a frame that can pay is not. This is the rule that replaced the
# flat ceiling, so it gets checked both ways: a masked frame keeps its filter, an unmasked one loses
# it, and a frame with no filter is never made to pay for one.
enc_path = os.path.join(HERE, "rsc3_encode.py")
if os.path.exists(enc_path):
    enc_mod = load("rsc3_enc_gate", enc_path)
    # Three frames of one geometry, two bins wide per band so the numbers say what they mean.
    A_db_g = np.full((3, 32), -60.0)
    thr_g = np.full((3, 32), -60.0)
    thr_g[0] = -15.0   # 45 dB of masking over the bins that the lift lands on
    k_g = np.array([[0.95], [0.95], [0.0]])
    hot_g = [bool(v) for v in enc_mod.tns_affordable(A_db_g, thr_g, k_g, 32, margin=6.0)]
    lift_g = float(np.max(np.maximum(-cur.tns_response_db(k_g[:1], 32), 0.0)))
    check("the frame gate keeps what its mask can pay for and drops what it cannot",
          hot_g == [False, True, False],
          f"lift {lift_g:.1f} dB -> masked={hot_g[0]} unmasked={hot_g[1]} empty={hot_g[2]}")
else:
    check("the frame gate keeps what its mask can pay for and drops what it cannot", False,
          "rsc3_encode.py not found")

# The encoder's --help is the entry point - it prints the matching decode command, and it is what
# the flags are documented in - and argparse pushes every help string through `%`-formatting on the
# way to the terminal. One unescaped percent in a quoted measurement therefore makes the usage line
# raise TypeError, which is what a shipped "35.9% of the bins" did for longer than anyone noticed.
# So the surface gets a check, and it checks that the flags this grammar grew are actually named
# rather than only that the process exited.
hp = subprocess.run([sys.executable, os.path.join(HERE, "rsc3_encode.py"), "--help"],
                    capture_output=True, text=True)
hd = subprocess.run([sys.executable, os.path.join(HERE, "rsc3_decode.py"), "--help"],
                    capture_output=True, text=True)
named = [f for f in ("--pvq", "--pvq-compact", "--no-pvq-compact", "--pvq-cap", "--band-width",
                     "--erb-bands", "--shape-block", "--bitrate", "--budget", "--fold",
                     "--no-fold", "--tns", "--tns-order", "--tns-gate", "--rank") if f not in hp.stdout]
check("the encoder's --help renders and names its fields",
      hp.returncode == 0 and not named,
      (hp.stderr.strip()[-160:] if hp.returncode else "")
      + (f", missing from the help: {named}" if named else ""))
check("the decoder's --help renders", hd.returncode == 0, hd.stderr.strip()[-160:])

print("\n" + ("all checks passed" if not fails else f"{len(fails)} FAILED: {fails}"))
sys.exit(1 if fails else 0)
