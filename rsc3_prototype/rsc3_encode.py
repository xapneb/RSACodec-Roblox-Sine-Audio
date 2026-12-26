"""
rsc3_encode.py - RSC3 encoder CLI.

Writes a real RSC3 bitstream, so for the first time the prototype's rate can be measured
instead of quoted. That matters: 512 bits/frame is what the waterfill spends, and a file that
pays for scalefactors and mantissa signs inside that budget costs a different number. This
tool charges both, inside the budget, and reports what it actually wrote.

Usage:
    python rsc3_encode.py input.wav -o out.rsc3 --bitrate 128
    python rsc3_encode.py input.wav -o out.rsc3 --budget 512
"""
from __future__ import annotations

import argparse
import heapq
import math
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rsc3_codec as r3
import rsc3_progress as prog
import rsc3_stream as st

N2 = 4096
WIDTH = r3.BAND_WIDTH
# The band width `auto` picks, and the widest one this codec can write. The second is a hard
# limit, not a preference: a pyramid shape is written over a whole band, and the count table only
# reaches so many bins, so a wider band is a file whose shape field has no codebook. 32 is where
# that table stops today, which is why the rule below cannot simply go wider.
BAND_AUTO = 32
BAND_MAX = st._PVQ_N if hasattr(st, "_PVQ_N") else WIDTH
# A frame so cheap that its own fields would be the file gets the wider band instead. This is
# measured rather than reasoned: moz.wav at 16 kbit/s reads 12.76 -> 13.71 dB for 2% more bytes,
# and phone.wav at 6 kbit/s 3.93 -> 4.51 dB. At 24 kbit/s the two widths are a wash, 16.36 against
# 16.34, which is why the threshold is allowed to sit below it: 32 is not worse there, it is the
# same sound and less walking. And 64 kbit/s comes out 4.3 dB under the same 32, so the rule dies
# somewhere under there. It is stated in bits per frame and not in kbit/s because that is the
# currency the solve spends, which is also what makes it behave the same on a 44.1 kHz file: 853
# b/f is 20 kbit/s at 48 kHz and 802 at 44.1.
BAND_NARROW = 64
BAND_NARROW_MAX_BPF = 853.0


def auto_width(bpf):
    """The band width `--band-width auto` picks for a frame budget in bits per frame.

    Kept as a function, not two lines inside `main`, because the probes that price a field have to
    ask the same question the writer asked. A probe holding its own copy of this rule is how the
    shape-field price in the README went stale: it measured 16-bin bands for a day and the encoder
    wrote 32-wide ones the whole time, and the number looked plausible the entire way."""
    w = BAND_NARROW if bpf <= BAND_NARROW_MAX_BPF else BAND_AUTO
    return BAND_AUTO if w > BAND_MAX else w


# The file's band geometry, set once in main before anything is coded. Both are None on the flat
# grid, which is what every file written before ERB_FLAG has in its header, and every path below
# is written so that None is the old arithmetic: same reshape, same width scalar, same bits.
# EDGES is the ragged grid's bounds; BW is its per-band bins, and the widest of them is what the
# scalar fields are given as `width` because a padded row still has to have room to lie down.
EDGES = None
BW = None
# The row width the fields are actually laid out with: the widest band on a ragged grid, the
# single width on a flat one. A padded stack is addressed by column, so this is what the mantissa
# loops and the noise draws are given, and on the flat path it is simply WIDTH.
WIDTH_PAD = WIDTH


def geometry(n2, sr, width, erb=False):
    """Publish this file's geometry as the module globals, and say which one it is.

    Called once, before the rate solve, so a search that tried two geometries would be measuring
    two different codecs and calling it a rate curve.

    The flat answer is None on purpose rather than the uniform edge array: every call site below
    treats None as "the old arithmetic", so leaving the flat path with edges would route a
    pre-ERB file through the ragged helpers and make the byte-identity claim depend on the helpers
    being right instead of on them not being called."""
    global EDGES, BW, WIDTH_PAD
    if not erb:
        EDGES = BW = None
        WIDTH_PAD = int(width)
        return None, None
    EDGES, BW = r3.stream_edges(n2, sr, width, erb=True)
    WIDTH_PAD = int(BW.max())
    return EDGES, BW


def n_bands(nc, width):
    if BW is not None:
        return len(BW)
    return st.band_grid(nc, width)


def pad_width(width):
    """The row width the fields are laid out with, read off the geometry in force now.

    `WIDTH_PAD` is not used here on purpose: the probes and this repo's own round-trip gate set
    `WIDTH` directly without going through `main()`, and a stale pad is a frame whose mantissas
    are 32 bins wide and whose noise is drawn 16 at a time."""
    return int(BW.max()) if BW is not None else int(width)


def band_stack(A, width):
    """Coefficient rows to (frames, bands, widest), the way every field indexes a band."""
    if BW is None:
        return A.reshape(A.shape[0], n_bands(A.shape[1], width), width)
    return st.ragged_stack(A, EDGES)


def band_unstack(X, width):
    """The inverse, and the reason `reshape(-1)` stopped appearing at the end of a reconstruction.

    A ragged stack is not a reshape of a coefficient row, and a flat one is. Both answers are the
    same numbers on the flat path, which is the property the byte-identity check is for."""
    if BW is None:
        return np.asarray(X).reshape(np.asarray(X).shape[:-2] + (-1,))
    return st.ragged_unstack(X, EDGES)


def read_wav(path):
    with wave.open(path, "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        raw = np.frombuffer(wf.readframes(wf.getnframes()), np.int16)
    x = raw.astype(np.float64) / 32768.0
    return (x.reshape(-1, ch) if ch > 1 else x.reshape(-1, 1)), sr


def _mask_bits(ms):
    """Bits the mid/side mask adds across these frames. None is the old stream."""
    if ms is None:
        return 0
    return sum(st.ms_bits(ms[f]) for f in range(len(ms)))


def _field_bits(A, sr, budget, A_db, thr, fill, shape, mode, pvq=False, ms=None,
                sblock=st.SHAPE_BLOCK, pvq_compact=False, tns=None, floor_db=None,
                rank=False):
    """Bits write_frame will emit for these frames, plus the mid/side mask.

    With pyramids, the gain exponent is the band energy and the shape bits are
    the closed-form count from the depth. The scalar mantissa field is empty
    on those bands. The mask is only present on channel 0, and its size does
    not depend on the plane count.

    tns, when set, is this slice's prediction coefficients. It is priced the way the writer uses it:
    the coefficients, the exponents and the mantissas come off the residual the filter produces, while
    the level words stay on the audio. Charging only the filter's own field is what let a model that
    never ran the filter price a frame the writer never writes; on 15 s of _soup15 at 24 kbit/s that
    mis-sized the file by 2.8% on a mid-only channel and 13.9% on the side one, which is why every
    --tns run landed 5-8% under the bitrate it had just been solved for.
    """
    nfr, nc = A.shape
    A_lvl = A
    if tns is not None:
        A = st.tns_predict(A, tns)
        A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    A3 = band_stack(A, WIDTH)
    bits = band_bits(A, sr, budget, A_db=A_db, thr=thr, pvq=pvq, pvq_compact=pvq_compact,
                     floor_db=floor_db)
    E = st.band_exponents(A3)
    if pvq:
        l2 = np.sqrt(np.maximum((A3 ** 2).sum(axis=-1), 0.0))
        live = bits > 0
        nz = live & (l2 > 0.0)
        Ee = np.zeros_like(E)
        Ee[nz] = np.ceil(np.log2(l2[nz])).astype(np.int64)
        E = np.where(live, Ee, E)
        mant = np.zeros(A3.shape, np.int64)
        pvq_costs = st.pvq_model_costs(bits, WIDTH, pvq_compact, W=BW)
    else:
        mant = st.quantise_bands(A3, E, bits)
        pvq_costs = None
    fills = None
    shapes = None
    # Both fields are painted from one array now: the band's own energy. The shape word used to
    # ask for the mask as a ceiling and the run law used to ask for it per band; neither does, so
    # the rate model has one fewer thing it can disagree with the writer about. And they are painted
    # off the audio even when a filter is running, because a band's word is that band's own energy
    # and not the residual it happens to be coded through - the same split encode_channel makes.
    lvl = st.band_fill_level(band_stack(A_lvl, WIDTH), W=BW) if (fill or shape) else None
    if fill:
        fills = st.run_fill_words_all(lvl, bits, mode)
    if shape:
        reg = st.shape_reg(sr, nc * 2, WIDTH, edges=EDGES)
        shapes = st.shape_window(lvl, bits, reg, sblock)
    return (int(st.frame_costs(E, bits, mant, WIDTH, fill_levels=fills,
                               shape_fields=shapes, pvq_costs=pvq_costs,
                               pvq_compact=pvq_compact, W=BW, rank=rank).sum())
            + _mask_bits(ms)
            # The order comes from the coefficient count, the same derivation the writer uses, so a
            # model that priced a different number of count bits is caught by the drift check
            # instead of quietly landing the file a couple of bits per frame over target.
            + (st.tns_field_bits(tns, st.tns_order(2 * nc)) if tns is not None else 0))


def _sample_starts(nfr, win=48, nwin=5):
    """A few runs spread through the file, for the payload probe that only has to agree with the
    model and not to size the file. The Rice fields need the frames in order, so each run is
    contiguous and costed on its own."""
    if nfr <= win or nwin <= 1:
        return [0], nfr
    nwin = min(nwin, nfr // win)
    if nwin <= 1:
        return [0], min(win, nfr)
    span = nfr - win
    return [int(round(i * span / (nwin - 1))) for i in range(nwin)], win


# What the rate search prices a plane count against. The cost model is cheap - pricing every frame
# of 240 s of audio costs half a second per channel - so guessing it from a handful of windows is
# not affordable risk either: on that file five runs of 48 frames under-read the mean by 9.6%, and
# --bitrate 32 landed 8.5% over target. Past the ceiling below, longer files are not walked, they
# are sampled by evenly spread runs that together cover as much of them as this allows.
RATE_PRICE_FRAMES = 24576
RATE_PRICE_RUN = 1024


def _price_runs(nfr):
    """(start, length) runs that price a file. Under the ceiling every frame is read exactly once."""
    if nfr <= RATE_PRICE_FRAMES:
        return [(s, min(RATE_PRICE_RUN, nfr - s)) for s in range(0, nfr, RATE_PRICE_RUN)]
    stride = max(RATE_PRICE_RUN, nfr // (RATE_PRICE_FRAMES // RATE_PRICE_RUN))
    return [(s, RATE_PRICE_RUN) for s in range(0, nfr, stride)]


def _price_bpf(A, A_db, thr, sr, budget, fill, shape, mode, pvq=False, ms=None,
               progress=None, sblock=st.SHAPE_BLOCK, pvq_compact=False, tns=None,
               floor_db=None, rank=False):
    """File bits per frame, priced on the file rather than on a sample of it.

    `plane_budget_for` dials against this, so it is the number the whole encode is sized by: a bias
    here is the rate error that gets printed as `set for N kbit/s`. The runs are contiguous because
    the Rice fields have to be read in order, and each run is costed on its own.

    tns is this channel's prediction coefficients, sliced the same way the frames are. It is not
    free side info and it is priced as though it were not.

    floor_db is the reservoir's dial, and here it is the whole point of the function: a rate search
    that priced a reservoir arm with a per-frame plane count would price a file that does not exist.

    A per-frame plane count is sliced with the frames, like everything else here. On a file that
    runs to more than one price run, leaving the vector whole would read the counts off the front of
    the file for every run, which prices the wrong frames and lands no rate at all.
    """
    bits = 0
    frames = 0
    per_frame = np.ndim(budget) != 0
    for s, w in _price_runs(A.shape[0]):
        if progress is not None:
            progress()
        bits += _field_bits(A[s:s + w], sr, budget[s:s + w] if per_frame else budget,
                            A_db[s:s + w], thr[s:s + w],
                            fill, shape, mode, pvq=pvq,
                            ms=None if ms is None else ms[s:s + w], sblock=sblock,
                            pvq_compact=pvq_compact,
                            tns=None if tns is None else tns[s:s + w], floor_db=floor_db,
                            rank=rank)
        frames += w
    return bits / frames


def plane_budget_for(A_all, prepared, sr, target_bpf, fill, shape, mode, pvq, psycho,
                     ms_all=None, progress=None, sblock=st.SHAPE_BLOCK, pvq_compact=False,
                     tns_all=None, rank=False):
    """Plane count whose written fields land on target_bpf file bits per frame.

    A waterfill plane is one coefficient bit, or one step of band depth when
    pyramids are on. The file then adds the side fields, so the plane count is
    not the file rate. The count here is the largest one whose field sizes,
    priced on every frame the model can afford to read, stay within the target.
    The pyramid model counts the shape from the depth. One sample of the real
    payload catches the exponent field, which depends on the energy values
    themselves. Mask bits are in both the model and that sample, on the channel
    that carries them.

    Pricing the file and not a handful of frames is the difference between
    landing on a bitrate and claiming to: on 240 s of cat.wav the old five runs
    of 48 frames under-read the mean by 9.6% and the file came out 8.5% over
    target, and the model itself was innocent - it agrees with the writer to
    within the flush padding on every frame.
    """
    if ms_all is None:
        ms_all = [None] * len(A_all)
    elif len(ms_all) != len(A_all):
        raise ValueError("mid/side mask list does not match the channel count")
    if tns_all is None:
        tns_all = [None] * len(A_all)
    elif len(tns_all) != len(A_all):
        raise ValueError("prediction filter list does not match the channel count")
    cache = {}

    def bpf(budget):
        budget = int(budget)
        hit = cache.get(budget)
        if hit is None:
            vals = [_price_bpf(A, Adb, thr, sr, budget, fill, shape, mode, pvq=pvq,
                               ms=ms, progress=progress, sblock=sblock,
                               pvq_compact=pvq_compact, tns=tns, rank=rank)
                    for A, (Adb, thr), ms, tns in zip(A_all, prepared, ms_all, tns_all)]
            hit = sum(vals) / len(vals)
            cache[budget] = hit
        return hit

    cap = int(A_all[0].shape[1] * st.MAX_BITS)

    def solve(target):
        # Climb from one plane. The file's plane count sits far below the bit
        # target, and a probe up there prices every band at full depth. The
        # largest count whose fields still fit is unchanged: the cost grows
        # as planes are added, which is what the old bracket also assumed.
        if bpf(1) >= target:
            return 1
        lo, hi = 1, 1
        while hi < cap and bpf(hi) < target:
            lo = hi
            hi = min(cap, max(hi + 1, hi * 2))
        best = lo
        while lo <= hi:
            mid = (lo + hi) // 2
            if bpf(mid) <= target:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    chosen = solve(target_bpf)
    if not pvq:
        return chosen

    def measure(budget):
        bits = 0
        frames = 0
        model_bits = 0
        for A, (Adb, thr), ms, tns in zip(A_all, prepared, ms_all, tns_all):
            if rank:
                # A whole file, not a sample: the segment's model warms up over the
                # channel, so a 48-frame slice pays that learning again per slice and
                # reads a ratio the full file never sees - measured 0.958 on slices
                # against 0.911 on the file those slices were taken from, which lands
                # the rate 5% under target no matter how often it is re-solved.
                runs = [(0, A.shape[0])]
            else:
                starts, win = _sample_starts(A.shape[0])
                runs = [(s, min(win, A.shape[0] - s)) for s in starts]
            for s, w in runs:
                payload, _ = encode_channel(
                    A[s:s + w], sr, budget, psycho=psycho, fill=fill, mode=mode,
                    shape=shape, build_recon=False, A_db=Adb[s:s + w], thr=thr[s:s + w],
                    pvq=True, ms=None if ms is None else ms[s:s + w],
                    progress=None if progress is None else (lambda n=1: progress()),
                    sblock=sblock, pvq_compact=pvq_compact, rank=rank,
                    tns=None if tns is None else tns[s:s + w])
                bits += len(payload) * 8
                frames += w
                model_bits += _field_bits(A[s:s + w], sr, budget, Adb[s:s + w], thr[s:s + w],
                                          fill, shape, mode, pvq=pvq,
                                          ms=None if ms is None else ms[s:s + w], sblock=sblock,
                                          pvq_compact=pvq_compact, rank=rank,
                                          tns=None if tns is None else tns[s:s + w])
        model = model_bits / frames if frames else 0.0
        got = bits / frames if frames else 0.0
        return got / model if model > 0.0 and got > 0.0 else 1.0

    # Model against writer, on the same frames. Reading the payload off a few runs and dividing it by
    # the model's whole-file mean does not measure what this correction is for - it measures where
    # the samples happened to fall, and on long files that quietly puts the rate back over target.
    # With rank coding the ratio itself moves as the budget does - deeper shapes are the ones the
    # segment predicts better, so a ratio measured at the fixed-width budget understates the
    # saving at the budget it leads to - and one correction lands the file short by the difference.
    # The rank arm therefore measures twice; the fixed arm's one pass is what every landed rate in
    # this file's history was measured with, and it stays.
    ratio = measure(chosen)
    if abs(ratio - 1.0) < 0.02:
        return chosen
    chosen = solve(target_bpf / ratio)
    if rank:
        ratio = measure(chosen)
        if abs(ratio - 1.0) >= 0.02:
            chosen = solve(target_bpf / ratio)
    return chosen


def reservoir_budget_for(A_all, prepared, sr, target_bits, floor_planes, fill, shape, mode,
                         psycho, ms_all=None, progress=None, sblock=st.SHAPE_BLOCK,
                         pvq_compact=False, tns_all=None):
    """Plane counts, one per frame, from a single price charged across the file.

    `plane_budget_for` buys the same count in every frame, which sets the file's rate and leaves its
    frames alone: the same 190 planes buy a held chord and a room tone differently, and the file
    pays for that difference twice - once in the quiet frames that did not need them and once in
    the loud ones that did. Here the rank is replaced by the price it stands for, so a frame buys
    planes for as long as its own prices clear the file's price, and the budget follows the audio.

    `floor_planes` is not decoration. With fold on, a frame with no planes and nothing live to fold
    decodes to silence, so a spread that pays for itself by finding frames with nothing in them
    will find one with something the listener will miss. Guaranteeing every frame a few planes
    costs a hundredth of a dB on the files measured and turns the holes off.

    The dial is a bisection on the price, priced through the same `_price_bpf` the flat search
    prices against. It has to be that model and not a plane-count one: moving the counts changes
    what the count field costs, and a rate control that missed that would land the file under its
    target and report the difference as quality.
    """
    if ms_all is None:
        ms_all = [None] * len(A_all)
    if tns_all is None:
        tns_all = [None] * len(A_all)

    def counts(tau):
        out = []
        for A, (Adb, thr) in zip(A_all, prepared):
            j = r3.plane_counts(A, sr, tau, psycho=psycho, A_db=Adb, thr=thr, edges=EDGES)
            if floor_planes:
                j = np.maximum(j, int(floor_planes))
            if progress is not None:
                progress()
            out.append(j.astype(np.int64))
        return out

    def price_bits(j_all):
        tot = 0.0
        for A, (Adb, thr), j, ms, tns in zip(A_all, prepared, j_all, ms_all, tns_all):
            tot += _price_bpf(A, Adb, thr, sr, j, fill, shape, mode, progress=progress,
                              sblock=sblock, pvq_compact=pvq_compact, tns=tns) * A.shape[0]
        return tot

    empty = counts(130.0)
    if price_bits(empty) > target_bits:
        # Even an empty file is over target, so there is nothing left to spread. Say so by
        # handing back the floor, which is what the flat dial would spend in that file too.
        return empty
    lo, hi = -280.0, 130.0
    best = counts(hi)
    for _ in range(34):
        mid = 0.5 * (lo + hi)
        if price_bits(counts(mid)) > target_bits:
            lo = mid
        else:
            hi = mid
            best = counts(hi)
        if hi - lo < 1e-6:
            break
    return best


# The price an empty band is put at in the pyramid rank, in dB. It is not a threshold and not a
# floor: there is no signal there to compare with the mask, so the only rule that holds is that
# no bit in it can ever win a frame.
NO_LEVEL_DB = -1.0e9


_PVQ_SAT_DEPTH = {}


def _pvq_sat_depth(width):
    """Last depth that still buys shape pulses, not just another gain bit.

    Compact pyramids derive K from the depth, and K stops at PVQ_K_MAX. Past
    that point the cost table charges one bit for a finer gain while the shape
    the ear hears is frozen, so a price model that still promises 6.02 dB per
    step overvalues it. Capping at the last depth that multiplies K keeps the
    auction on steps that change the shape as well as the scale.
    """
    width = int(width)
    hit = _PVQ_SAT_DEPTH.get(width)
    if hit is None:
        hit = st.MAX_BITS
        for b in range(1, st.MAX_BITS + 1):
            if st.pvq_k_for_depth(b, width) >= st.PVQ_K_MAX:
                hit = b
                break
        _PVQ_SAT_DEPTH[width] = hit
    return hit


def _pvq_band_bits(A, sr, budget, psycho, A_db, thr, pvq_compact):
    """Pyramid depths bought with `budget` bits per frame.

    The scalar waterfill's budget is a count of equal-priced bit-planes. A
    pyramid depth step is not equal-priced: the compact field costs a few bits
    in a 6-bin band and fifty-odd in a 64-bin band, and those costs go through
    a non-linear codebook table. Ranking steps by the same price and stopping
    when the *actual* model bits reach the frame budget lets a cheap narrow
    step fill the gap a costly wide step cannot afford. Measured at a
    rate-matched 1025 b/f on the in-checkout fixtures, this moved EAR from
    0.242 to 0.213 on `_cat15`, 4.118 to 4.081 on `_soup15` and 5.843 to
    5.620 on `_cat15hf` (lower is better; all mono, ERB geometry and mask).
    """
    nfr, nc = A.shape
    nb = n_bands(nc, WIDTH)
    if A_db is None:
        A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    if thr is None:
        thr = r3.threshold_dbfs(A_db, sr, nc, psycho=psycho)
    A3 = band_stack(A, WIDTH)
    sq = (A3.astype(np.float64) ** 2).sum(axis=-1)
    l2 = np.sqrt(np.maximum(sq, 1e-300))
    level = np.where(sq > 0.0, 20.0 * np.log10(l2), NO_LEVEL_DB)
    thr_b = st.band_padded_min(band_stack(thr, WIDTH), BW)
    share = None
    if psycho:
        hz = ((np.arange(nb) + 0.5) * WIDTH * float(sr) / (2.0 * nc) if EDGES is None
              else st.band_centres(EDGES, sr, 2 * nc))
        share = r3.ear_filter_share_db(np.maximum(level, -280.0), hz)
    W = np.asarray(BW if BW is not None else np.full(nb, int(WIDTH), np.int64), np.int64)
    tabs = {}
    sats = {}
    for w in np.unique(W):
        w = int(w)
        tabs[w] = st._model_cost_table(w, st.MAX_BITS, pvq_compact)
        sats[w] = _pvq_sat_depth(w)
    out = np.zeros((nfr, nb), np.int64)
    step = 6.02
    for f in range(nfr):
        lv = level[f]
        tb = thr_b[f]
        sh = None if share is None else share[f]
        open_ = (lv > tb) & (sq[f] > 0.0)
        maxb = np.where(open_, np.ceil((lv - tb) / step - 1e-12).astype(np.int64), 0)
        maxb = np.clip(maxb, 0, st.MAX_BITS)
        for j in range(nb):
            sat = sats[int(W[j])]
            if maxb[j] > sat:
                maxb[j] = sat
        rem = int(budget)
        heap = []

        def push(j, b):
            tab = tabs[int(W[j])]
            val = lv[j] - step * (b - 1)
            if sh is not None:
                val -= sh[j]
            cost = int(tab[b] - tab[b - 1])
            heapq.heappush(heap, (-float(val), j, b, cost))

        for j in range(nb):
            if maxb[j] >= 1:
                push(j, 1)
        while heap:
            neg, j, b, cost = heapq.heappop(heap)
            if cost > rem:
                continue
            rem -= cost
            out[f, j] = b
            if b < maxb[j]:
                push(j, b + 1)
    return out


def band_bits(A, sr, budget, psycho=True, A_db=None, thr=None, pvq=False,
              pvq_compact=False, floor_db=None):
    """
    Depth of each band.

    Scalar coding ranks coefficient bit-planes and a band pays for its loudest
    bin. Pyramid coding ranks each band as part of one auditory filter: the
    price of a step is the band's energy minus half that filter's energy, 6.02
    dB down per extra bit. With the mask off, that half is left out and the
    rank is the raw level. Masked bands stay closed. Pyramid budgets are
    actual shape-field bits, not depth steps, because a band's step cost
    depends on its width and depth (`_pvq_band_bits`).

    `floor_db` is the reservoir's dial: one price charged across the whole file instead of the
    same plane count charged in every frame. It is an argument rather than a second function
    because the rest of this file has to keep one path to a depth map, and because a frame's
    depth is what everything downstream reads. Where it is set, `budget` stops being a decision
    and becomes what the file's own rate happened to need from a uniform frame.
    """
    if pvq:
        if floor_db is not None:
            raise ValueError("a price floor is a scalar-waterfill dial. Pyramid bands are priced "
                             "per auditory filter and not per bit-plane, so there is no file-wide "
                             "price to charge them at. Run the reservoir without --pvq.")
        return _pvq_band_bits(A, sr, budget, psycho, A_db, thr, pvq_compact)
    b = r3.allocate(A, sr, budget, psycho=psycho, A_db=A_db, thr=thr, edges=EDGES,
                    floor_db=floor_db)
    b = st.band_padded_max(band_stack(b, WIDTH), BW)
    return np.clip(b.astype(np.int64), 0, st.MAX_BITS)


# Power ratio. 0.1 is 10 dB: the quieter of mid and side has to be that far
# under the quieter input before the group rotates. A group is MS_GROUP bands
# pooled, because a decision per band on a wide mix was 128 bits and the split
# did not earn them. A centered source still clears the whole frame, which is
# two bits, with the side gone. A near tie does not rotate.
MS_QUIET = 0.1


def ms_mask(L, R, width=None, quiet=MS_QUIET, group=None, edges=None, widths=None):
    """1 where mid/side leaves a clearly quieter channel than left/right.

    Mid is (L+R)/sqrt(2) and side is (L-R)/sqrt(2). The test pools `group`
    bands, then repeats that one decision across them. Identical channels
    rotate, and so do opposite ones. A silent channel stays left/right:
    splitting it would make two half-loud channels. `quiet` is the fraction
    the coded channel has to beat. 1 keeps any win.

    `edges`/`widths` are the ragged ERB geometry. On the flat grid the old
    reshape is kept so an existing stereo file writes the same mask bits; on a
    ragged grid energies are summed over each band's own bins and the last group
    may carry fewer than `group` bands (38 ERB bands -> ten groups, the last two
    bands wide), which the stream's ceil group count reads back.
    """
    group = st.MS_GROUP if group is None else int(group)
    if group < 1:
        raise ValueError(f"mid/side group {group} is not a positive count")
    L = np.asarray(L, np.float64)
    R = np.asarray(R, np.float64)
    if edges is None and widths is None:
        width = int(WIDTH if width is None else width)
        Ls = L.reshape(L.shape[0], -1, width)
        Rs = R.reshape(R.shape[0], -1, width)
        nfr, nb, _ = Ls.shape
        if nb % group:
            raise ValueError(f"{nb} bands is not a multiple of mid/side group {group}")
        if group > 1:
            Ls = Ls.reshape(nfr, nb // group, group * width)
            Rs = Rs.reshape(nfr, nb // group, group * width)
        el = (Ls * Ls).sum(axis=-1)
        er = (Rs * Rs).sum(axis=-1)
        em = ((Ls + Rs) * (Ls + Rs)).sum(axis=-1) * 0.5
        es = ((Ls - Rs) * (Ls - Rs)).sum(axis=-1) * 0.5
        coarse = (np.minimum(em, es) < float(quiet) * np.minimum(el, er)).astype(np.uint8)
        if group == 1:
            return coarse
        return np.repeat(coarse, group, axis=1)
    if widths is None:
        w = np.diff(np.asarray(edges, np.int64))
    else:
        w = np.asarray(widths, np.int64).reshape(-1)
    nfr, nc = L.shape
    if int(w.sum()) != int(nc):
        raise ValueError(f"band widths sum to {int(w.sum())}, expected {int(nc)} coefficients")
    edges = np.concatenate([[0], np.cumsum(w, dtype=np.int64)])
    el_b = np.add.reduceat(L * L, edges[:-1], axis=1)
    er_b = np.add.reduceat(R * R, edges[:-1], axis=1)
    em_b = np.add.reduceat((L + R) * (L + R), edges[:-1], axis=1) * 0.5
    es_b = np.add.reduceat((L - R) * (L - R), edges[:-1], axis=1) * 0.5
    nb = int(w.size)
    if group > 1:
        ng = (nb + group - 1) // group
        pad = ng * group - nb
        if pad:
            z = np.zeros((nfr, pad), np.float64)
            el_b = np.concatenate([el_b, z], axis=1)
            er_b = np.concatenate([er_b, z], axis=1)
            em_b = np.concatenate([em_b, z], axis=1)
            es_b = np.concatenate([es_b, z], axis=1)
        el = el_b.reshape(nfr, ng, group).sum(axis=2)
        er = er_b.reshape(nfr, ng, group).sum(axis=2)
        em = em_b.reshape(nfr, ng, group).sum(axis=2)
        es = es_b.reshape(nfr, ng, group).sum(axis=2)
    else:
        el, er, em, es = el_b, er_b, em_b, es_b
    coarse = (np.minimum(em, es) < float(quiet) * np.minimum(el, er)).astype(np.uint8)
    if group == 1:
        return coarse
    return np.repeat(coarse, group, axis=1)[:, :nb]


def _ms_row_from_groups(groups, nb, group):
    """Expand one decision per MS_GROUP bands back to a per-band mask."""
    g = np.asarray(groups, np.uint8).reshape(-1) & np.uint8(1)
    if group == 1:
        return g
    return np.repeat(g, group)[:nb]


def _ms_groups_from_row(row, nb, group):
    """Collapse a per-band mask to the group decisions the stream actually carries."""
    row = np.asarray(row, np.uint8).reshape(-1) & np.uint8(1)
    if group == 1:
        return row.copy()
    ng = (nb + group - 1) // group
    return row[np.minimum(np.arange(ng) * group, nb - 1)].copy()


def ms_mask_rdo(L, R, sr, budget, width=None, edges=None, widths=None,
                quiet=MS_QUIET, group=None, psycho=True, fill=True, shape=False,
                mode="safe", pvq=False, pvq_cap=0, pvq_compact=False, pvq_refine=False,
                rank=False, fold=False, sblock=st.SHAPE_BLOCK, tns_order=None, tns_gate="band",
                base=None, lam_factor=2.0, lam=None, max_sweeps=2, cache=None):
    """Choose the mid/side group mask by rate/distortion search instead of the quiet rule.

    The heuristic asks whether mid or side is 10 dB quieter than the quieter input, which
    ignores two things the final file pays for: changing the split changes every band's
    exponent/count/mantissa fields, and the two channels each receive the same flat plane
    budget, so killing one channel does not hand its budget to the other. That is why the
    heuristic can lose badly on material whose channels are nearly identical: rotating makes
    mid 3 dB louder and leaves the side's planes unspent. This searches the actual group
    decisions the stream carries (MS_GROUP bands at a time) against the encoder's own
    reconstruction error and written field bits, starting from the heuristic mask so a file
    can only move when a toggle improves the score. Encoder-only: the mask is already in the
    payload, so the decoder and every old file read the same grammar.

    The Lagrange price is derived from the heuristic mask's own distortion/bit ratio times
    `lam_factor` (or supplied as `lam`). A fixed price does not travel across signal levels:
    distortion scales with the waveform squared while bit counts do not, so a quiet fixture
    and a loud one need prices several orders of magnitude apart. The search evaluates one
    frame at a time because every field except exponent/count delta coding is per-frame; the
    delta cost is approximated by the single-frame writer cost, which is the same for both
    sides of a toggle up to the band's own fields.
    """
    group = st.MS_GROUP if group is None else int(group)
    if group < 1:
        raise ValueError(f"mid/side group {group} is not a positive count")
    L = np.asarray(L, np.float64)
    R = np.asarray(R, np.float64)
    if L.shape != R.shape:
        raise ValueError(f"mid/side pair shapes differ: {L.shape} vs {R.shape}")
    nfr, nc = L.shape
    if edges is None and widths is None:
        width = int(WIDTH if width is None else width)
        nb = n_bands(nc, width)
        if nb % group:
            raise ValueError(f"{nb} bands is not a multiple of mid/side group {group}")
    else:
        if widths is None:
            widths = np.diff(np.asarray(edges, np.int64))
        else:
            widths = np.asarray(widths, np.int64).reshape(-1)
        nb = int(widths.size)
    nb = int(nb)
    ng = (nb + group - 1) // group
    if base is None:
        base = ms_mask(L, R, width, quiet=quiet, group=group, edges=edges, widths=widths)
    base = np.asarray(base, np.uint8).reshape(nfr, nb)
    geo = {"edges": edges, "widths": widths}
    cache = {} if cache is None else cache

    def frame_cost(f, groups):
        key = (f, tuple(int(v) for v in groups))
        hit = cache.get(key)
        if hit is not None:
            return hit
        row = _ms_row_from_groups(groups, nb, group)
        left = L[f:f + 1]
        right = R[f:f + 1]
        if np.any(row):
            M, S = st.ms_rotate(left, right, row[None, :], width, **geo)
        else:
            M, S = left, right
        recs = []
        bits = 0
        for ci, Ar in enumerate((M, S)):
            Adb = 20.0 * np.log10(np.maximum(np.abs(Ar), 1e-30))
            thr = r3.threshold_dbfs(Adb, sr, nc, psycho=psycho)
            tns_k = None
            if tns_order is not None:
                tns_k, thr_coded, _hot = tns_prepare(Ar, Adb, thr, sr,
                                                     order=tns_order, gate=tns_gate)
                if thr_coded is not None:
                    thr = thr_coded
                tns_k = tns_k[:1]
            _p, rec, cost = encode_channel(
                Ar, sr, budget, psycho=psycho, want_cost=True, fill=fill, mode=mode,
                shape=shape, A_db=Adb, thr=thr, pvq=pvq, pvq_cap=pvq_cap,
                pvq_compact=pvq_compact, pvq_refine=pvq_refine, rank=rank, fold=fold,
                sblock=sblock, ms=(row[None, :] if ci == 0 else None), tns=tns_k)
            recs.append(rec)
            bits += int(cost.sum())
        if np.any(row):
            rl, rr = st.ms_unrotate(recs[0], recs[1], row[None, :], width, **geo)
        else:
            rl, rr = recs
        err = float(np.sum((rl - left) ** 2) + np.sum((rr - right) ** 2))
        out = (err, float(bits))
        cache[key] = out
        return out

    base_groups = [_ms_groups_from_row(base[f], nb, group) for f in range(nfr)]
    if lam is None:
        if lam_factor is None:
            lam = 1.1 / (float(budget) * float(budget))
        else:
            D0 = 0.0
            B0 = 0.0
            for f in range(nfr):
                e, b = frame_cost(f, base_groups[f])
                D0 += e
                B0 += b
            lam = float(lam_factor) * (D0 / max(B0, 1.0))
    else:
        lam = float(lam)

    rows = []
    for f in range(nfr):
        gs = base_groups[f].copy()
        e, b = frame_cost(f, gs)
        best = e + lam * b
        for _ in range(int(max_sweeps)):
            changed = False
            for gi in range(ng):
                cand = gs.copy()
                cand[gi] ^= 1
                ee, bb = frame_cost(f, cand)
                val = ee + lam * bb
                if val < best - 1e-15:
                    best = val
                    e, b = ee, bb
                    gs = cand
                    changed = True
            if not changed:
                break
        rows.append(_ms_row_from_groups(gs, nb, group))
    return np.stack(rows).astype(np.uint8)


# ------------------------------------------------------- prediction filter (header bit 11)
# This is the whole encoder-side decision about the frequency-axis prediction filter: what to fit,
# which frames may pay for it, and what threshold a frame that takes it has to be coded against.
# It lives in one place because the alternative is what happened the first time round - the ceiling
# lived in `encode_channel`, the fit lived in a probe, the threshold shift lived in a third file,
# and one of those three was reading a threshold that had already been shifted for the response.
#
# The rule the frame gate implements is the mask's own claim, read back at the response: the
# decoder puts this frame's quantisation error through 1/A, so an error of N dB arrives as
# N - response dB of audio. Where response is negative that is an amplification, and the amplification
# is only free where the mask was already hiding something at least that deep. Where there is nothing
# to hide, the filter is not shaping noise, it is raising the noise floor, and no amount of rate
# search makes that cheaper.


def tns_affordable(A_db, thr, k, n_coef, margin=None, mode="band"):
    """Which frames this file's filter is safe to run, given this frame's own mask.

    The claim being read is a *protection*, not a depth: at bin k the mask sits `thr[k] - A_db[k]`
    decibels above that bin's own level, so where that number is positive something else is hiding
    the bin and any noise that arrives there is covered. Where it is negative the bin is masking
    itself and the codec is keeping it under the mask by spending bits, and a lift there is not
    free. `margin` is what is allowed for nothing, in dB: the fit is only accurate to a few dB, and
    a rule that measures a 1 dB lift as dangerous buys no safety, it only removes work.

    `mode` is which aggregation the claim is read through: `band` asks it once per band, of that
    band's biggest lift and its least protected bin; `bin` asks it bin by bin; `flat` ignores the
    mask and reads the boost ceiling, which is what a file with no psycho mask (`--blind`) falls
    back to. `band` and `bin` are the same arithmetic seen through two different lenses, and they
    differ on the frames where a band contains both a masked valley and a loud bin that is not.
    """
    if mode == "flat" or thr is None:
        # Rejected, not accepted: every branch of this says "this frame cannot pay", and a rule that
        # answered the other question would switch the feature on exactly where it is dangerous.
        return st.tns_boost_db(k, n_coef) > (r3.TNS_MAX_BOOST_DB if margin is None else margin)
    margin = r3.TNS_BAND_MARGIN_DB if margin is None else float(margin)
    lift = np.maximum(-st.tns_response_db(k, n_coef), 0.0)
    protected = np.asarray(thr, np.float64) - np.asarray(A_db, np.float64)
    L3 = band_stack(lift, WIDTH)
    P3 = band_stack(protected, WIDTH)
    if mode == "band":
        need = st.band_padded_max(L3, BW)
        have = np.maximum(st.band_padded_min(P3, BW), 0.0)
        return np.any(need > have + margin, axis=1)
    if mode == "bin":
        keep = np.ones(L3.shape, bool)
        if BW is not None:
            col = np.arange(L3.shape[-1])
            keep = col < np.asarray(BW, np.int64)[None, :]
        return np.any(keep & (L3 > np.maximum(P3, 0.0) + margin), axis=(1, 2))
    raise ValueError(f"unknown prediction-filter gate {mode!r}")


def tns_prepare(A, A_db, thr, sr, order=None, mode=None, smooth=None, taper=None,
                gain_db=None, margin=None, gate=None):
    """Fit this channel's filter, drop the frames that cannot pay for it, and shift its threshold.

    Returns `(k, thr_coded, hot)`: the per-frame quantised coefficients the writer will emit, the
    threshold the allocation should rank this channel's bins against (None when there is no mask to
    shift), and which frames were switched off. An all-zero row is the same statement to both sides
    as no filter at all, so an off frame costs one bit and buys back the frame it had before.

    The gate runs *before* the shift is folded in, on the mask the audio really has. That order is
    not a detail: a gate that reads the shifted threshold is comparing a lifted noise floor against
    a threshold that already accounts for the lift, which is the same statement twice and comes out
    as a rule that never rejects anything.
    """
    order = r3.TNS_ORDER if order is None else int(order)
    mode = r3.TNS_MODE if mode is None else mode
    smooth = r3.TNS_SMOOTH if smooth is None else int(smooth)
    taper = r3.TNS_TAPER if taper is None else taper
    gain_db = r3.TNS_PRED_GAIN_DB if gain_db is None else float(gain_db)
    k, _gain = r3.tns_analysis(A, order, mode=mode, taper=taper, min_gain_db=gain_db,
                               smooth=smooth)
    k, _cnt = st.tns_quantise(k, order=order)
    n_coef = A.shape[1]
    hot = tns_affordable(A_db, thr, k, n_coef, margin=margin,
                         mode="flat" if thr is None else (gate or "band"))
    if np.any(hot):
        k = k.copy()
        k[hot] = 0.0
    thr_coded = None if thr is None else np.asarray(thr, np.float64) + st.tns_response_db(k, n_coef)
    return k, thr_coded, hot


def tns_field_bits_all(tns_all, order):
    """What `--tns` costs in the file: the coefficient fields, over every frame of every channel.
    It is priced here, and not after the fact, because side info that is not counted is side info
    that gets called free, which is the one thing the budget model is not allowed to do."""
    return sum(st.tns_field_bits(k, order) for k in tns_all if k is not None)


def encode_channel(A, sr, budget, psycho, want_cost=False, fill=True, mode="safe",
                   shape=False, build_recon=True, A_db=None, thr=None,
                   pvq=False, pvq_cap=0, progress=None, ms=None, sblock=st.SHAPE_BLOCK,
                   pvq_compact=False, pvq_refine=False, rank=False, fold=False, plan=None,
                   tns=None, floor_db=None):
    """
    Returns (payload, recon), where recon is built by the shared reconstruct_bands - the same
    code the decoder will run - so the encoder's quality number is the decoder's, not the
    encoder's opinion of it.

    fill turns the dead-band noise fill on or off, and mode says which way it is levelled. It is
    an argument rather than a constant because it changes the sound: the encoder must measure the
    quality of the audio it will actually deliver, and an ES measured without the fill would be
    a claim about a file that does not exist. The words used for synthesis and the words written
    to the payload are the same object, so that cannot come apart.

    shape adds the fifth field on the dead bands above SHAPE_F0. A block of those bands is
    noise at the block's own energy when the bands are dense and the block is close to the
    rest of the frame, so treble a small mantissa budget never opens is still in the file.
    A partial, or a block that is only a little energy, is sent as silence rather than smeared
    across the block. The words are side info. They are not taken out of the mantissa budget,
    and a band the allocator did open is left as coefficients.

    pvq gives every live band one gain and one shape. The gain is the band's
    energy, and the shape is a pyramid over all of its bins, with as many pulses
    as that band's depth can hold. A band the allocator left closed is still
    fill or shape. pvq_cap limits pulses in one band. 0 leaves the count to the
    depth. The decoder never sees the cap.

    pvq_compact writes the pyramid field without the pulse count and without the gain's fixed top
    bit (st.PVQ_COMPACT_FLAG). It changes both what is transmitted and what is decided: the depth
    auction prices the actual compact field, so at a fixed byte budget it can buy a deeper shape
    than the old field affords. At the same depth map the reconstructed samples are the same
    samples, in fewer bits. It cannot be used with pvq_cap, because a cap is a second input to the
    count and the whole field rests on both
    sides deriving that count from what the file already says. That is said out loud rather than
    quietly ignored: a stream whose band counts are only knowable to the machine that wrote them is
    not a stream.

    rank range-codes the pyramid shape indexes (st.RANK_FLAG) instead of writing each at the
    fixed ceil(log2 count(n,K)) width. The adaptive model is this channel's state - created
    here, carried across its frames, and discarded with the payload - because the decoder
    rebuilds it the same way from the same symbols and no model is ever sent. It changes
    only the bits, not a sample: at one depth map the reconstruction is the compact field's.

    tns, when set, is the per-frame quantised reflection coefficients this file's prediction
    filter was fitted to: (nfr, order), with an all-zero row meaning the frame was not filtered.
    The frame writes them and the reconstruction runs their inverse, so the same call that sizes
    the payload also says what the decoder will hear. The prediction itself is the caller's - see
    `tns_prepare` - because the levels and the threshold the allocation ranks are decided from,
    and those belong to the audio, not to the residual.

    build_recon is what the quality number is for. The payload does not need the samples, so a
    rate search that is still moving the budget skips them and builds them once, on the budget
    it keeps. A_db and thr, when the caller already computed them, are the allocation's own
    numbers: the fill ceiling is that threshold, and a second mask would be the same work again.

    progress, when set, is called once per planning chunk and once per frame after that frame is
    written. The CLI uses it for the status line. Callers that do not care pass nothing and get no
    extra work.

    plan, when set, is called as `plan(label, steps)` at the start of each planning stage. `steps`
    is how many progress units that stage advances, so the CLI can put the work in the bar total
    instead of leaving the bar frozen while every frame of the channel is prepared.

    ms is the per-band mask for this channel, or None. Only channel 0 carries it, ahead of
    each frame. None leaves the payload identical to a file with the flag clear.

    fold replaces the dead-band noise floor in the reconstruction with band folding
    (FOLD_FLAG): the same fill words, the same payload bytes, but the decoder builds the high
    bands from the longest live run below the crossover instead of white noise. Passed to the
    shared reconstruct_bands so the encoder's ES is the sound the decoder will produce.
    """
    nfr, nc = A.shape
    nb = n_bands(nc, WIDTH)
    if pvq_compact and not pvq:
        raise ValueError("the compact pyramid field is a pyramid field: with pvq off there is "
                         "nothing to write compactly")
    if pvq_compact and pvq_cap:
        raise ValueError(f"a pulse cap of {pvq_cap} and the compact pyramid field cannot share a "
                         f"file: the compact field derives each band's pulse count from its own "
                         f"depth, and a cap is a number the decoder is never told. Use "
                         f"--no-pvq-compact to cap pulses")
    if rank and not pvq:
        raise ValueError("the rank-coded segment is a pyramid field: with pvq off there is "
                         "no shape index to range-code")
    if ms is not None:
        ms = np.asarray(ms, np.uint8)
        if ms.shape != (nfr, nb):
            raise ValueError(f"mid/side mask is {ms.shape}, expected {(nfr, nb)}")
    # The filler is not a masking question any more: it fills a dead band at that band's own
    # energy, whatever the mask says is hideable there. So the run law and the shape word both
    # read levels, and the only thing that still wants a threshold is the allocation itself -
    # `run_cap` below, and pyramids. What the filler then costs in audibility is measured, not
    # assumed, by fill_audit.py against rsc3_ear.py.
    run_cap = fill and mode == "safe"
    if tns is not None:
        # The filter's own order is the array's row length, so there is nothing for the caller to
        # restate and nothing for it to get wrong.
        tns = np.atleast_2d(np.asarray(tns, np.float64))
        if tns.shape[0] == 1 and nfr != 1:
            tns = np.repeat(tns, nfr, axis=0)
        if tns.shape[0] != nfr:
            raise ValueError(f"prediction filter is {tns.shape[0]} rows, expected {nfr}")
        A_audio = A
        # The frame is filtered with what it was told to carry, and nothing here second-guesses it.
        # Whether the inverse filter is affordable is decided by `tns_frame`, which is the only path
        # that has the mask, the fit and the threshold shift in one place. An encoder that gates here
        # would be reading a threshold that has already been shifted for the response, and that is
        # how a gate ends up comparing the wrong two numbers to each other.
        A = st.tns_predict(A, tns)
        # The threshold that belongs with a filtered frame is thr_audio + response, and it is the
        # caller's to pass, not this function's to add. Both halves of the claim are the same
        # arithmetic: the inverse filter puts this bin's error across its neighbours' audio, so a
        # mask that hid audio at T dB hides the residual at T + response dB. But adding it here
        # means a caller that already shifted it pays twice, and a caller that wants to measure the
        # shift cannot opt out of it, which is how an arm gets a wrong answer and keeps it. So the
        # shift lives with whoever decides to filter, and what arrives here is what gets used.
        # A_db now describes the residual, because that is what is being quantised. An A_db the
        # caller computed from the audio is the wrong picture of the coded frame, so the level the
        # allocator reads is recomputed here rather than trusted.
        A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    if A_db is None and thr is not None:
        A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    if plan is not None:
        plan("alloc", 1)
    bits = band_bits(A, sr, budget, psycho, A_db=A_db,
                     thr=thr if (pvq or run_cap or thr is not None) else None,
                     pvq=pvq, pvq_compact=pvq_compact, floor_db=floor_db)
    if progress is not None:
        progress()
    A3 = band_stack(A, WIDTH)
    A3_lvl = band_stack(A if tns is None else A_audio, WIDTH)
    E_all = st.band_exponents(A3)
    if pvq:
        # A pyramid band writes no mantissas. Placing every live band of the
        # channel in one pass is the same greedy score as one band at a time.
        # One band at a time was a fresh NumPy call per band, which is where a
        # loud file spent the encode.
        M_all = np.zeros(A3.shape, np.int64)
        ff, jj = np.nonzero(bits > 0)
        if plan is not None:
            # One unit per frame of writing, so planning and writing share the bar in roughly
            # the proportion of time they take on a long file.
            plan("pvq", nfr)
        if progress is None:
            pvq_progress = None
        elif plan is None or not ff.size:
            def pvq_progress(rows):
                progress()
        else:
            state = [0, 0]

            def pvq_progress(rows, total=ff.size, frames=nfr, state=state, cb=progress):
                state[0] += int(rows)
                units = (state[0] * frames) // total
                delta = units - state[1]
                if delta:
                    state[1] = units
                    cb(delta)
        recs_all, pulses_all, E_all = st.plan_pvq_frames(
            A3, E_all, bits, k_cap=pvq_cap, synth=build_recon, W=BW, refine=pvq_refine,
            progress=pvq_progress)
        if plan is not None and not ff.size and progress is not None:
            progress(nfr)
    else:
        M_all = st.quantise_bands(A3, E_all, bits)
        recs_all = None
        pulses_all = None
    fill_steps = int(bool(fill or shape)) + int(bool(shape)) + int(bool(fill))
    if plan is not None and fill_steps:
        plan("fill", fill_steps)
    # The level words come from the audio, not the residual, and that is what keeps them meaning
    # what they meant before a filter existed: a band's word is that band's own energy, which is
    # what the ear is told, and what the floor drawn onto the filtered frame has to land under.
    lvl = st.band_fill_level(A3_lvl, W=BW) if (fill or shape) else None
    if (fill or shape) and progress is not None:
        progress()
    caps = lvl if fill else None
    reg = st.shape_reg(sr, 2 * nc, WIDTH, edges=EDGES) if shape else None
    shapes = st.shape_window(lvl, bits, reg, sblock) if shape else None
    if shape and progress is not None:
        progress()
    # The fill words are a pure function of this frame's dead runs and its own ceilings, so
    # they can be computed for every frame before the loop instead of inside it. Nothing here
    # decides anything: it is the same level and slope the per-frame call would have returned.
    words_all = st.run_fill_words_all(caps, bits, mode) if fill else None
    if fill and progress is not None:
        progress()
    if plan is not None:
        plan("", 0)
    recon = np.zeros((nfr, nc)) if build_recon else None
    w = st.Writer()
    rank_model = st._RankModel() if rank else None
    prev_E = np.zeros(nb, np.int64)
    prev_b = np.zeros(nb, np.int64)
    cost = np.zeros(6, np.int64) if want_cost else None

    for f in range(nfr):
        b = bits[f]
        E = E_all[f]
        mant = M_all[f]
        words = words_all[f] if fill else None
        sf = shapes[f] if shape else None
        recs = None
        pulses = None
        if pvq:
            # E on a pyramid band is already the band-energy exponent. That is
            # the exponent the decoder multiplies q by, so the stored scale and
            # the gain are the same number.
            recs = recs_all[f]
            pulses = None if pulses_all is None else pulses_all[f]
        if build_recon:
            sw = st.shape_expand(sf, b, reg, sblock) if shape else None
            recon[f] = band_unstack(
                st.reconstruct_bands(E, b, mant, words, f, pad_width(WIDTH), shape=sw,
                                     pulses=pulses, fold=fold, widths=BW,
                                     tns=None if tns is None else tns[f]), WIDTH)

        # Channel 0 only, ahead of the frame, so channel 1 keeps the old grammar.
        # The bits sit in the depth bucket: the drift check sums the buckets.
        spent = st.write_ms(w, ms[f]) if ms is not None else 0
        if tns is not None:
            spent += st.write_tns(w, tns[f], st.tns_order(2 * nc))
        E, field = st.write_frame(w, E, b, mant, prev_E, prev_b, WIDTH,
                                  fill=words, shape=sf, pvq=recs, pvq_compact=pvq_compact,
                                  W=BW, rank=rank, rank_model=rank_model)
        if want_cost:
            cost += np.array(field, np.int64)
            cost[1] += spent
        prev_E, prev_b = E, b
        if progress is not None:
            progress()

    if want_cost:
        return w.done(), recon, cost
    return w.done(), recon


def main():
    # argparse pushes every help string it prints through `%`-formatting, so a literal percent in
    # one has to be written %%. That is not a style note: one unescaped percent in a number quoted
    # here made `--help` raise TypeError, and `--help` is the entry point this encoder's usage is
    # documented by.
    ap = argparse.ArgumentParser(description="RSC3 encoder (MDCT block transform + waterfill)")
    ap.add_argument("input", help="input .wav")
    ap.add_argument("-o", "--output", default=None)
    ap.add_argument("--bitrate", type=float, default=128.0,
                    help="kbit/s per channel of the file. The waterfill's plane count is "
                         "chosen so the written fields come out near this rate. "
                         "Ignored when --budget is set")
    ap.add_argument("--budget", type=int, default=None,
                    help="waterfill bit-planes per frame, used as given. One plane is not "
                         "one file bit: a band codes every bin at its loudest depth, and "
                         "side info is extra. Overrides --bitrate")
    ap.add_argument("--reservoir", dest="reservoir", action="store_true", default=False,
                    help="spend the file's budget unevenly across its frames. One price is "
                         "charged to the whole file and a frame buys planes for as long as its "
                         "own prices clear it, so quiet frames pay and loud frames collect. The "
                         "plane counts that comes out of are per frame, which is grammar the "
                         "stream already has, so the decoder does not change. It is worth a lot "
                         "on sparse material at low rate and about nothing at high rate, so it "
                         "is off by default")
    ap.add_argument("--reservoir-floor", type=int, default=1, dest="reservoir_floor", metavar="N",
                    help="planes guaranteed to every frame under --reservoir. A frame left with "
                         "nothing to buy and nothing live to fold decodes to silence, and this is "
                         "what stops that: on the files measured it costs under 0.03 dB and turns "
                         "every hole off. 0 turns the guard off")
    ap.add_argument("--ceiling", type=float, default=1.0,
                    help="if the decoded peak sits above this, store the gain that puts it "
                         "there. Measured per file, not a fixed pad. 0 leaves the level alone")
    ap.add_argument("--blind", action="store_true",
                    help="disable frequency masking; bits follow level against a flat floor")
    ap.add_argument("--temporal-mask", type=float, default=0.0, metavar="DB", dest="temporal",
                    help="lower the mask DB on a frame that just took a step up in energy, and on "
                         "the frame leading into it, so a transient is allowed to buy bits the "
                         "frame's own masking would have refused it. 0 (default) is the shipped "
                         "mask, and an old file's decisions stay reproducible. Encoder only: "
                         "nothing about it reaches the stream")
    ap.add_argument("--fill", dest="fill", action="store_true", default=True,
                    help="fill dead bands with level-coded noise (default, and the default rate "
                         "the header says)")
    ap.add_argument("--no-fill", dest="fill", action="store_false",
                    help="do not draw the dead-band noise floor. Fold is on by default, so the "
                         "level field is still carried for the fold's amplitude correction and "
                         "nothing is drawn as noise; pair with --no-fold for the previous silent "
                         "bit map, byte for byte")
    ap.add_argument("--fill-mode", choices=("safe", "mean"), default="safe",
                    help="safe (default) levels each run as loud as ITS OWN MASK allows, so "
                         "nothing measured is above the audibility floor; mean levels the run "
                         "at its own energy, which is louder and airier and, measured, lands "
                         "about one band in five above the mask")
    shape = ap.add_mutually_exclusive_group()
    shape.add_argument("--fill-shape", dest="fill_shape", action="store_true",
                       help="give dense dead bands above the shape cutoff a level word of their "
                            "own instead of the one word a whole run shares, so the noise can "
                            "follow the mask's curve (the default whenever fill is on). A dead "
                            "band's word is capped at what its own quietest bin can hide, not at "
                            "the band's energy: uncapped, measured through files, 35.9%% of the "
                            "bins it filled sat above the mask that was supposed to hide them. "
                            "Side info, not mantissa bits")
    shape.add_argument("--no-fill-shape", dest="fill_shape", action="store_false",
                       help="leave the dead bands in the shape region to the flat run word, which "
                            "is what every file wrote before this field existed. Ignored while "
                            "--fold is on, where the shape field carries the per-band levels the "
                            "fold scales to (no noise is drawn)")
    ap.set_defaults(fill_shape=None)
    fold = ap.add_mutually_exclusive_group()
    fold.add_argument("--fold", dest="fold", action="store_true",
                      help="replace the dead-band noise floor with band folding: the high bands "
                           "above the crossover take the whitened spectral texture of the longest "
                           "contiguous live run below it, mirrored up with deterministic per-bin "
                           "phase and a continuous gain envelope from the fill level words. It "
                           "changes what the decoder reconstructs without changing the payload "
                           "bytes - same grammar, same fields, same rate - so the file says so with "
                           "FOLD_FLAG. On by default, independent of fill: with --no-fill the level "
                           "field stays for the amplitude correction while no noise is drawn, and "
                           "the per-band shape field stays on as the fold's level field even if "
                           "--no-fill-shape is passed")
    fold.add_argument("--no-fold", dest="fold", action="store_false",
                      help="draw the dead bands as white noise at their level words, which is what "
                           "every file before FOLD_FLAG decoded to. With --no-fill too, the old "
                           "silent bit map byte for byte")
    ap.set_defaults(fold=None)
    ap.add_argument("--band-width", dest="band_width",
                    default="auto",
                    help="bins per scalefactor band. auto (default) is 32, or 64 when the frame "
                         "budget is so small the fields would be the file, which halves the scale "
                         "and mask fields against 16 and spends the saving on coefficients, where "
                         "it buys more than the frequency resolution it gives up. 16 is what every "
                         "file before this had, for A/B against an old stream")
    ap.add_argument("--erb-mask", dest="erb_mask", action="store_true",
                    help="run the masking model in the ERB band domain instead of the bin domain: "
                         "band excitation on a one-ERB grid, asymmetric Glasberg-Moore skirts, and a "
                         "tonality offset from spectral flatness, blended with the bin mask shifted "
                         "by MASK_HYBRID_BIN_DB (+6 dB): the higher threshold of the two, so flat "
                         "noise keeps the band model and tonal peaks keep the bin model's local "
                         "maskers. There is no absolute threshold under it - a band is closed "
                         "because a louder masker is near it and not because of a loudness scale. "
                         "The allocator is untouched, since it already prices a bit as level minus "
                         "threshold, so the model spends by signal-to-masker ratio through the "
                         "fields it already writes. Encoder only, like --temporal-mask: the decision "
                         "lands in b, which is already in the file, so no header bit and no old file "
                         "moves. Combine with either geometry")
    ap.add_argument("--price-ref", dest="price_ref", type=float, default=None, metavar="SHARE",
                    help="price each band against its own long-term level instead of against "
                         "absolute dBFS, taking SHARE of that tilt off the rank. The top octaves "
                         "lose the auction by the size of the spectrum roll-off and not by the size "
                         "of their audibility, which is what the census read as bands being outbid "
                         "by 28 to 34 dB. Encoder side only, and cheap for it: the allocation is "
                         "already in the file, so the decoder never sees this, and no header bit "
                         "and no old file moves. 0.15 to 0.30 is the measured span; past 0.45 the "
                         "file starts buying treble with midband audibility. Scalar path only - "
                         "with --pvq the price goes through the auditory filter instead")
    ap.add_argument("--erb-open", dest="erb_open", type=float, default=None, metavar="DB",
                    help="partial masking for --erb-mask: no band's threshold may rise within DB "
                         "dB of that band's own power, so a band with signal in it keeps a ladder "
                         "the allocator can buy. 12-25 dB is the useful span; measured with the "
                         "mask off and full masking, a distant masker's skirt closing quiet "
                         "neighbours is what costs tonal material. Needs --erb-mask")
    ap.add_argument("--erb-bands", dest="erb_bands", action="store_true",
                    help="place the scalefactor bands on the ERB-rate axis instead of one uniform "
                         "width. The step is what a flat grid cannot buy: 32 bins are about five "
                         "critical bands wide at 600 Hz and narrower than one at 15 kHz. Measured "
                         "on _cat15.wav as +2.2 dB audible at 24 kbit/s and +1.2 dB at 32, against "
                         "the shipping grid at the same rate, and it costs nothing in the file "
                         "beyond the header bit - the decoder recomputes every edge from sr and n2. "
                         "It combines with --pvq, where each band buys its codebook in its own bin "
                         "count, and with mid/side, where the mask pools each band's own bins and "
                         "the final group may be short. Not with an explicit --band-width, which is "
                         "what the grid replaces")
    ap.add_argument("--pvq", action="store_true",
                    help="each live band is one energy and a pyramid shape over all of "
                         "its bins. Dead bands stay fill or silence. Off unless asked")
    compact = ap.add_mutually_exclusive_group()
    compact.add_argument("--pvq-compact", dest="pvq_compact", action="store_true",
                         help="write the pyramid field without the pulse count and without the "
                              "gain's fixed top bit (the default whenever --pvq is on). The count "
                              "is pvq_k_for_depth(b, width) and the top bit is always 1, so both "
                              "were bits the decoder was paid to be told rather than to work out: "
                              "107.6 b/f of gamma at 24 kbit/s on bench20, and across 47,363 "
                              "pyramid bands the placer never once stopped short of the derived K. "
                              "Measured through both CLIs on bench20, 8.4%% of the file at the same "
                              "plane count, decoding to the same samples")
    compact.add_argument("--no-pvq-compact", dest="pvq_compact", action="store_false",
                         help="send the pulse count and the whole gain, which is every file "
                              "written before this field existed, byte for byte")
    ap.add_argument("--pvq-cap", type=int, default=0,
                    help="max pulses in one band. 0 spends only the bits that "
                         "band's scalar mantissas would have used. Needs --no-pvq-compact: a cap "
                         "is a second input to the count, and the compact field is built on the "
                         "decoder deriving that count from the file alone")
    ap.add_argument("--pvq-refine", dest="pvq_refine", action="store_true",
                    help="after placing the pulses, move them until the band's shape score stops "
                         "improving: a closed loop over the same score the greedy placer climbs, "
                         "in whole-pulse moves that keep sum(abs) at the K the depth names. "
                         "Encoder-only: the field, the counts and the decoder do not know a "
                         "refined file from a placed one, so this needs no flag and old files "
                         "read unchanged. The placer's one-step-argmax misses combinations "
                         "(two mid bins beating one high bin), which is what this buys back")
    ap.add_argument("--rank", "--rank-entropy", dest="rank", action="store_true",
                    help="range-code the pyramid shape indexes instead of writing each at the "
                         "fixed ceil(log2 count(n,K)) width. A range coder over the combinadic "
                         "walk (last coordinate first, pulses remaining as the state, "
                         "frequencies conditioned on the previous frame's pulse at the same "
                         "bin, learned across the file and rebuilt by the "
                         "decoder from the same symbols) pays for the distribution the placer "
                         "actually uses - a few thousand small indexes in a codebook of up to "
                         "2**107 - rather than for the codebook. The gains and counts stay as "
                         "the compact field writes them; the indexes become one length-prefixed "
                         "segment a frame. Needs --pvq, and says so in header bit 12. The "
                         "segment is inside the budget like every other field")
    ap.set_defaults(pvq_compact=None)
    ap.add_argument("--shape-block", dest="shape_block", choices=("auto", "1", "2", "4", "8"),
                    default="auto",
                    help="bands per shape word. auto (default) is 4: one level across "
                         "1500 Hz at 24 kbit/s and 3000 Hz at 12. On 8 s of beep.wav that is "
                         "the width the rate solve can afford. 2 and 1 halve the shelf, the "
                         "solve drops a plane to pay for the words, and EAR goes the wrong "
                         "way (12 kbit/s: 5.03 at four bands, 5.32 at one; 24 kbit/s: 3.30 "
                         "and 3.54). The width goes in the header, so a decoder never has to "
                         "agree with anything the encoder decided")
    ap.add_argument("--tns", dest="tns", action="store_true",
                    help="run a linear prediction of this frame's spectrum along frequency and "
                         "code the residual, sending the filter's reflection coefficients as side "
                         "info ahead of each frame. What it buys is not more accuracy but a "
                         "different shape: the decoder's inverse filter moves the quantisation "
                         "error along the block, and the threshold that frame is coded against "
                         "comes with the response added to it, so the noise lands where the mask "
                         "was already hiding. Off unless asked, because it changes samples: a "
                         "file written with it is not a file written without it. The coefficients "
                         "are quantised before both sides run them, and a frame whose lift exceeds "
                         "what its own mask can absorb is switched off for one bit and gets back "
                         "the frame it had before. How much lift a frame needs before that happens "
                         "is r3.TNS_BAND_MARGIN_DB, and taps come from n2 (min(st.tns_order, "
                         "--tns-order)), and the side info is charged inside the budget like every "
                         "other field")
    ap.add_argument("--tns-order", dest="tns_order", type=int, default=None, metavar="TAPS",
                    help="taps per frame for --tns, capped by what a block of this length carries. "
                         "Default is r3.TNS_ORDER, which is two, and it is two because that is what "
                         "measured better than eight on every fixture tried while costing a third of "
                         "the side info: past two, the taps mostly describe the transform's own "
                         "reconstruction ripple, which the decoder reproduces whether or not it is "
                         "named")
    ap.add_argument("--tns-gate", dest="tns_gate", choices=("band", "bin"), default="band",
                    help="how --tns decides a frame cannot pay for its own filter. band (default) "
                         "reads each band's deepest masking against that band's biggest lift; bin "
                         "reads lift against masking at the same bin, so a band masked anywhere can "
                         "pay for a lift anywhere in it")
    stereo = ap.add_mutually_exclusive_group()
    stereo.add_argument("--ms", dest="ms", action="store_true",
                        help="choose a per-group mid/side mask on four-band groups, by a "
                             "rate/distortion search over the encoder's own reconstruction and "
                             "field bits (starting from the old quiet-band rule). Default for "
                             "two channels. A frame that is all one way is two bits; a mixed "
                             "frame sends one decision per group of four")
    stereo.add_argument("--no-ms", dest="ms", action="store_false",
                        help="code left and right independently, the previous stereo bitstream")
    ap.add_argument("--ms-heuristic", action="store_true",
                    help="choose mid/side with the old quiet-band rule only (a band rotates "
                         "when the quieter of mid and side is about 10 dB below the quieter of "
                         "left and right), instead of the rate/distortion group search. "
                         "Encoder only: the mask is still in the payload, so the decoder and "
                         "old files do not change")
    ap.set_defaults(ms=None)
    args = ap.parse_args()
    # Fold is the production reconstruction by default, independent of the noise-floor flag. Tying
    # it to `fill` is what made --no-fill silently turn folding off and leave the file low-bandwidth.
    if args.fold is None:
        args.fold = True
    # Fold needs the per-band level words for its amplitude correction even when the noise floor
    # is off, so fold keeps the level field in the stream and draws no noise; --no-fill --no-fold
    # stays the old silence, bit map byte for byte.
    fill_fields = args.fill or args.fold
    if args.fill_shape is False and args.fold:
        # Fold needs per-band target levels to scale each mirrored band. With the shape field off
        # the only level left is one safe run word, pinned by the quietest band in the run (often
        # the silent top band), which folds the dead high bands to silence. Keep the shape field
        # for fold as the level field, the same way --no-fill keeps the fill level field; in fold
        # mode it drives amplitudes and draws no noise.
        print("   --no-fill-shape ignored while --fold is on: the shape field is the per-band "
              "level field the fold scales to, and no noise is drawn", flush=True)
        args.fill_shape = True
    elif args.fill_shape is None:
        args.fill_shape = fill_fields
    if args.pvq_compact is None:
        args.pvq_compact = args.pvq
    elif args.pvq_compact and not args.pvq:
        print("   the compact pyramid field is a pyramid field: no --pvq, nothing to compact",
              flush=True)
        args.pvq_compact = False
    if args.pvq_compact and args.pvq_cap:
        raise SystemExit(f"--pvq-cap {args.pvq_cap} and the compact pyramid field cannot share a "
                         f"file. The compact field derives each band's pulse count from that "
                         f"band's own depth, and a cap is a number the decoder is never told, so "
                         f"the file would decode one way here and another way anywhere else. "
                         f"Add --no-pvq-compact to cap pulses")
    if args.rank and not args.pvq:
        raise SystemExit("--rank range-codes pyramid shape indexes, and with --pvq off there "
                         "is no shape index to code. Add --pvq, or drop --rank")
    # One geometry for the whole file, chosen before the rate solve so the solve and the
    # payload agree, and written to the header so the decoder reads what was written. Band width
    # belongs to that choice, and is taken below because its rule needs the sample rate.
    if args.shape_block == "auto":
        sblock = st.SHAPE_BLOCK_WIDE
    else:
        sblock = int(args.shape_block)

    x, sr = read_wav(args.input)
    nch = x.shape[1]
    n_samp = x.shape[0]
    nfr = st.frame_count(n_samp, N2)
    dur = n_samp / sr
    # The band width is the other half of that geometry, and it is already a header field, so the
    # decoder takes what is written and no format decision is hiding in it. Asked for explicitly
    # it is only checked; left to auto it is read off the frame budget, which is why it waits for
    # the sample rate.
    global WIDTH
    if args.band_width != "auto":
        w = int(args.band_width)
        if w < 1 or w > BAND_MAX:
            raise SystemExit(f"band width {w} is not between 1 and {BAND_MAX} bins, which is all "
                             f"the pyramid tables can name. The encoder would otherwise write a "
                             f"file whose shape field has no codebook")
        if (N2 // 2) % w:
            # A band is a slice of the coefficient row, so the grid has to divide it. This is the
            # reason the fitted optimum and the width actually used are different numbers: the
            # quality surface wants 25 bins at 64 kbit/s and 42 at 24 kbit/s, and 2048 = 2**11
            # coefficients divide only into powers of two, so the curve is sampled at the nearest
            # point it permits rather than followed. Measured, that costs 0.1 to 0.3 dB, which is
            # why nobody has rebuilt the grid to take an uneven last band.
            raise SystemExit(f"band width {w} does not divide {N2 // 2} coefficients into whole "
                             f"bands; this geometry takes widths that divide evenly")
        WIDTH = w
    else:
        bpf = args.budget if args.budget else args.bitrate * 1000.0 / (sr / (N2 // 2))
        WIDTH = auto_width(bpf)
    r3.BAND_WIDTH = WIDTH
    # The ERB grid is the other geometry this file can carry, and it is the one thing here that
    # cannot be expressed as a width. It replaces the flat grid rather than adjusting it, so an
    # explicit --band-width next to it is a contradiction and not a default: --band-width is what
    # every field is priced by, and ERB is what makes that number mean nothing.
    if args.erb_bands and args.band_width != "auto":
        raise SystemExit("--erb-bands and an explicit --band-width cannot share a file. The ERB "
                         "grid *is* the band geometry, and it has no single width to be given")
    geometry(N2, sr, WIDTH, erb=args.erb_bands)
    nbands = len(BW) if BW is not None else n_bands(N2 // 2, WIDTH)
    if args.erb_bands:
        print(f"   ERB-rate grid: {nbands} bands, {int(BW.min())}-{int(BW.max())} bins, "
              f"derived from {sr} Hz and n2={N2}", flush=True)
    out = args.output or (os.path.splitext(args.input)[0] + ".rsc3")
    print(f"RSC3 encode   {args.input}", flush=True)
    print(f"   {n_samp} samples  {dur:.2f}s  {sr} Hz  {nch}ch   {nfr} frames   "
          f"block {N2}  "
          + (f"ERB-rate bands x{nbands}  " if args.erb_bands
             else f"{WIDTH}-bin bands  {N2 // 2 // WIDTH} bands  "), flush=True)

    # One pass. The bar covers frame writing plus one step per channel for the error score, and
    # each channel's planning stage: one step for alloc, one unit per frame spread across the PVQ
    # chunks (so it moves while every band is being planned), and one step per fill/shape pass.
    # Planning is registered before the bar starts so the percent never has to step backwards
    # when the second channel begins its planning.
    fill_steps = (int(bool(fill_fields or args.fill_shape)) + int(bool(args.fill_shape))
                  + int(bool(fill_fields)))
    plan_per_ch = 1 + (nfr if args.pvq else 0) + fill_steps
    n_pass = nfr * nch
    bar = prog.Bar(n_pass + nch + nch * plan_per_ch, "transform")
    phase = ["encode"]

    psycho = not args.blind
    if args.erb_mask:
        if args.blind:
            raise SystemExit("--erb-mask with --blind asks for a masking model and no masking. "
                             "One or the other, not both")
        psycho = "erb"
        r3.ERB_OPEN_DB = args.erb_open
        extra = ""
        if args.erb_open is not None:
            extra += f", bands keep a {args.erb_open:.0f} dB ladder"
        print(f"   ERB-domain mask (encoder side only; nothing in the header says which model "
              f"made the decisions){extra}", flush=True)
    elif args.erb_open is not None:
        raise SystemExit("--erb-open loosens the ERB-domain mask, which --erb-mask is what runs")
    r3.TEMPORAL_MASK = float(args.temporal)
    r3.PRICE_REF_SHARE = 0.0 if args.price_ref is None else float(args.price_ref)
    if args.price_ref is not None:
        if args.pvq:
            raise SystemExit("--price-ref changes the scalar rank, and --pvq prices each band "
                             "through the auditory filter instead of through its own level. One "
                             "price model, not both")
        if args.blind:
            raise SystemExit("--price-ref with --blind still only moves the rank, so it would "
                             "work, but it is the one dial worth running against a mask")
        print(f"   price reference: {args.price_ref:.2f} of the long-term band tilt taken off the "
              f"rank (encoder side only; the allocation is what the file carries, so the decoder "
              f"never sees this)", flush=True)
    if args.ms is None:
        args.ms = nch == 2
    if args.ms and nch != 2:
        print("   mid/side needs two channels; leaving them independent", flush=True)
        args.ms = False
    A_all = []
    for c in range(nch):
        A_all.append(r3.amplitude(r3.analyse(x[:, c], N2)[0], N2))
        bar.pump()
    tns_fit_order = None
    if args.tns:
        tns_fit_order = min(st.tns_order(N2), r3.TNS_ORDER if args.tns_order is None
                            else int(args.tns_order))
        if tns_fit_order < 1:
            raise SystemExit("--tns-order has to be at least 1")
    # Rotate before the mask and the rate solve. Waterfill, fill, shape, and
    # the pyramid then see the channels the file actually stores. An all-clear
    # mask leaves the spectra alone and the flag clear, so that file stays the
    # old independent bitstream.
    ms_rows = None
    ms_all = [None] * nch
    if args.ms:
        if A_all[0].shape != A_all[1].shape:
            raise ValueError("the two channels do not share a spectrum shape")
        base_ms = ms_mask(A_all[0], A_all[1], WIDTH, edges=EDGES, widths=BW)
        if args.ms_heuristic:
            ms_rows = base_ms if np.any(base_ms) else None
        else:
            if args.budget is not None:
                search_budget = int(args.budget)
            else:
                # The search compares masks at one fixed plane count, while the bitrate
                # solve needs a mask first. Price the heuristic mask once (silently) to get
                # the plane count the search and final solve aim for; after the search the
                # chosen mask is priced again below and may move that count.
                if np.any(base_ms):
                    R0, R1 = st.ms_rotate(A_all[0], A_all[1], base_ms, WIDTH,
                                          edges=EDGES, widths=BW)
                    ms0 = base_ms
                else:
                    R0, R1 = A_all[0], A_all[1]
                    ms0 = None
                pair0 = [R0, R1]
                prep0 = []
                for A in pair0:
                    Adb0 = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
                    prep0.append((Adb0, r3.threshold_dbfs(Adb0, sr, A.shape[1],
                                                          psycho=psycho)))
                tns0 = [None, None]
                if tns_fit_order is not None:
                    for ci, (A, (Adb0, th0)) in enumerate(zip(pair0, prep0)):
                        k0, th_on, _hot = tns_prepare(A, Adb0, th0, sr,
                                                      order=tns_fit_order, gate=args.tns_gate)
                        tns0[ci] = k0
                        if th_on is not None:
                            prep0[ci] = (Adb0, th_on)
                search_budget = plane_budget_for(
                    pair0, prep0, sr, args.bitrate * 1000.0 / (sr / (N2 // 2)),
                    fill_fields, args.fill_shape, args.fill_mode, args.pvq, psycho,
                    ms_all=[ms0, None], sblock=sblock, pvq_compact=args.pvq_compact,
                    tns_all=tns0, rank=args.rank)
            bar.set_label("mid/side")
            ms_cand = ms_mask_rdo(
                A_all[0], A_all[1], sr, search_budget, width=WIDTH, edges=EDGES, widths=BW,
                psycho=psycho, fill=fill_fields, shape=args.fill_shape, mode=args.fill_mode,
                pvq=args.pvq, pvq_cap=args.pvq_cap, pvq_compact=args.pvq_compact,
                pvq_refine=args.pvq_refine, rank=args.rank, fold=args.fold, sblock=sblock,
                tns_order=tns_fit_order, tns_gate=args.tns_gate, base=base_ms)
            ms_rows = ms_cand if np.any(ms_cand) else None
        if ms_rows is not None:
            A_all[0], A_all[1] = st.ms_rotate(A_all[0], A_all[1], ms_rows, WIDTH,
                                               edges=EDGES, widths=BW)
            ms_all[0] = ms_rows
        else:
            if args.ms_heuristic:
                print("   mid/side left off: no band got quieter that way", flush=True)
            else:
                print("   mid/side left off: the search kept every group independent",
                      flush=True)
    bar.set_label("mask")
    # One mask per channel. The fill ceiling is that threshold, not a second model.
    prepared = []
    for A in A_all:
        Adb = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
        prepared.append((Adb, r3.threshold_dbfs(Adb, sr, A.shape[1], psycho=psycho)))
        bar.pump()
    # The prediction filter, if asked for. It is decided once, on the mask the audio really has,
    # and then read unchanged by the rate solve and by the encode, so a file's decision about its
    # own filter cannot move as the plane count moves. The threshold that channel is coded against
    # is replaced here rather than in the encoder, because the response is the encoder's business
    # and the encoder is a function that may be called by anything.
    tns_all = [None] * nch
    tns_info = None
    tns_on = False
    if args.tns:
        order = tns_fit_order
        bar.set_label("prediction filter")
        # The shifted thresholds go into `prepared` and are read by both the rate solve and the
        # encode, so they have to come back out again if the feature turns itself off. A threshold
        # that has been shifted for a response that is never written is a mask nobody asked for.
        prepared0 = list(prepared)
        for ci, (A, (Adb, th)) in enumerate(zip(A_all, prepared)):
            k, th_on, _hot = tns_prepare(A, Adb, th, sr, order=order, gate=args.tns_gate)
            tns_all[ci] = k
            if th_on is not None:
                prepared[ci] = (Adb, th_on)
            bar.pump()
        enabled = np.concatenate([st.tns_enabled(k) for k in tns_all])
        if not np.any(enabled):
            print("   prediction filter left off: not one frame could pay for its own filter",
                  flush=True)
            tns_all = [None] * nch
            prepared[:] = prepared0
        else:
            tns_on = True
            tns_info = (order, float(100.0 * enabled.mean()))
            # The field is written with the tap count the frame's coefficient count can carry, not
            # with the fit's tap count, so that is the number this has to price. A fit of two taps in
            # a block that derives eight still spends the wider count field, and reporting the
            # narrower one would make the side info look cheaper here than the drift check says it
            # is. (The drift check is the authority; this line is its receipt.)
            field_order = st.tns_order(N2)
            print(f"   frequency-axis prediction: {order} taps, "
                  f"{tns_info[1]:.0f}% of frames filtered, "
                  f"{tns_field_bits_all(tns_all, field_order) / (nfr * nch):.1f} b/f of side info "
                  f"(charged inside the budget)", flush=True)
    # Hop is N2/2. --bitrate is file bits per second, and the plane count is whatever
    # makes the written fields add up to that. --budget skips the conversion.
    frate = sr / (N2 // 2)
    if args.reservoir and args.pvq:
        raise SystemExit("--reservoir is a scalar waterfill dial. Pyramid bands are priced per "
                         "auditory filter and not per bit-plane, so there is no file-wide price to "
                         "charge them at. Drop --reservoir, or drop --pvq.")

    def flat_bits(budget):
        """Bits this file would write at a flat plane count, across all channels."""
        return sum(_price_bpf(A, Adb, thr, sr, budget, fill_fields, args.fill_shape,
                              args.fill_mode, sblock=sblock, pvq_compact=args.pvq_compact,
                              ms=ms, tns=tns) * A.shape[0]
                   for A, (Adb, thr), ms, tns in zip(A_all, prepared, ms_all, tns_all))

    if args.budget is None:
        bar.set_label("rate")
        target_bpf = args.bitrate * 1000.0 / frate
        if args.reservoir:
            chosen = reservoir_budget_for(A_all, prepared, sr, target_bpf * nfr * nch,
                                          args.reservoir_floor, fill_fields, args.fill_shape,
                                          args.fill_mode, psycho, ms_all=ms_all,
                                          progress=bar.pump, sblock=sblock,
                                          pvq_compact=args.pvq_compact, tns_all=tns_all)
        else:
            chosen = plane_budget_for(A_all, prepared, sr, target_bpf, fill_fields,
                                      args.fill_shape, args.fill_mode, args.pvq, psycho,
                                      ms_all=ms_all, progress=bar.pump, sblock=sblock,
                                      pvq_compact=args.pvq_compact, tns_all=tns_all,
                                      rank=args.rank)
    elif args.reservoir:
        # Same file, spread out. The target is what the flat dial spends this budget for, so
        # --budget N --reservoir moves the same N planes' worth of bits between frames and does
        # not quietly change the rate on the way.
        bar.set_label("rate")
        chosen = reservoir_budget_for(A_all, prepared, sr, flat_bits(args.budget),
                                      args.reservoir_floor, fill_fields, args.fill_shape,
                                      args.fill_mode, psycho, ms_all=ms_all, progress=bar.pump,
                                      sblock=sblock, pvq_compact=args.pvq_compact,
                                      tns_all=tns_all)
    else:
        chosen = args.budget

    # A reservoir's dial is not one number, so anything that has to name the rate uses the mean of
    # what each frame bought. That includes the header's budget field, which the decoder prints and
    # reads nothing out of, and it is why a spread file still says what it is worth.
    spread = isinstance(chosen, list)
    budget_field = (int(round(float(np.mean([float(np.mean(j)) for j in chosen]))))
                    if spread else int(chosen))
    if spread:
        per = np.concatenate([j.reshape(-1) for j in chosen])
        print(f"   bit reservoir: one price across the file, {int(round(per.mean()))} planes per "
              f"frame on average ({int(per.min())}..{int(per.max())}), "
              f"{int(round(args.reservoir_floor))} guaranteed, "
              f"{int((per == 0).sum())} of {per.size} channel-frames left with nothing", flush=True)

    def run(budget):
        payloads, recons, costs = [], [], []
        for ci, (A, (Adb, th)) in enumerate(zip(A_all, prepared)):
            prefix = (f"{phase[0]}  ch {ci + 1}/{nch}" if nch > 1 else phase[0])

            def plan(label, steps=0, prefix=prefix):
                bar.set_label(f"{prefix}  {label}" if label else prefix)

            if nch > 1:
                bar.set_label(prefix)
            p, rc, cost = encode_channel(A, sr, budget[ci] if isinstance(budget, list) else budget,
                                         psycho=psycho,
                                         want_cost=True, fill=fill_fields,
                                         mode=args.fill_mode, shape=args.fill_shape,
                                         A_db=Adb, thr=th,
                                         pvq=args.pvq, pvq_cap=args.pvq_cap,
                                         progress=bar.step, plan=plan, ms=ms_all[ci],
                                         sblock=sblock,
                                         pvq_compact=args.pvq_compact,
                                         pvq_refine=args.pvq_refine, rank=args.rank, fold=args.fold,
                                         tns=tns_all[ci])
            payloads.append(p)
            recons.append(rc)
            costs.append(cost)
        kbps = sum(len(p) for p in payloads) * 8.0 / dur / 1000.0
        return payloads, recons, kbps, np.sum(costs, axis=0) / nch, [
            abs(int(c.sum()) - len(p) * 8) for c, p in zip(costs, payloads)]

    try:
        phase[0] = f"encode  {budget_field} b/f" + (" spread" if spread else "")
        bar.set_label(phase[0])
        payloads, recons, kbps, cost, drift = run(chosen)
        if ms_rows is not None:
            recons[0], recons[1] = st.ms_unrotate(recons[0], recons[1], ms_rows, WIDTH,
                                                   edges=EDGES, widths=BW)

        # quality of the decoded file, measured on the reconstruction the decoder will produce.
        # The playback gain is applied later, at the samples, and is kept out of this number:
        # a pure level offset caps ES at the size of the offset.
        lo_i = 3 * N2
        err = 0.0
        sig = 0.0
        peak = 0.0
        bar.set_label("measuring")
        for c, rc in enumerate(recons):
            y = r3.synthesise(rc * (N2 / 4.0), N2, n_samp)
            bar.step()
            peak = max(peak, float(np.max(np.abs(y))))
            ref = x[lo_i:-N2, c]
            err += float(np.mean((y[lo_i:-N2] - ref) ** 2))
            sig += float(np.mean(ref ** 2))
        es = 10 * math.log10(sig / max(err, 1e-300))
        gain = st.playback_gain(peak, args.ceiling)
        bar.close()
    finally:
        bar.close()

    print(f"   budget {budget_field} b/f" + (" spread" if spread else "") +
          f"   scale {cost[0] / nfr:7.1f} b/f   "
          f"bits {cost[1] / nfr:6.1f} b/f   mantissa {cost[2] / nfr:7.1f} b/f   "
          f"fill {cost[3] / nfr:5.1f} b/f"
          + (f"   shape {cost[4] / nfr:5.1f} b/f" if args.fill_shape else "")
          + (f"   pvq {cost[5] / nfr:5.1f} b/f" if args.pvq else "")
          + "   (per channel)")
    coef_bits = cost[2] + cost[5]
    print(f"   side info is {(cost.sum() - coef_bits) / max(cost.sum(), 1) * 100:.0f}%"
          f" of the file   dead-band fill "
          f"{'on' if args.fill else ('levels for folding, no noise drawn' if args.fold else 'OFF, silence where the source had something')}"
          + (f", signal-shaped {'levels' if args.fold else 'noise'} above "
             f"{st.SHAPE_F0 / 1e3:.0f} kHz" if args.fill_shape else "")
          + (", high dead bands folded up from live content" if args.fold else "")
          + (", pyramid vectors on every live band" if args.pvq else "")
          + (", counts and gain top bits derived, not sent" if args.pvq_compact else "")
          + (", pyramid shape indexes range-coded" if args.rank else "")
          + (", mid/side mask chosen by the quiet-band rule"
             if ms_rows is not None and args.ms_heuristic else
             (", mid/side mask chosen by rate/distortion search"
              if ms_rows is not None else ""))
          + (f", frequency-axis prediction on {tns_info[1]:.0f}% of frames"
             if tns_info else "")
          + (f", mask lifted {args.temporal:.0f} dB into an attack" if args.temporal else "")
          + (f", shape words span {sblock} band" + ("s" if sblock != 1 else "")
             if args.fill_shape else "")
          + (", bit reservoir: one price charged to the file, so frames pay what their own prices "
             "clear" if args.reservoir else ""))
    # The fields must add up to the bytes. Attributed bits can only differ from the file by
    # the final byte-flush padding, so a drift over 7 bits means a field went unwritten, or
    # read twice, and no rate number printed below is worth quoting.
    bad = [d for d in drift if d > 7]
    print(f"   field accounting vs bytes on disk: drift {max(drift)} bits "
          f"{'(flush padding only)' if not bad else '*** UNACCOUNTED BITS ***'}")
    if args.budget is None:
        print(f"   budget {budget_field} b/f" + (" spread" if spread else "") +
              f"   set for {args.bitrate:g} kbit/s per channel")
    if ms_rows is not None:
        print(f"   mid/side on {100.0 * float(np.mean(ms_rows)):.0f}% of bands"
              f"   mask {_mask_bits(ms_rows) / nfr:.1f} b/f")
    h = st.pack_header(sr, nch, N2, WIDTH, n_samp, budget_field, [len(p) for p in payloads],
                       flags=(st.FILL_FLAG if fill_fields else 0)
                             | (st.SHAPE_FLAG if args.fill_shape else 0)
                             | (st.FOLD_FLAG if args.fold else 0)
                             | (st.PVQ_FLAG if args.pvq else 0)
                             | (st.PVQ_COMPACT_FLAG if args.pvq_compact else 0)
                             | (st.MS_FLAG if ms_rows is not None else 0)
                             | (st.ERB_FLAG if args.erb_bands else 0)
                             | (st.TNS_FLAG if tns_on else 0)
                             | (st.RANK_FLAG if args.rank else 0)
                             | (st.shape_block_shift(sblock) << st.SHAPE_BLOCK_SHIFT_W
                                if args.fill_shape and sblock != st.SHAPE_BLOCK else 0),
                       gain=gain)
    with open(out, "wb") as f:
        f.write(h)
        for p in payloads:
            f.write(p)
    size = len(h) + sum(len(p) for p in payloads)
    over = 20 * math.log10(peak) if peak > 0 else -math.inf
    att = 20 * math.log10(gain) if gain > 0 else -math.inf
    print(f"   output peak {over:+.2f} dBFS   playback gain {att:+.2f} dB"
          + ("" if gain < 1.0 else "   (under the ceiling, left alone)"))
    print(f"   {kbps / nch:.2f} kbit/s per channel   {kbps:.2f} total   "
          f"file {size:,} B   ES {es:.3f} dB")
    print(f"   wrote {out}")
    print(f"   decode with: python rsc3_decode.py {out} -o decoded.wav")


if __name__ == "__main__":
    main()
