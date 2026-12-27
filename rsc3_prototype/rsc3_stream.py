"""
RSC3 container: what the model produces, packed with every bit counted.

The prototype measured 512 bits/frame and never shipped a file, so nothing had to ask what
512 bits/frame *means*. Answering that changed the design.

A naive dump (1 sign bit per coded coefficient, 1 byte of scale per live band, no entropy
coding) is 1207 b/f on cam - 2.4x the budget, and the mantissas are not what makes it. Two
things kill it:

  * A per-coefficient bit map is 2048 symbols/frame. Measured with the same Rice machinery
    the shipping packer uses: 3101 b/f for that table alone. No delta coding rescues it, and
    a band-granular alternative comes out the same (104 vs 107 kbit/s). The table, not the
    mantissas, is the most expensive field a file can carry.
  * The prototype's quantiser step is band_max * 2**-b, where band_max is a float the
    encoder happens to know and no decoder could ever be told. So the scalefactor RSC3 has
    was never transmittable, which is the real reason there was no decoder.

The format that follows is the classical one, and it is what a decoder needs to exist:

  scale exponent E   per band, integer, so the scale is 2**E. Delta in time, then Rice.
  bits per band  b   per band, delta in time, then Rice.
  mantissas          per live band: a count, then (gap, sign, magnitude) per nonzero, so a
                     bin that rounds to zero is free and a silent band costs 5 bits.

step = 2**(E_band - b_band), computed by the decoder from those two fields. The encoder
quantises against that same step, so the allocation's charge is what actually lands - the
property quantise() asserted in memory but could never demonstrate, because its scale lived
only inside the encoder.

Three costs, all measured rather than assumed:
  * a power-of-two scale instead of the band's exact max: -0.19 dB (cam), -0.25 dB (ij).
  * one bit count per band instead of per coefficient: makes the side info affordable, and
    buys the zero rule for free - a bin the model would have dropped now rounds to zero,
    and a zero is a gap, which costs nothing here.
  * a band pays its loudest bin's bit count, so quiet bins land on a coarser step than they
    would individually and simply round away.

This module owns the header, the bit packer and the frame grammar. Neither CLI may write a
bit by hand: encoder and decoder drift is the failure mode a codec format actually dies of,
and a shared implementation makes that structurally impossible.
"""
from __future__ import annotations

import bisect
import struct

import numpy as np

import rsc3_bits as _BITS     # the compiled form of the one sequential step, when it is available

MAGIC = b"RSC3"
VERSION = 1
MAX_BITS = 16
# _put_raw masks to w bits. Widths under 64 come from this table rather than from building
# 1<<w every call, which is a Python allocation on the end of every field the writer is handed.
_MASK = [(1 << w) - 1 for w in range(64)]
FILL_FLAG = 1  # header flag bit 0: this stream carries a dead-band noise fill field
# Band folding in place of the noise fill: dead bands above the crossover get the longest contiguous
# run of live bands below it mirrored up, scaled to the same fill level words noise would use. It
# reconstructs from `b` and the decoded spectrum, so it costs no new side info - but it changes the
# samples an existing FILL_FLAG file decodes to, so the file has to say it. FOLD_FLAG is header bit
# 10; old files clear decode as noise, byte for byte. FOLD is the probe-only override for in-process
# experiments that do not go through a header; production paths read the flag into `fold=`.
FOLD = False
# Header flag bit 2: a float32 playback gain follows the payload-length table. Quantizing a
# waveform that is already on the rail reconstructs hot, and by how much is a property of
# that waveform. A constant pad (the 6 dB one) still clips the next hotter file and quiets
# every file that never crossed. The gain is ceiling/peak of the synthesis the decoder
# plays, so the file sits on the rail and the quality figure is not charged for the offset.
GAIN_FLAG = 4
# Header flag bit 3: every live band is a pyramid vector instead of scalar mantissas.
# The bit budget of each band is whatever its scalar field would have spent. A dead band
# has no scalar field, so fill and shape still own it. A file with this bit clear has
# no pyramid data.
PVQ_FLAG = 8
# Header flag bit 4: stereo frames may code a band as mid/side instead of left/right.
# The mask is in channel 0 only, one decision for every MS_GROUP bands. A clear flag
# is the old independent channels, byte for byte.
MS_FLAG = 16
# Header flag bit 9: the band grid is the ERB-spacing one, derived from (sr, n2) rather than read
# off a width. Bits 0 to 4, 5, 6, 7 and 8 are taken - fill, shape, gain, pyramid, mid/side, the two
# shape-word width bits, the compact pyramid field and the unit word - so 512 is the first free one.
# Nothing about the geometry is sent in the body: with sr, n2 and this bit the decoder recomputes
# every edge itself, which is the only reason the change costs a bit and not a field. What it does
# cost is everything else: a decoder that ignores the bit reads the wrong widths and desyncs on the
# first frame, so it is honoured, not noticed.
ERB_FLAG = 512
# Header flag bit 10: dead bands above the crossover are band-folded from the longest contiguous
# run of live bands below it, scaled to each band's fill level word, instead of drawn as white
# noise. It reuses the fill words and the frame grammar unchanged, so the payload is byte-for-byte
# what the noise arm writes; only the decoder's reconstruction differs. The source run is derived
# from b, so the flag adds no field - but it changes what the samples are, which is why a decoder
# must read it rather than guess, and why a file that says nothing still decodes to noise.
FOLD_FLAG = 1024
# Header flag bit 7: the pyramid field carries no count and no fixed top bit.
#
# Two pieces of a band's field were paying for arithmetic the decoder can do itself:
#
#   * the pulse count. K is `pvq_k_for_depth(b, width)`, and `b` is already in the counts field,
#     so the gamma code named a number the decoder could have derived - it exists only for the
#     bands where the placer ran out of energy before its K pulses. Measured over 11,544 live
#     bands of bench20 at 24 kbit/s and 32,993 at 64: that never happened, not once. The gamma
#     code was 107.6 b/f of a 1024 b/f frame, 12.4% of the pyramid field, saying nothing.
#   * the gain's top bit. E is ceil(log2 ||x||), so ||x|| is in (2**(E-1), 2**E] and
#     q = round(||x|| / 2**(E-b)) lands in [2**(b-1), 2**b - 1]. A b-bit field naming
#     2**(b-1)+1 values spends one bit on a bit that is always 1. At the depth the low-rate solve
#     actually picks (p50 depth 1 at 8 kbit/s) that is the whole gain field, every band, always.
#
# So the compact field is: one bit per frame saying every band kept its own K (the rare escape
# puts the gamma code back for that frame), then per band the gain minus its known top bit in
# b-1 bits and the shape index at the width the derived K needs. Measured on bench20 this is
# 10.4% of the file at 24 kbit/s and 9.0% at 8 kbit/s, and the samples it decodes to are the
# samples the old field decoded to at the same plane count.
#
# It is one flag rather than a new version because a file that says nothing must keep decoding as
# it was made. A pulse cap the decoder cannot see (--pvq-cap) is not available with it: the whole
# field depends on both sides deriving the same K, so the encoder says so rather than writing a
# stream whose counts are only knowable to the machine that wrote them.
PVQ_COMPACT_FLAG = 128
# Header flag bit 12: pyramid shape indexes are range-coded instead of written at the
# fixed ceil(log2 count(n,K)) width. The index of a band is a number in a codebook the
# file can name, but the indexes the placer actually produces occupy a small corner of
# it - measured on a 32-bin band, 2,597 to 12,071 distinct indexes out of spaces of
# 9.6e7 to 9.1e31 - and the pulse vectors behind them repeat from frame to frame. A
# range coder over the combinadic walk (last coordinate first, pulses remaining as
# the state, frequencies conditioned on the previous frame's pulse at the same bin)
# learns that from the file itself, shared across the channel and updated identically
# on both sides; no model is sent. The gain and count fields stay as the compact
# field writes them; only the indexes move, into one length-prefixed segment per
# frame so the decoder can hand the coder a closed byte string and step back into
# the bit grammar at a known place. A file with the bit clear reads the fixed
# width, byte for byte.
RANK_FLAG = 4096
MS_GROUP = 4
_MS_SCALE = float(np.sqrt(0.5))
# Header flag bit 1: dead bands above SHAPE_F0 carry the shape field. One delta-coded level
# word per block of SHAPE_BLOCK dead bands, and the level is that block's own energy, not a
# share of the mantissa budget. A low rate never opens those bands — the waterfill spends
# every bit on the loud lows — and the flat fill cannot paint them either, because an
# unmasked band's ceiling is the -120 floor, which decodes as silence. The noise is what
# puts dense treble back. A code of 0 leaves the flat fill standing, and that is also how a
# sparse block or a block that is only a little energy is sent: the decoder has no gate of
# its own. The region is derived from the header, so moving SHAPE_F0 or SHAPE_BLOCK changes
# the bitstream of every file that sets the flag. The flatness and depth knees do too, but
# only the codes move; the grammar does not.
# Two things were tried against this field and both lost, so they are written down where the next
# person looking for a cheaper shape field will find them rather than in a commit message.
#
# The first is a predicted shape field: one gain and one slope per run, then an exception for every
# block that misses the line by more than T code units. The intuition was that the levels are a
# smooth curve, and they are, but a line does not beat what the field already does to that curve.
# Priced as the writer would price it (_shape_line.py): on beep.wav at 24 kbit/s it is 156 bit per
# frame against 136, at 10 kbit/s 133 against 120, and on a sine, where a run has almost nothing
# to say, 46 against 8. The exception form is worse at every threshold, including the one that
# reproduces the field exactly, because the delta stream it replaces already charges k+1 bits to
# say "same", which is close to free, while an exception has to say *where* it is first.
#
# The second is the frequency-dependent block width, which is the part of the same intuition that
# can be built: the shape above the crossover is nearly inaudible to be wrong about, so the fine
# words down here might not need to be fine. They cost what they cost either way (_shape_split.py:
# moz.wav 102 bit/frame and 8.72 dB at the 90th percentile for two bands below 8 kHz and eight
# above, against 104 and 8.77 for four everywhere) - a couple of bits and no error, so the same
# curve a dial wider to the left. The width was never the lever, and nothing above SHAPE_F0 is.
SHAPE_FLAG = 2
SHAPE_F0 = 2000.0
# Header bits 5 and 6 carry how wide a shape word is: the field is log2(block / SHAPE_BLOCK),
# so a file that says nothing is the two-band stream, byte for byte, and every file made
# before this field existed still decodes as it was made. Bit 8 is the one-band word - bit 7
# is taken by PVQ_COMPACT_FLAG, and two features in one bit is a desync that no field
# accounting can see, so the unit word sits above it rather than beside it. It is its own bit
# because the base cannot move: a shift of 0 already means two bands in every
# file that says nothing, and reading those as one band would desync them. The width is here
# rather than derived from the rate so that a decoder reading a file does not have to want
# what the encoder wanted. Eight bands on a file that only meant two is a desync, not a
# difference of opinion, and the drift check catches that far too late to be cheap.
SHAPE_BLOCK_SHIFT = 32 | 64
SHAPE_BLOCK_SHIFT_W = 5
SHAPE_UNIT = 256
# Four bands, kept as --shape-block 4. It was the default because it won on ES, which cannot
# see a shelf: on beep.wav, 145 b/f against 221 at 24 kbit/s per channel, ES 10.016 against
# 9.565, and 119 b/f against 206 at 10 kbit/s, ES 6.553 against 5.774. Painting error went
# the other way, 1.40 dB median / 4.26 dB at the 90th against 1.15 / 3.2 on two bands.
# At the 32-bin bands a 24 kbit/s file uses, four bands is one level across 1500 Hz, and at
# the 64-bin bands a 12 kbit/s file uses it is 3000 Hz. On 6 s of beep.wav the power mean
# inside that 1500 Hz shelf misses the band by 1.85 dB median and 5.3 dB at the 90th.
# It stays what auto writes. On 8 s of beep.wav, mask ceiling on, --pvq --fill, the rate
# solve keeps a plane for this width and drops one for a finer word. At 12 kbit/s per
# channel: 6 planes, 43.8 shape b/f, 11.50 kbit/s, EAR 5.026. Two bands is 5 planes,
# 10.54 kbit/s, EAR 5.317. One band is 5 planes, 11.44 kbit/s, EAR 5.322. At 24 kbit/s:
# 23 planes and EAR 3.302, against 22 planes and 3.424, against 21 planes and 3.538.
# The same order holds above 2 kHz. Held at one plane count, 12 kbit/s EAR is 5.05,
# 5.03 and 5.03 for one, two and four bands, and 24 kbit/s is 3.36, 3.35 and 3.30.
# The finer files land at 12.98 and 25.24 kbit/s against 11.50 and 23.57, so they
# miss the rate the wide word is on. The shelf is not what the score is buying.
SHAPE_BLOCK_WIDE = 4
# Two bands is what a header that says nothing means. About 375 Hz on the old 16-bin grid,
# 750 Hz at the 32-bin grid. Eight bands was one power mean across 1.5 kHz, and that mean
# sits on the loud end of a falling block, so the top of the block plays hot. On the loud
# 8 s of beep.wav, at the same plane count, a painted band within 36 dB of the frame peak
# was off by 2.0 dB median and 5.2 dB at the 90th percentile. Two bands brings that to
# 1.3 and 3.3. A pair still codes 0 when one side is silence, which is the smear the
# flatness gate is there to refuse. The finer words cost about 130 bits/frame and the
# 12 kbit/s solve on that slice drops from 17 planes to 11 to stay on the rate.
# This constant stays 2. Moving it would change every SHAPE_FLAG file that stored a shift
# of 0. The one-band word is SHAPE_UNIT. auto writes four bands, SHAPE_BLOCK_WIDE, not this.
# A header that says nothing still means two.
SHAPE_BLOCK = 2
# One band per word, --shape-block 1. A single band has no neighbour for the flatness gate
# to catch, so the gate is idle and only the depth knee refuses the word: an isolated
# partial stays in its own band instead of being averaged across the next one. On 6 s of
# beep.wav the within-word miss is 0, against 1.37 / 3.94 dB for two bands and 1.85 / 5.3
# for four, at 32-bin bands. It is not the default. The rate solve on 8 s of beep.wav,
# ceiling on, drops a plane to pay for the words and EAR moves from 5.026 to 5.322 at
# 12 kbit/s and from 3.302 to 3.538 at 24. auto writes four bands.
SHAPE_BLOCK_BAND = 1
# Geometric mean over arithmetic mean of the band powers in a block. A single partial sits
# near 0, because the empty neighbours crush the geometric mean, and the power mean would
# play those neighbours at the partial's level. Noise that actually fills the block sits
# near 1 (measured ≥ 0.5 on air, ≤ 0.17 on an isolated partial). Below LO the word is 0;
# above HI the level is the power mean; between them it fades, so a block on the line does
# not tick on and off every hop.
SHAPE_FLAT_LO = 0.20
SHAPE_FLAT_HI = 0.45
# dB of the block's power mean under the frame's loudest band. Full level within FULL,
# silence by OFF. Bright air on a loud fundamental sits about 35–45 dB down and a pure
# bass's leakage sits past 80, which is the split these two numbers are.
SHAPE_DEPTH_FULL = 42.0
SHAPE_DEPTH_OFF = 66.0

# Noise fill of dead bands. A band with b = 0 decodes to silence, and at 10 kbit/s that is
# most of everything above ~7 kHz, which is the hole this pays for. The decoder already knows
# exactly which bands are dead from b, so the run structure costs nothing: one 6-bit level per
# run is the whole of the side info, and code 0 means leave that run silent.
FILL_BITS = 6
FILL_FLOOR = -120.0
# The grid one level word sits on, and the largest word. fill_code is a scalar on this grid
# and _fill_codes is the same rounding on an array; both read these instead of recomputing.
_FILL_STEP = -FILL_FLOOR / ((1 << FILL_BITS) - 1)
_FILL_MAX = (1 << FILL_BITS) - 1
# 2-bit tilt: dB of total fall ACROSS a run, one-sided. A run on this material is routinely a
# hundred bands wide, so "dB per band" would be a 50 dB ramp, and the mask of a dead run only
# ever falls with frequency - a rising floor would be encoding a mistake.
FILL_TILT_BITS = 2
FILL_TILT = (0.0, -12.0, -28.0, -60.0)

# Field widths. A gap names a skipped run inside something `width` slots long, so its values
# run 0 to width-1 and the field must be ceil(log2(width)); a count reaches width itself, so
# count_bits is the wider ceil(log2(width + 1)). Both are 4 and 5 for the 16-bin bands this
# codec uses, and deriving them beats hard-coding 16 like the first draft did, which spent
# 2.4 kbit/s advertising that a band had fewer than 32768 entries.
#
# The first version of gap_bits read that boundary as ceil(log2(width - 1)) - close enough to
# be invisible until width - 1 was a power of two, where the field is one bit short of the
# largest value it can be handed. It is not a decode bug, because the writer refuses to put
# the value in: a mid/side mask on nine groups (an ERB grid of 33 to 36 bands, which is what
# 22050 Hz builds, and the same shape shows up as a 9- or 17-bin band in a mantissa field)
# raised "value 8 does not fit 3 bits" out of write_ms and never wrote a file. Every width
# that is a power of two is untouched, which is why no flat-grid file ever noticed, and the
# same is true of the shipped 48 kHz ERB widths (6, 7, 8, 11, 15, 21, 29, 40, 55, 64).


def gap_bits(width):
    return max(int(np.ceil(np.log2(max(int(width), 2)))), 1)


def count_bits(width):
    return max(int(np.ceil(np.log2(width + 1))), 1)


def band_width_field(W, n=None):
    """The per-band widths a frame is written with, as one array.

    `W=None` is the flat grid: every band is `width` bins, which is what the scalar functions have
    always charged. Returning the broadcast form means the fields under test only ever see one
    kind of width, so a ragged file cannot be priced one way and written another.
    """
    if W is None:
        return None
    W = np.asarray(W, np.int64)
    if n is not None and W.size != n:
        raise ValueError(f"{W.size} band widths for {n} bands")
    return W


def gap_bits_w(W):
    """gap_bits over a stack of widths. Same arithmetic, so uniform and ragged agree."""
    W = np.maximum(np.asarray(W, np.int64), 2)
    return np.ceil(np.log2(W)).astype(np.int64)


def count_bits_w(W):
    W = np.asarray(W, np.int64)
    return np.maximum(np.ceil(np.log2(W + 1)).astype(np.int64), 1)


def band_centres(edges, sr, n2):
    """One frequency per band: its middle bin, in Hz. Derived, like everything else.

    The shape field's region is asked for as 'band centre above SHAPE_F0', and the flat grid used
    to answer that by reshaping the bin-frequency row, which needs a uniform width. This answers
    it from edges, so both grids get the same number for the same band and a ragged file's shape
    region cannot disagree with itself.
    """
    edges = np.asarray(edges, np.int64)
    mid = (edges[:-1] + edges[1:] - 1) * 0.5
    return mid * (float(sr) / int(n2))


# ------------------------------------------------------------------ bit packer

def _bits_of(vals, widths):
    """Values expanded MSB-first into a flat bit vector. Field-major, row-major per value, so
    the order is exactly what a put() per field would have produced."""
    v = np.asarray(vals, np.int64)
    wd = np.asarray(widths, np.int64)
    if wd.size == 0:
        return np.zeros(0, np.uint8)
    mx = int(wd.max())
    if mx == 0:
        return np.zeros(0, np.uint8)
    col = np.arange(mx, dtype=np.int64)
    shift = np.maximum(wd[:, None] - 1 - col[None, :], 0)
    keep = col[None, :] < wd[:, None]
    return ((v[:, None] >> shift) & 1).astype(np.uint8)[keep]


class Writer:
    """MSB-first, same bit order a field-by-field loop emits.

    Bits collect in a small integer and spill to bytes every few kilobits. One numpy
    array per field was most of the cost of writing a frame: a loud pyramid frame
    puts three tiny fields per live band, and packing each one on its own dominated
    the encode. The bytes are the ones packbits used to produce.
    """

    _SPILL = 1 << 15

    def __init__(self):
        self._parts = []
        self._acc = 0
        self._n = 0
        self._total = 0

    def _put_raw(self, value, w):
        w = int(w)
        if w <= 0:
            return
        # A 64-bit mask is a Python int that costs more to build than the AND it is there for,
        # and a bulk put hands this one a whole run at once. Small widths get a table.
        self._acc = (self._acc << w) | ((int(value) & _MASK[w]) if w < 64
                                        else (int(value) & ((1 << w) - 1)))
        self._n += w
        self._total += w
        if self._n >= self._SPILL:
            self._spill()

    def _put_run(self, bits):
        """Append a run of bits, MSB first, as one integer instead of one call per bit.

        This is what makes a field a single transaction: pack the bits into whole bytes, read
        them back as an integer, and let _put_raw place it. The run is padded at the low end so
        the pack is byte aligned, and the padding is shifted away again so the value is exactly
        the bits that were given, which is the same result a loop of _put_raw would have left.
        """
        n = int(bits.size)
        if n == 0:
            return
        pad = (-n) & 7
        if pad:
            bits = np.concatenate((bits, np.zeros(pad, np.uint8)))
        word = int.from_bytes(np.packbits(bits).tobytes(), "big") >> pad
        self._put_raw(word, n)

    def _spill(self):
        spare = self._n & 7
        take = self._n - spare
        if take <= 0:
            return
        acc = self._acc >> spare if spare else self._acc
        self._parts.append(acc.to_bytes(take // 8, "big"))
        self._acc = self._acc & ((1 << spare) - 1) if spare else 0
        self._n = spare

    def put(self, value, w):
        self._put_raw(value, w)

    def put_fields(self, vals, widths):
        """Append many fields at once. `vals` and `widths` are parallel arrays.

        The checks run over the whole field at once, in one pass, because this is called a
        dozen times a frame and a frame is 1.5 ms of work. On a 20-second file that is about
        5,200 calls, and the older shape of it - one `any` per rule, and a bound built from
        three numpy operations to be compared against once - was costing more than the bits
        being packed, which is what a 4.91 s encode and a 4.58 s one differ by. What is kept is
        the whole of the rule: a negative value never belongs in a field, and no value may
        exceed the width it was given. Where a 63-bit field is reachable it is only ever a Rice
        quotient, and a non-negative int64 always fits one, which is why the bound is widened
        rather than the shift. A 64-bit field is only ever that quotient too, and the same
        reasoning holds. Output for valid input is the same bytes either way, so this is not a
        trade, it is just a check that stopped paying for itself.
        """
        v = np.asarray(vals, np.int64)
        wd = np.asarray(widths, np.int64)
        if v.size == 0:
            return
        lim = np.where(wd < 63, np.int64(1) << np.clip(wd, 0, 62), np.iinfo(np.int64).max)
        wrong = (v < 0) | (v >= lim)
        if wrong.any():
            j = int(np.argmax(wrong))
            if v[j] < 0:
                raise ValueError(f"field {int(v[j])} is negative; sign belongs elsewhere")
            raise ValueError(f"value {int(v[j])} does not fit {int(wd[j])} bits")
        if v.size > 2:
            self._put_run(_bits_of(v, wd))
            return
        for val, width in zip(v.tolist(), wd.tolist()):
            self._put_raw(val, width)

    def put_bits(self, bits):
        self._put_run(np.ascontiguousarray(np.asarray(bits, np.uint8).reshape(-1) & np.uint8(1)))

    def bits(self):
        return self._total

    def done(self):
        pad = (-self._total) % 8
        if pad:
            self._put_raw(0, pad)
        self._spill()
        if not self._parts:
            return b""
        return b"".join(self._parts)


class Reader:
    """MSB-first. The reservoir is a Python int holding the bits not yet consumed, refilled
    four bytes at a time. A per-byte refill was one Python call per coefficient, and a flat
    band is sixteen of those. `take` pulls a whole field in one shift; `quotient` counts the
    zeros of a Rice code from the highest set bit instead of reading them one by one.
    Past the end of the buffer the refill is zeros, which is what a short read has to do:
    a truncated stream runs on rather than raising, and callers must not hand this arbitrary
    bytes."""

    def __init__(self, data):
        self.d = data
        self.L = len(data)
        self.i = 0
        self.acc = 0
        self.n = 0
        self._arr = None

    def bitbuf(self):
        """The payload as a byte array, made once per reader.

        np.frombuffer does not copy, and the compiled walker wants an array rather than the
        bytes object itself, so this is built the first time a field is handed off and reused for
        every field after it.
        """
        if self._arr is None:
            self._arr = np.frombuffer(self.d, np.uint8)
        return self._arr

    def _fill(self, w):
        acc, n, i = self.acc, self.n, self.i
        d, L = self.d, self.L
        while n < w:
            if i + 4 <= L:
                acc = (acc << 32) | int.from_bytes(d[i:i + 4], "big")
                i += 4
                n += 32
            else:
                b = d[i] if i < L else 0
                i += 1
                acc = (acc << 8) | b
                n += 8
        self.acc, self.n, self.i = acc, n, i

    def get(self, w):
        if not w:
            return 0
        self._fill(w)
        n = self.n - w
        v = (self.acc >> n) & ((1 << w) - 1)
        self.n = n
        self.acc = self.acc & ((1 << n) - 1) if n else 0
        return v

    def tell(self):
        """The absolute bit offset of the next bit.

        The reservoir holds `n` bits of what starts at byte `i`, so the run it has not consumed
        begins at `i * 8 - n` wherever that happens to be, and a compiled walker handed the
        payload can start from exactly there.
        """
        return self.i * 8 - self.n

    def seek(self, pos):
        """Put the cursor at an absolute bit offset and rebuild the reservoir around it.

        Only whole bytes before `pos` count as consumed, so the tail of the byte `pos` lands in
        goes back into the accumulator rather than being read twice. It is the same state the
        reader would have reached one `get` at a time, which is the whole reason a field can be
        handed off and the field after it picked up normally.

        The tail is the *low* bits of that byte, because a byte is consumed from the top, and the
        reader's own invariant is that the next bit is the high bit of an accumulator holding
        exactly `n` bits. Reading that the other way round leaves the field's own symbols right
        and the field after it wrong, which is the worst failure this could have: the numbers in
        the middle look fine and the ones at the end do not.
        """
        i = (pos + 7) >> 3
        n = (i << 3) - pos
        self.i = i
        self.n = n
        if n:
            b = self.d[i - 1] if 0 < i <= self.L else 0
            self.acc = b & ((1 << n) - 1)
        else:
            self.acc = 0

    def take(self, w):
        """The next `w` bits as one integer, MSB first. Same bits `get` would return, one call."""
        return self.get(w)

    def quotient(self):
        """How many 0-bits precede the next 1, consuming that 1. The Rice quotient."""
        q = 0
        while True:
            if self.n == 0:
                self._fill(1)
            acc, n = self.acc, self.n
            if acc == 0:
                q += n
                self.n = 0
                self.acc = 0
                continue
            lead = (n - 1) - (acc.bit_length() - 1)
            q += lead
            n = n - lead - 1
            self.n = n
            self.acc = acc & ((1 << n) - 1) if n else 0
            return q


# ------------------------------------------------------------------- codes

def zz(v):
    """signed -> unsigned, small magnitudes first"""
    v = int(v)
    return (v << 1) if v >= 0 else ((-v) << 1) - 1


def zz_vec(v):
    """The same map, vectorised. (v<<1) ^ (v>>63) is the branch-free form of exactly that,
    so it agrees with zz() on every value and the two are interchangeable."""
    v = np.asarray(v, np.int64)
    return (v << 1) ^ (v >> 63)


def unz(z):
    z = int(z)
    return (z >> 1) if not (z & 1) else -((z + 1) >> 1)


# pick_k's candidate list, by highest k needed. ks[m] is 0..m, so a field whose widest value
# fits in four bits gets four widths tested and not seventeen.
_PICK_K_TABLE = [np.arange(m + 1, dtype=np.int64) for m in range(64)]


def rice_len(v, k):
    return int((int(v) >> k) + k + 1)


def rice_fields(zvals, k):
    """
    The value and width of every Rice(k) codeword, as arrays: `q` zero bits, a one, then the
    k-bit remainder. As one integer per symbol that is (1 << k) | rem in q + 1 + k bits,
    which is the same bit pattern the loop emitted.
    """
    v = np.asarray(zvals, np.int64)
    q = v >> k
    rem = np.where(k, v & ((1 << k) - 1), 0) if k else np.zeros_like(v)
    return np.asarray((1 << k) | rem, np.int64), q + 1 + k


def pick_k(vals, hi=17):
    """
    The k that minimises the total codeword length. Vectorised, and identical to the loop it
    replaces: argmin returns the first minimum, and the loop only moved on a strict
    improvement, so ties resolve to the same k.

    Only the widths that can hold the largest value need testing, and that is a bound rather
    than a heuristic. Once 2**k exceeds the biggest value, every quotient is zero and the
    length is n * (k + 1), which only grows, so the minimum over k >= bit_length(max) sits at
    bit_length(max) itself. The count and exponent fields are small deltas, so the usual
    candidate list is three or four wide rather than seventeen, and the table is built once.
    """
    v = np.asarray(vals, np.int64)
    if v.size == 0:
        return 0
    top = min(int(v.max()).bit_length(), hi - 1)
    ks = _PICK_K_TABLE[top]
    tot = ((v[:, None] >> ks[None, :]) + ks[None, :] + 1).sum(axis=0)
    return int(np.argmin(tot))


def write_rice(w, vals, k):
    v, wd = rice_fields(vals, k)
    w.put_fields(v, wd)


# The candidate Rice parameters. One array for the vectorised callers, so an estimator that
# works on rows and pick_k that works on one frame are searching the same set and picking the
# same k on a tie.
_RICE_KS = np.arange(17, dtype=np.int64)


def _rice_rows(Z, ks=_RICE_KS, counts=None):
    """The Rice parameter and the total codeword width of every row of Z, in one pass.

    Exactly what pick_k and rice_fields would have said about each row alone: the k that
    minimises the row's length, ties going to the smaller k, and the summed width that choice
    buys. `counts` is the number of symbols in a row when it is not the row's length, which
    happens to a masked row - only the entries that survived count, and that number is what
    multiplies (k + 1).
    """
    Z = np.asarray(Z, np.int64)
    cand = ks[:_k_stop(Z)]
    s = (Z[:, :, None] >> cand).sum(axis=1)
    n = Z.shape[1] if counts is None else np.asarray(counts, np.int64)[:, None]
    tot = s + n * (cand + 1)
    k = tot.argmin(axis=1)
    return k, np.take_along_axis(tot, k[:, None], axis=1).reshape(-1)


def _k_stop(Z):
    """How many Rice parameters a block of values can possibly want.

    Once 2**k is above the largest value every quotient is zero and the length is n * (k + 1),
    which only grows, so a row's shortest code sits at or below bit_length of that row's biggest
    value. A delta field of a frame is usually 0..3, so that is three columns tested instead of
    seventeen; on a stack of frames the same argument runs over the whole block, because a row's
    own bound cannot exceed the block's. Truncating the candidate list this way leaves the answer
    alone for that reason, not as a guess.
    """
    if Z.size == 0:
        return 1
    return max(1, int(Z.max()).bit_length())


def scatter(buf, vals, widths, at):
    """
    Place each value's bits into buf at an absolute bit offset, MSB first.

    The mantissa field has a shape that is not uniform - flags, counts, gaps and magnitudes all
    sit at their own offsets, and two different band shapes - so one function that can put a
    field anywhere is what keeps assembly vectorised. Without it the packer degenerates to one
    put() per value, which is the encoder's hot path for no good reason.
    """
    vals = np.asarray(vals, np.int64)
    widths = np.asarray(widths, np.int64)
    at = np.asarray(at, np.int64)
    if vals.size == 0:
        return
    col = np.arange(int(widths.max()), dtype=np.int64)
    sh = np.maximum(widths[:, None] - 1 - col[None, :], 0)
    keep = col[None, :] < widths[:, None]
    pos = at[:, None] + col[None, :]
    buf[pos[keep]] = ((vals[:, None] >> sh) & 1).astype(np.uint8)[keep]



def read_rice(r, n, k):
    """Rice(k) with no bound on the quotient: a corrupted stream reads on to the end of the
    buffer rather than failing early, so callers must not feed this arbitrary bytes.

    The compiled walker takes the field when there is enough of it to be worth the handoff, and
    the per-symbol walk below is what runs without the JIT. Both paths read the same bits, and
    the bit offset the walker returns is where the reader would have ended up symbol by symbol,
    so the field that follows does not care which way this one was read.
    """
    if _BITS.rice_decode is not None and n >= 8:
        vals, pos = _BITS.rice_decode(r.bitbuf(), r.tell(), n, k)
        r.seek(pos)
        return vals
    out = np.empty(n, np.int64)
    if k:
        for i in range(n):
            out[i] = (r.quotient() << k) | r.get(k)
    else:
        for i in range(n):
            out[i] = r.quotient()
    return out


# ------------------------------------------------------------- quantiser grid

def band_grid(n_coefs, width):
    if n_coefs % width:
        raise ValueError(f"{n_coefs} coefficients do not divide into bands of {width}")
    return n_coefs // width


def ragged_stack(A, edges):
    """A coefficient stack `(frames, n_coefs)` into `(frames, bands, widest)`.

    This is what makes a non-uniform grid addressable by code that indexes a band by a *column*,
    which is every field in this file: the widest band is the array's last axis, and a narrower
    band simply does not use its right-hand columns. Those columns hold zeros, are never written,
    and never survive `ragged_unstack`, so they cannot change what decodes - and `band_grid`'s
    divisibility rule does not apply, because nothing is being reshaped.

    Bins go in band order, so a uniform grid produces the tensor a `reshape` would have, and the
    scalar path cannot tell the two helpers apart from a reshape.
    """
    edges = np.asarray(edges, np.int64)
    w = np.diff(edges)
    nb, hi = int(w.size), int(w.max())
    A = np.asarray(A)
    if A.shape[-1] != int(edges[-1]):
        raise ValueError(f"stack has {A.shape[-1]} coefficients, edges stop at {int(edges[-1])}")
    col = np.arange(hi, dtype=np.int64)
    ok = col[None, :] < w[:, None]
    idx = np.where(ok, edges[:-1][:, None] + col[None, :], 0).reshape(-1)
    out = A[..., idx].reshape(A.shape[:-1] + (nb, hi))
    return np.where(ok, out, 0)


def ragged_unstack(A3, edges):
    """The inverse: band-major padded form back to one row of coefficients, in order.

    Both the encoder's own reconstruction and the decoder's samples come out of this, so a bin
    that landed in the wrong band on the way in cannot land back where it came from.
    """
    edges = np.asarray(edges, np.int64)
    w = np.diff(edges)
    A3 = np.asarray(A3)
    nb, hi = int(w.size), int(w.max())
    if A3.shape[-2:] != (nb, hi):
        raise ValueError(f"stack is {A3.shape[-2:]}, edges want {(nb, hi)}")
    col = np.arange(hi, dtype=np.int64)
    ok2 = col[None, :] < w[:, None]
    ok = ok2.reshape(-1)
    idx = np.where(ok2, edges[:-1][:, None] + col[None, :], 0).reshape(-1)[ok]
    flat = np.zeros(A3.shape[:-2] + (int(edges[-1]),), A3.dtype)
    flat[..., idx] = A3[..., :, :].reshape(A3.shape[:-2] + (nb * hi,))[..., ok]
    return flat


def band_exponents(A_band):
    """
    E = ceil(log2(peak)), per band. This is the whole scalefactor: an integer the decoder
    can be handed. The cost is that it is up to 2x coarser than the band's exact peak,
    measured at -0.19 dB (cam) / -0.25 dB (ij), and it is the price of a decodable codec.
    """
    # The last axis is the bins of a band. A stack of frames is the same call: the peak
    # does not depend on any other frame, so the encoder can hand the whole file at once.
    peak = np.abs(A_band).max(axis=-1).astype(np.float64)
    E = np.where(peak > 0.0, np.ceil(np.log2(np.maximum(peak, 2.0 ** -320))), 0.0)
    return E.astype(np.int64)


def band_steps(E_band, b_band):
    """2**(E-b). Dead bands get step 1 so a divide never touches an inf."""
    ex = (E_band.astype(np.float64) - np.where(b_band > 0, b_band, 1))
    step = np.power(2.0, ex)
    return np.where(b_band > 0, step, 1.0)


def quantise_bands(A_band, E_band, b_band):
    """
    Mantissas on the decoder's own grid, clamped to what the field holds: b magnitude bits
    reach 2**b - 1, and a bin sitting exactly on a power of two rounds onto 2**b. Clamping
    costs that bin one step of its own value, and keeps the field fixed width, which is
    better than spending an extra bit per bin on every band.
    """
    step = band_steps(E_band, b_band)
    m = np.round(A_band / step[..., None])
    lim = np.where(b_band > 0, (1 << np.maximum(b_band, 1)) - 1, 0)
    m = np.clip(m, -lim[..., None].astype(np.float64), lim[..., None].astype(np.float64))
    return np.where(b_band[..., None] > 0, m, 0.0).astype(np.int64)


def reconstruct_bands(E_band, b_band, mant, levels=None, frame=0, width=16, shape=None,
                      pulses=None, fold=False, widths=None, tns=None):
    """
    The one reconstruction formula. Encoder and decoder both call this, so agreement is not a
    thing that can drift. levels=None means no fill, which is the whole point of putting it in
    the signature: the encoder's ES and the decoder's samples come from the same call with the
    same arguments, so a fill that only the encoder hears is impossible to ship by accident.
    shape is the per-band words of the shape field, applied after the fill where they are lit.
    pulses is the pyramid replacement for live bands, band-major. Those bands are written
    with zero mantissas, so a nonzero pulse bin is the whole sample. A zero row is not a
    pyramid band: dead-band noise is left where it was drawn.
    fold replaces the dead-band noise fill with band folding (FOLD_FLAG). widths, when present,
    is the per-band bin count of a ragged geometry; left out every band has `width` bins. Fold
    does not require fill level words: with neither fill nor shape in the file it mirrors the
    source bins at their own amplitude instead of scaling to a per-band word.
    """
    X = band_steps(E_band, b_band)[:, None] * mant.astype(np.float64)
    # Pulses are the live bands' samples in pyramid mode. They must be in X before folding:
    # pyramid bands carry zero mantissas, so folding first would read an all-zero source run
    # and leave the dead high bands silent, making the fold do nothing on --pvq files. Pulses
    # only land on live bands and the floor only writes dead bands, so the noise path is
    # unchanged by putting the overlay first.
    if pulses is not None:
        p = np.asarray(pulses, np.float64).reshape(X.shape)
        hit = p != 0.0
        X[hit] = p[hit]
    # The prediction filter's inverse, and the order is the whole argument: live bands first,
    # floor second. A dead band is filled from the frame the ear would hear, not from a frame the
    # codec only half decoded, and folding reads the live bins the same way. That is also why the
    # level words keep their meaning: a band's word still describes that band's own energy in the
    # audio, which is what the encoder fitted the level to in the first place.
    if tns is not None:
        X = tns_filter_stack(X, tns, widths=widths, width=width)
    levelled = levels is not None or shape is not None
    if levelled or fold or FOLD:
        # One draw per band. A lit shape word replaces the run's level, and the noise is a
        # function of (frame, band) only, so drawing the winning level once is the same sample
        # the previous order produced by drawing the run and then overwriting it.
        lvl = np.full(X.shape[0], np.nan)
        if levels is not None:
            _write_run_levels(lvl, dead_runs(b_band), levels)
        if shape is not None:
            _write_shape_levels(lvl, shape)
        if fold or FOLD:
            X = _fold_floor(X, lvl, b_band, frame, width, widths=widths, levelled=levelled)
        else:
            X = _draw_floor(X, lvl, frame, width)
    return X


def shape_bands(X_band, words, frame, width):
    """Where a shape word is lit it replaces what the run word laid there - one band, its own
    word, the same deterministic noise draw - and where it is zero the fill stands untouched.
    A lit word is that block's energy on the fill grid, not a mask ceiling. Code 0 is the
    encoder declining to paint a sparse or quiet block, and this side does not second-guess it."""
    lvl = np.full(X_band.shape[0], np.nan)
    _write_shape_levels(lvl, words)
    return _draw_floor(X_band, lvl, frame, width)


# ------------------------------------------------------------- noise fill
# Dead bands decode to silence, which at low rate leaves a hole wherever the source had
# something. Filling it is affordable because the decoder already knows which bands are dead:
# b = 0, from the counts field, so the only thing to transmit is how loud the fill is.
#
# Two rules make this safe to put in a decoder.
#
# First, the noise is a pure function of (frame, band). No generator state, no sequence, no
# per-band draw in iteration order - a streaming decoder that skips a frame, or a Luau port
# that processes bands in a different order, still gets the same numbers. That is the property
# fill_experiment.py never had, and it is the reason that experiment could not ship.
#
# Second, the level the encoder synthesises with is the level the *code* carries, not the level
# it wanted. Both sides read the same code and reconstruct the same floor, so the encoder's own
# ES is measured against the audio the decoder will actually play. This is the discipline the
# parked-exponent work already established: return the decoder's state, never re-derive it.

_HASH = (1 << 32) - 1


def hash_noise(n, frame, band):
    """mulberry32. Two integers in, n deterministic values out: three multiplies, three
    shifts, no state, and short enough to port to Luau without trusting a float model.
    Uniform in [-1, 1), which is a fine input shape because it gets normalised anyway.

    `band` may be an array. One band returns shape (n,), a stack of bands returns (bands, n).
    The integer steps are the scalar formula, so a stack agrees with calling it once per band.
    """
    bands = np.asarray(band, np.int64)
    scalar = bands.ndim == 0
    bands = np.atleast_1d(bands)
    s = (np.int64(frame) * np.int64(0x9E3779B9) + bands * np.int64(0x85EBCA6B)) & np.int64(_HASH)
    u = np.arange(n, dtype=np.int64)
    x = (s[:, None] + u[None, :] * np.int64(0x9E3779B1)) & np.int64(_HASH)
    x = ((x ^ (x >> np.int64(16))) * np.int64(0x85EBCA6B)) & np.int64(_HASH)
    x = ((x ^ (x >> np.int64(13))) * np.int64(0xC2B2AE35)) & np.int64(_HASH)
    x = x ^ (x >> np.int64(16))
    out = x.astype(np.float64) / 2 ** 31 - 1.0
    return out[0] if scalar else out


def fill_noise(band, frame, width):
    """Unit-RMS noise for one band, or for a stack of bands. The normalisation is recomputed
    from the values themselves, on both sides, so nothing about it has to be transmitted and
    no rounding rule can disagree."""
    v = hash_noise(width, frame, band)
    if v.ndim == 1:
        return v / float(np.sqrt((v * v).mean()))
    rms = np.sqrt((v * v).mean(axis=-1))
    return v / rms[:, None]


def fill_code(level_db):
    """A dB level onto the 6-bit word. 0 is the floor, which is silence, so leaving a run
    empty is free rather than a special case the decoder has to be told about.

    This is arithmetic, not a numpy call. It sits inside the rate solve, where it runs once per
    run per frame per plane count it tries, and a handful of scalar numpy round/clip calls per
    one is more time than the value it produces is worth. round() on a float is the same
    round-half-to-even that np.round applies to a scalar, and the clip is a clamp.
    """
    c = round((max(float(level_db), FILL_FLOOR) - FILL_FLOOR) / _FILL_STEP)
    return 0 if c <= 0 else (_FILL_MAX if c >= _FILL_MAX else int(c))


def fill_level(code):
    """The inverse, and the only level either side is ever allowed to synthesise with."""
    return FILL_FLOOR + code * _FILL_STEP if code else -1e9


def _dead_bounds(b_band):
    """Inclusive-start, exclusive-end index of each contiguous run of dead bands."""
    dead = np.asarray(b_band) <= 0
    if dead.size == 0 or not dead.any():
        z = np.zeros(0, np.int64)
        return z, z
    d = np.empty(dead.size + 2, np.int8)
    d[0] = 0
    d[-1] = 0
    d[1:-1] = dead
    ch = np.diff(d)
    return np.flatnonzero(ch == 1), np.flatnonzero(ch == -1)


# dead_runs is asked for a lot, and usually about the same allocation: the rate solve walks the
# same frames for every plane count it tries, and a frame's runs only depend on which of its
# bands are dead. The key is that mask, not the whole allocation, so two budgets that close and
# open the same bands share one answer. The arrays in the cache are shared, never written - the
# callers below read runs to index into their own buffers, and nothing writes into a run.
_RUN_CACHE = {}
_RUN_CACHE_MAX = 20000


def dead_runs(b_band):
    """Contiguous runs of dead bands, band-major, as index arrays. The decoder can derive this
    from b alone, which is the entire reason the run is the unit of transmission."""
    dead = np.asarray(b_band) <= 0
    if dead.ndim != 1:
        dead = dead.reshape(-1)
    key = dead.tobytes()
    got = _RUN_CACHE.get(key)
    if got is not None:
        return list(got)
    starts, ends = _dead_bounds(b_band)
    runs = [np.arange(int(s), int(e)) for s, e in zip(starts, ends)]
    if len(_RUN_CACHE) > _RUN_CACHE_MAX:
        _RUN_CACHE.clear()
    _RUN_CACHE[key] = tuple(runs)
    return list(runs)


def run_tilt(code, tilt, j, lo, hi):
    """
    The decoder's own floor for band j of a run: a level word and a slope, no mask and no
    source. The position is normalised across the run, -1 at its first band and +1 at its last,
    which is what makes the tilt mean the same thing for a 2-band run and a 200-band one.
    """
    if not code:
        return -1e9
    mid = (lo + hi) * 0.5
    half = max((hi - lo) * 0.5, 1.0)
    return fill_level(code) + FILL_TILT[int(tilt)] * (j - mid) / half


def _write_run_levels(lvl, runs, levels):
    """Per-band floor of each live run, in dB, written into `lvl` (NaN elsewhere)."""
    for r, (code, tilt) in zip(runs, levels):
        if not int(code):
            continue
        j = np.asarray(r, np.int64)
        lo = float(int(j[0]))
        hi = float(int(j[-1]))
        mid = (lo + hi) * 0.5
        half = max((hi - lo) * 0.5, 1.0)
        pos = j.astype(np.float64)
        lvl[j] = fill_level(int(code)) + FILL_TILT[int(tilt)] * (pos - mid) / half


def _write_shape_levels(lvl, words):
    """A lit shape word replaces whatever the run wrote. Code 0 leaves the run alone."""
    words = np.asarray(words, np.int64)
    lit = np.flatnonzero(words > 0)
    if lit.size == 0:
        return
    lvl[lit] = FILL_FLOOR + words[lit].astype(np.float64) * _FILL_STEP


def _draw_floor(X_band, lvl, frame, width):
    """Unit-RMS noise times the linear gain of `lvl`, for every band that has one.
    Bands share one hash call. The draw for a single band is fill_noise's own formula."""
    idx = np.flatnonzero(~np.isnan(lvl))
    if idx.size == 0:
        return X_band
    v = hash_noise(width, int(frame), idx)
    rms = np.sqrt((v * v).mean(axis=-1))
    gain = 10.0 ** (0.05 * lvl[idx])
    X_band[idx] = (v / rms[:, None]) * gain[:, None]
    return X_band


def _fold_floor(X_band, lvl, b_band, frame, width, widths=None, levelled=True):
    """Band folding without replaying the low band's waveform into the high band.

    The high bands a dead run leaves behind are reconstructed from a live source run below the
    crossover, scaled to the same fill/shape level words the noise arm uses. The source is still
    the longest contiguous run of live bands below the crossover (the sparse live bands near the
    crossover read as granular, and the noise-filled lows read as hiss), and its MDCT bins are still
    mirrored as one contiguous, reflected sequence. Two things are different from a verbatim copy,
    and both were audible failures of that copy:

      * A coherent lifted copy carries the low band's temporal waveform upward: its pitch, formants
        and harmonic phase become a high-frequency ghost, which is the aliasing-like "ahh" sound.
        Here the source is whitened per source band (unit RMS, so the low band's envelope is not
        replayed) and each target bin takes only the folded magnitude, with its sign drawn from the
        deterministic fill hash of (frame, target band, bin). That keeps the folded spectral texture
        but makes adjacent target bins and frames incoherent, so no source waveform is reproduced.
      * Scaling every target band to its own level word directly puts a step in the spectral gain at
        every band edge (measured mean 1.7-2.6 dB, 90th percentile 5-6.7 dB between adjacent target
        bands). A stepped gain envelope is a slow, ringing convolution in time, heard as crunch.
        The target gain is interpolated in dB between band centres, so the same level words shape a
        continuous envelope across the high band. Dead bands below the crossover stay silent.

    It is stateless and order-independent: every folded bin is a pure function of the source run's
    decoded bins, the level words, (frame, target band, bin) and position, with no frame counter and
    no generator state. A streaming decoder or a Luau port lands on identical numbers. widths is the
    ragged (ERB) band bin count; None means every band is `width` bins. levelled is whether the
    stream carries fill/shape level words: when false (fold with --no-fill) there is no target
    envelope to interpolate, so every dead band above the crossover keeps the old raw mirrored copy
    at its own amplitude; when true only bands with a non-NaN level word are folded.
    """
    live = np.asarray(b_band) > 0
    filled = ~np.isnan(lvl)
    if not live.any() or (levelled and not filled.any()):
        return X_band

    w = min(int(width), X_band.shape[1])
    if w <= 0:
        return X_band
    src = int(np.flatnonzero(live)[-1])          # the crossover: highest live band

    runs = []
    start = None
    for j in range(src + 1):
        if live[j] and start is None:
            start = j
        if not live[j] and start is not None:
            runs.append((start, j - start))
            start = None
    if start is not None:
        runs.append((start, src + 1 - start))
    if not runs:
        return X_band
    run_s, run_L = max(runs, key=lambda r: r[1])

    # Source bins: the live run's contiguous MDCT bins, ascending. With level words the source is
    # reduced to a per-band whitened magnitude texture; without them it stays the old signed copy.
    if levelled:
        parts = []
        for k in range(run_s, run_s + run_L):
            tw = min(int(widths[k]), X_band.shape[1]) if widths is not None else w
            b = np.abs(np.asarray(X_band[k, :tw], np.float64))
            rms = float(np.sqrt((b * b).mean())) if tw > 0 else 0.0
            parts.append(b / rms if rms > 1e-12 else np.zeros(tw))
        src_bins = np.concatenate(parts) if parts else np.zeros(0, np.float64)
    else:
        if widths is None:
            src_bins = np.asarray(X_band[run_s:run_s + run_L, :w], np.float64).reshape(-1)
        else:
            parts = [np.asarray(X_band[k, :min(int(widths[k]), X_band.shape[1])], np.float64)
                     for k in range(run_s, run_s + run_L)]
            src_bins = np.concatenate(parts) if parts else np.zeros(0, np.float64)
    Lb = int(src_bins.size)
    if Lb == 0:
        return X_band

    nbands = X_band.shape[0]
    if widths is None:
        ws = np.full(nbands, w, np.int64)
        starts = np.arange(nbands, dtype=np.int64) * w
    else:
        ws = np.minimum(np.asarray(widths, np.int64), X_band.shape[1])
        starts = np.concatenate([[0], np.cumsum(ws[:-1])]).astype(np.int64)
    Xc = X_band.copy()
    target = np.arange(src + 1, nbands)
    if target.size == 0:
        return Xc

    if levelled:
        # Smooth target gain: level-word dB interpolated between valid band centres, evaluated per
        # bin so the gain is continuous across band edges.
        knot = np.flatnonzero(filled)
        knot_x = starts[knot] + ws[knot] * 0.5
        knot_db = lvl[knot]
        max_tw = int(ws[target].max())
        pos = starts[target, None] + np.arange(max_tw)[None, :] + 0.5
        gain = 10.0 ** (0.05 * np.interp(pos, knot_x, knot_db))
        # Deterministic signs for folded magnitudes: same hash as the noise fill, keyed on the
        # target band and frame so the fold stays stateless and order-independent.
        rnd = hash_noise(max_tw, int(frame), target)
        signs = np.where(rnd >= 0.0, 1.0, -1.0)
    else:
        gain = signs = None

    d_base = 0
    for j in range(src + 1, nbands):
        tw = int(ws[j])
        if tw <= 0:
            continue
        if not levelled or not np.isnan(lvl[j]):
            d = d_base + np.arange(tw, dtype=np.int64)
            if Lb == 1:
                s = np.zeros(tw, np.int64)
            else:
                # Reflect at the bottom of the run without repeating its endpoint: the bin sequence
                # is src_bins[Lb-1], [Lb-2], ..., [0], [1], ..., [Lb-1], ...
                q = d % (2 * Lb - 2)
                s = np.where(q < Lb, Lb - 1 - q, q - (Lb - 1))
            fold = src_bins[s]
            if levelled:
                rms = float(np.sqrt((fold * fold).mean()))
                if rms > 1e-12:
                    ti = j - (src + 1)
                    Xc[j, :tw] = (fold / rms) * signs[ti, :tw] * gain[ti, :tw]
            else:
                Xc[j, :tw] = fold
        d_base += tw
    return Xc



def fill_bands(X_band, runs, levels, frame, width):
    """
    Replace silence with noise, band by band. Everything the decoder needs is here: b says
    which bands are dead, the level words say how loud, and (frame, band) seeds the same values
    the encoder drew. The encoder calls this too, so its ES is the decoder's sound.

    The seed is the band index, not the run. A run on this material is routinely 100 bands
    wide, and giving all of them the same W values would put a comb of identical bins across
    10 kHz, which is a filter, not a noise floor. Independent draws per band are what makes the
    thing read as air rather than as ringing.
    """
    lvl = np.full(X_band.shape[0], np.nan)
    _write_run_levels(lvl, runs, levels)
    return _draw_floor(X_band, lvl, frame, width)


def write_fill(w, b_band, levels):
    """
    One bit, then a level word and a slope per dead run. A frame with nothing to say pays 1
    bit, which is the whole reason the flag exists: silence between phrases should not cost
    eight bits a run.
    """
    runs = dead_runs(b_band)
    if not runs or not any(int(c) for c, _ in levels):
        w.put(0, 1)
        return
    w.put(1, 1)
    # One field array, not a put() per word. The bit order is the same MSB-first sequence
    # a loop of puts would have emitted: level, then slope, per run.
    lv = np.asarray(levels, np.int64).reshape(-1)
    wd = np.empty(lv.shape, np.int64)
    wd[0::2] = FILL_BITS
    wd[1::2] = FILL_TILT_BITS
    w.put_fields(lv, wd)


def read_fill(r, b_band):
    """The mirror. The run count comes from b, so this reads exactly what was written."""
    runs = dead_runs(b_band)
    if not r.get(1):
        return [(0, 0)] * len(runs)
    return [(r.get(FILL_BITS), r.get(FILL_TILT_BITS)) for _ in runs]


def fill_cost(b_band, levels):
    """What write_fill would charge, for the estimator."""
    runs = dead_runs(b_band)
    if not runs or not any(int(c) for c, _ in levels):
        return 1
    return 1 + (FILL_BITS + FILL_TILT_BITS) * len(runs)


# --------------------------------------------------------------- frame grammar

def run_fill_words_all(cap_all, b_all, mode="safe"):
    """run_fill_words for a whole stack of frames at once.

    Same answers, same order, because it is the same arithmetic done one time instead of one
    time per frame. Each dead run needs the tightest bin of each of the four candidate slopes,
    which is a segment minimum of cap - s * p over that run's bands. Done per frame that is
    about thirty-five numpy calls and four reduceats, and the rate solve runs it for every frame
    of every plane count it tries, so the call count is what takes the time, not the reduction.
    Laid end to end, the runs of a whole window are one flat array and a slope is a single
    reduceat over it, so the cost stops scaling with frames.

    Returns one list per frame of (level, slope) pairs in run order, which is what write_fill,
    fill_cost and _write_run_levels are handed.
    """
    cap = np.asarray(cap_all, np.float64)
    b = np.asarray(b_all, np.int64)
    if cap.ndim == 1:
        cap, b = cap[None], b[None]
    nfr, nb = cap.shape
    if mode != "safe":
        return [run_fill_words(cap[f], b[f], mode) for f in range(nfr)]
    dead = b <= 0
    if not dead.any():
        return [[] for _ in range(nfr)]
    # Run numbers that run across the whole stack: run 0, 1 ... of frame 0, then of frame 1.
    prev = np.zeros_like(dead)
    nxt = np.zeros_like(dead)
    prev[:, 1:] = dead[:, :-1]
    nxt[:, :-1] = dead[:, 1:]
    head = dead & ~prev
    tail = dead & ~nxt
    nrun = head.sum(axis=1)
    seg_base = np.zeros(nfr, np.int64)
    seg_base[1:] = np.cumsum(nrun)[:-1]
    seg = np.where(dead, seg_base[:, None] + np.cumsum(head, axis=1) - 1, -1)
    tot = int(nrun.sum())
    gstart = np.zeros(tot, np.int64)
    gend = np.zeros(tot, np.int64)
    gframe = np.zeros(tot, np.int64)
    fi, ji = np.nonzero(head)
    g = seg[fi, ji]
    gstart[g] = ji
    gframe[g] = fi
    fi, ji = np.nonzero(tail)
    gend[seg[fi, ji]] = ji + 1                    # exclusive, as _dead_bounds returns it
    lo = gstart.astype(np.float64)
    hi = (gend - 1).astype(np.float64)
    mid = (lo + hi) * 0.5
    half = np.maximum((hi - lo) * 0.5, 1.0)
    # The dead bands in frame-then-band order, which is the order np.flatnonzero returns, so a
    # run is a contiguous slice and its start is where the reduceat gets told to cut.
    flat = np.flatnonzero(dead)
    ff = np.floor_divide(flat, nb)
    fb = np.mod(flat, nb)
    vals = cap[ff, fb]
    pos = (fb.astype(np.float64) - mid[seg[ff, fb]]) / half[seg[ff, fb]]
    before = np.cumsum(dead, axis=1) - dead       # dead bands of its own frame before band j
    frame_base = np.zeros(nfr, np.int64)
    frame_base[1:] = np.cumsum(dead.sum(axis=1))[:-1]
    offs = frame_base[gframe] + before[gframe, gstart]
    best_lv = np.full(tot, FILL_FLOOR)
    best_q = np.zeros(tot, np.int64)
    for q, slope in enumerate(FILL_TILT):
        mn = np.minimum.reduceat(vals - slope * pos, offs)
        better = mn > best_lv
        best_lv = np.where(better, mn, best_lv)
        best_q = np.where(better, q, best_q)
    codes = _fill_codes(best_lv)
    # The per-frame path rounds onto the grid, then walks the code down while the level it names
    # is still above the run's own ceiling. Rounding to nearest overshoots by at most half a
    # step, so one pass is enough; the loop is here for the argument, not the data.
    for _ in range(2):
        lev = np.where(codes > 0, FILL_FLOOR + codes * _FILL_STEP, -1e9)
        over = lev > best_lv + 1e-9
        if not over.any():
            break
        codes = np.where(over, codes - 1, codes)
    out = []
    at = 0
    for f in range(nfr):
        n = int(nrun[f])
        out.append([(int(codes[k]), int(best_q[k])) for k in range(at, at + n)])
        at += n
    return out


def run_fill_words(cap_db, b_band, mode="safe"):
    """
    What the encoder sends: one (level, slope) pair per dead run.

    mode="safe" picks the run's level as loud as its own ceiling allows without exceeding it
    anywhere inside it. For a candidate slope s the loudest legal middle is the tightest bin,

        L(s) = min over bands j in the run of ( cap[j] - s * p[j] )

    and the encoder keeps the s that makes that minimum largest. The level word is rounded DOWN,
    because a code that rounds up would make the transmitted floor illegal, and the decoder
    would be playing noise the encoder never measured.

    mode="mean" fills at the run's own average energy and takes no slope. This is what the early
    experiment did, and it is kept because it is the option that SOUNDS most like air, for the
    one reason its level is set by the run rather than by its worst bin. Measured, that is the
    difference between inaudible and audible: about one filled band in five ends up above its
    own mask, and the worst of them by more than 40 dB.

    cap_db is per band. How that ceiling is worked out is a masking question and lives with the
    mask, not here.
    """
    starts, ends = _dead_bounds(b_band)
    if starts.size == 0:
        return []
    cap = np.asarray(cap_db, np.float64)
    if mode == "mean":
        # np.mean on the run, not a reduced sum: a long run's mean is what fill_code rounds,
        # and a different summation order can move that rounding.
        return [(fill_code(float(np.mean(cap[int(s):int(e)]))), 0)
                for s, e in zip(starts, ends)]
    lengths = ends - starts
    idx = np.flatnonzero(np.asarray(b_band) <= 0)
    group = np.cumsum(lengths) - lengths
    lo = starts.astype(np.float64)
    hi = (ends - 1).astype(np.float64)
    rid = np.repeat(np.arange(starts.size), lengths)
    mid = (lo[rid] + hi[rid]) * 0.5
    half = np.maximum((hi[rid] - lo[rid]) * 0.5, 1.0)
    p = (idx.astype(np.float64) - mid) / half
    cap_d = cap[idx]
    best_lv = np.full(starts.size, FILL_FLOOR)
    best_q = np.zeros(starts.size, np.int64)
    for q, slope in enumerate(FILL_TILT):
        mn = np.minimum.reduceat(cap_d - slope * p, group)
        better = mn > best_lv
        best_lv = np.where(better, mn, best_lv)
        best_q = np.where(better, q, best_q)
    out = []
    for lv, q in zip(best_lv, best_q):
        lv = float(lv)
        code = fill_code(lv)
        while code and fill_level(code) > lv + 1e-9:
            code -= 1
        out.append((code, int(q)))
    return out


def band_padded_max(A3, W):
    """The widest bin a band owns, with the padding's columns left out.

    A flat stack is never padded, so this is `max(axis=-1)` on that path and the flat grid cannot
    tell the two calls apart. Written out this way because a band's own row can be all negative,
    where a plain max would return a padded zero and hand the band the depth of silence.
    """
    if W is None:
        return np.asarray(A3).max(axis=-1)
    W = np.asarray(W, np.int64)
    col = np.arange(np.asarray(A3).shape[-1], dtype=np.int64)
    return np.where(col < W[:, None], np.asarray(A3), -np.inf).max(axis=-1)


def band_padded_min(A3, W):
    """The quietest bin a band owns, for the same reason and with the same flat-path identity."""
    if W is None:
        return np.asarray(A3).min(axis=-1)
    W = np.asarray(W, np.int64)
    col = np.arange(np.asarray(A3).shape[-1], dtype=np.int64)
    return np.where(col < W[:, None], np.asarray(A3), np.inf).min(axis=-1)


def band_fill_level(A_band, W=None):
    """
    The level a dead band is filled to: its own energy, in dB. Nothing else decides it.

    There is no mask ceiling, and the trade being made should be stated rather than buried.
    Capping a dead band at the quietest threshold inside it - which is what this function used to
    do, and what the `capped` arm in fill_audit.py still puts back - measures on the first 20 s of
    moz.wav at 24 kbit/s as 6.3% of dead bands filled and zero bins above their own mask, against
    48.8% filled and 38.1% of filled bins over mask, the worst by 38 dB, with no ceiling.

    The ceiling lost that argument on the excitation score, not on a hunch: capped EAR 1.74 against
    1.74 for filling nothing at all, and 0.46 for filling everything. A law that cannot beat silence
    is not a safety property, it is a mute button with a proof attached. ES ranked the arms the
    other way at every rate measured, which is the reason it is not the ruler for this field -
    see rsc3_ear.py, and the table in fill_audit.py's docstring.

    `W` is the per-band bin count. A padded stack is the same row for a wide band and a narrow one,
    so the narrow band's energy has to be divided by the bins it actually owns: taking the mean of
    the padded row would fill it at a level its own energy never asked for, and the error is not
    small - a band 6 bins wide inside a 64-wide stack reads nearly six times too quiet.
    """
    A = np.asarray(A_band)
    if W is None:
        return 10.0 * np.log10(np.maximum((A ** 2).mean(axis=-1), 10 ** FILL_FLOOR))
    W = np.asarray(W, np.float64)
    return 10.0 * np.log10(np.maximum((A ** 2).sum(axis=-1) / W, 10 ** FILL_FLOOR))
def shape_reg(sr, n2, width, edges=None):
    """Which bands the shape field covers: band centres above SHAPE_F0. Derived, never sent -
    the decoder already knows sr, n2 and width from the header, and a field whose position is
    derived is a field that costs nothing to describe. Both sides call this one function, so
    the region cannot drift between them.

    `edges` is the ragged grid's band bounds. Left out, the flat grid's centres come out of the
    same helper through the same mid-bin arithmetic, which is why this is not a branch.
    """
    if edges is None:
        edges = np.arange(0, (n2 // 2) + 1, int(width), dtype=np.int64)
        if int(edges[-1]) != n2 // 2:
            edges = np.append(edges, n2 // 2)
    return band_centres(edges, sr, n2) >= SHAPE_F0


def shape_block(flags):
    """Bands per shape word, read off the header like the region is. Not sending a file's
    geometry is how a decoder gets to disagree with the encoder about it, and this one is
    worth header bits rather than a per-frame field. The unit bit wins over the shift, so a
    file that sets both still reads as one band instead of as a width nobody wrote."""
    flags = int(flags)
    if flags & SHAPE_UNIT:
        return SHAPE_BLOCK_BAND
    return SHAPE_BLOCK << ((flags & SHAPE_BLOCK_SHIFT) >> SHAPE_BLOCK_SHIFT_W)


def shape_block_shift(block):
    """The header bits that say `block`, which is shape_block's inverse and the encoder's
    only way to be honest about what it wrote. An unrepresentable width is refused here
    rather than encoded as something a decoder will misread into a different stream.
    One band is the unit bit, not a shift, so the value returned is already in the same
    units as the two-bit field: the caller shifts it by SHAPE_BLOCK_SHIFT_W."""
    if int(block) == SHAPE_BLOCK_BAND:
        return SHAPE_UNIT >> SHAPE_BLOCK_SHIFT_W
    k, b = 0, SHAPE_BLOCK
    while b < int(block):
        b, k = b << 1, k + 1
    if b != int(block) or k > 3:
        raise ValueError(f"shape block {int(block)} is not 1 or a power-of-two multiple of "
                         f"{SHAPE_BLOCK} up to 16")
    return k


def shape_codes(cap_db, b):
    """Each dead band's own level rounded onto the fill word grid. Live bands are 0: the
    shape field never describes a band the mantissas already carry."""
    c = np.round((np.maximum(np.asarray(cap_db, np.float64), FILL_FLOOR) - FILL_FLOOR)
                 / _FILL_STEP)
    c = np.clip(c, 0, _FILL_MAX).astype(np.int64)
    c[np.asarray(b) > 0] = 0
    return c


def _air_keep(level, peak_db):
    """Power gain for one block, and its power-mean level in dB.

    Zero means the word is silence. A partial plus empty neighbours has a flatness near 0,
    and painting the power mean there is a hiss across the whole block. A block far under
    the frame peak is treble the signal barely has, and the same hiss reads as an artifact
    there even when the bands are flat. Both fades are in power, and they multiply.
    """
    lvl = np.asarray(level, np.float64)
    pw = 10.0 ** (lvl / 10.0)
    am = float(pw.mean())
    floor_p = 10.0 ** (FILL_FLOOR / 10.0)
    if not np.isfinite(am) or am <= floor_p:
        return 0.0, FILL_FLOOR
    gm = float(np.exp(np.mean(np.log(np.maximum(pw, floor_p)))))
    flat = gm / am
    db = 10.0 * np.log10(am)
    if flat <= SHAPE_FLAT_LO:
        fg = 0.0
    elif flat >= SHAPE_FLAT_HI:
        fg = 1.0
    else:
        fg = (flat - SHAPE_FLAT_LO) / (SHAPE_FLAT_HI - SHAPE_FLAT_LO)
    below = float(peak_db) - db
    if below >= SHAPE_DEPTH_OFF:
        dg = 0.0
    elif below <= SHAPE_DEPTH_FULL:
        dg = 1.0
    else:
        dg = (SHAPE_DEPTH_OFF - below) / (SHAPE_DEPTH_OFF - SHAPE_DEPTH_FULL)
    return fg * dg, db


def _fill_codes(level_db):
    """`fill_code` on an array. Same round, same clip."""
    x = (np.maximum(np.asarray(level_db, np.float64), FILL_FLOOR) - FILL_FLOOR) / _FILL_STEP
    return np.clip(np.round(x), 0, _FILL_MAX).astype(np.int64)


def _block_codes(chunks, peak_db):
    """One code per row of `chunks`. The same gate as `_air_keep`, on every block at once.

    A frame of treble is about sixty of these, and calling the scalar gate on each one
    was a numpy launch per pair. The means are over the row, which for these widths is
    the same sum the scalar path reduces.
    """
    pw = 10.0 ** (np.asarray(chunks, np.float64) / 10.0)
    am = pw.mean(axis=1)
    floor_p = 10.0 ** (FILL_FLOOR / 10.0)
    dead = ~np.isfinite(am) | (am <= floor_p)
    logged = np.log(np.maximum(pw, floor_p))
    gm = np.exp(logged.mean(axis=1))
    flat = np.where(dead, 0.0, gm / am)
    db = np.where(dead, FILL_FLOOR, 10.0 * np.log10(np.maximum(am, floor_p)))
    span_f = SHAPE_FLAT_HI - SHAPE_FLAT_LO
    span_d = SHAPE_DEPTH_OFF - SHAPE_DEPTH_FULL
    fg = np.clip((flat - SHAPE_FLAT_LO) / span_f, 0.0, 1.0)
    # A scalar peak is the one frame block_shape has. A vector is one peak per
    # row, so a whole window of blocks can share this call. The subtraction is
    # the same one the scalar gate does.
    peak = np.asarray(peak_db, np.float64)
    below = (float(peak) if peak.ndim == 0 else peak) - db
    dg = np.clip((SHAPE_DEPTH_OFF - below) / span_d, 0.0, 1.0)
    gain = np.where(dead, 0.0, fg * dg)
    fade = (gain > 0.0) & (gain < 1.0)
    if fade.any():
        db = db.copy()
        db[fade] = db[fade] + 10.0 * np.log10(gain[fade])
    out = np.zeros(chunks.shape[0], np.int64)
    use = gain > 0.0
    if use.any():
        out[use] = _fill_codes(db[use])
    return out


def block_shape(level_db, block, peak_db):
    """One code per block of dead treble, or 0 when that block is not air.

    The level is the power mean of the band energies, not the mean of their decibels, and
    only once the block has passed the flatness and depth knees in `_air_keep`. Averaging
    decibels would sit a bright partial under a run of quiet neighbours. Averaging power
    across a partial and its empty neighbours is the opposite mistake, and it is the one
    this gate refuses: those neighbours would play at the partial's level. The code is what
    the decoder plays, so the rounding is the level, not a ceiling to stay under.
    """
    level = np.asarray(level_db, np.float64)
    m = int(level.size)
    if m == 0:
        return np.zeros(0, np.int64)
    block = int(block)
    nblk = (m + block - 1) // block
    out = np.zeros(nblk, np.int64)
    nfull = m // block
    if nfull:
        out[:nfull] = _block_codes(level[:nfull * block].reshape(nfull, block), peak_db)
    if nfull < nblk:
        gain, db = _air_keep(level[nfull * block:], peak_db)
        if gain > 0.0:
            if gain < 1.0:
                db = db + 10.0 * np.log10(gain)
            out[nfull] = fill_code(db)
    return out


def shape_window(level_db, bits, reg, block=SHAPE_BLOCK):
    """Shape field of every frame. The codes match `shape_field` one frame at a time.

    The gate does not care which run a block came from, only the block's bands
    and that frame's peak. Stacking the blocks is one launch instead of one
    per pair, which is what the rate solve was repeating for every plane count
    it tried.
    """
    level = np.asarray(level_db, np.float64)
    bits = np.asarray(bits)
    if level.ndim == 1:
        level = level.reshape(1, -1)
        bits = np.asarray(bits).reshape(1, -1)
    nfr = int(level.shape[0])
    block = int(block)
    reg = np.asarray(reg, bool)
    fields = []
    groups = {}
    peaks_g = {}
    where = {}
    for f in range(nfr):
        row_l = level[f]
        peak = float(row_l.max()) if row_l.size else FILL_FLOOR
        row = []
        runs = dead_runs(bits[f])
        for ri, r in enumerate(runs):
            sel = r[reg[r]]
            if sel.size == 0:
                row.append(None)
                continue
            nblk = (int(sel.size) + block - 1) // block
            dest = np.zeros(nblk, np.int64)
            row.append(dest)
            nfull = int(sel.size) // block
            if nfull:
                groups.setdefault(block, []).append(
                    row_l[sel[:nfull * block]].reshape(nfull, block))
                peaks_g.setdefault(block, []).append(np.full(nfull, peak, np.float64))
                where.setdefault(block, []).append((dest, 0, nfull))
            tail = int(sel.size) - nfull * block
            if tail:
                groups.setdefault(tail, []).append(row_l[sel[nfull * block:]].reshape(1, tail))
                peaks_g.setdefault(tail, []).append(np.full(1, peak, np.float64))
                where.setdefault(tail, []).append((dest, nfull, 1))
        fields.append(row)
    for width, parts in groups.items():
        codes = _block_codes(np.concatenate(parts, axis=0), np.concatenate(peaks_g[width]))
        at = 0
        for dest, start, n in where[width]:
            dest[start:start + n] = codes[at:at + n]
            at += n
    return fields


def shape_field(level_db, b, reg, block=SHAPE_BLOCK):
    """The shape grammar of one frame, as one block-code stream per dead run, parallel to
    dead_runs(b). `level_db` is each band's own energy, and the frame peak taken from it is
    what "not a lot of treble" is measured against. None where the region does not touch
    the run, which is derivable from b and costs nothing, and a run whose blocks round to
    silence sends a single flag bit."""
    level = np.asarray(level_db, np.float64)
    peak = float(level.max()) if level.size else FILL_FLOOR
    field = []
    for r in dead_runs(b):
        sel = r[reg[r]]
        if sel.size == 0:
            field.append(None)
            continue
        field.append(block_shape(level[sel], block, peak))
    return field


def shape_expand(field, b, reg, block=SHAPE_BLOCK):
    """The per-band words the reconstruct formula uses, derived from the per-run streams. Both
    sides take this exact path - the encoder before synthesising, the decoder after reading -
    so what the encoder measures is the decoder's sound rather than its intent."""
    out = np.zeros(len(b), np.int64)
    for r, lv in zip(dead_runs(b), field):
        if lv is None:
            continue
        sel = r[reg[r]]
        m = (sel.size + block - 1) // block
        for t, j in enumerate(sel):
            c = int(lv[min(t // block, m - 1)])
            if c > 0:
                out[int(j)] = c
    return out


def write_shape(w, field):
    """Per touched run: 1 flag bit; if anything is lit, the first block's absolute word, and
    for a multi-block run a 5-bit Rice parameter and the delta stream. Deltas rather than words
    because mask shapes are smooth, and a delta that says "same" costs k+1 bits."""
    for lv in field:
        if lv is None:
            continue
        if not lv.any():
            w.put(0, 1)
            continue
        w.put(1, 1)
        w.put(int(lv[0]), FILL_BITS)
        if lv.size > 1:
            z = zz_vec(np.diff(lv).astype(np.int64))
            k = pick_k(z)
            w.put(k, 5)
            write_rice(w, z, k)


def read_shape(r, b, reg, block=SHAPE_BLOCK):
    """The mirror: runs and block counts come from b, so this reads exactly what was written."""
    out = np.zeros(len(b), np.int64)
    for rv in dead_runs(b):
        sel = rv[reg[rv]]
        if sel.size == 0:
            continue
        if not r.get(1):
            continue
        lv = [r.get(FILL_BITS)]
        m = (sel.size + block - 1) // block
        if m > 1:
            k = r.get(5)
            d = [unz(v) for v in read_rice(r, m - 1, k)]
            lv.extend(lv[-1] + dt for dt in d)
        for t, j in enumerate(sel):
            c = int(lv[min(t // block, m - 1)])
            if c > 0:
                out[int(j)] = c
    return out


def shape_cost(field):
    """What write_shape would charge, for the estimator."""
    tot = 0
    for lv in field:
        if lv is None:
            continue
        tot += 1
        if lv.any():
            tot += FILL_BITS
            if lv.size > 1:
                z = zz_vec(np.diff(lv).astype(np.int64))
                k = pick_k(z)
                _, wd = rice_fields(z, k)
                tot += 5 + int(wd.sum())
    return tot


# ------------------------------------------------------------- pyramid pulses
# A live band is one gain and one shape. The gain is the band's energy. The shape is a
# signed integer vector on the L1 pyramid, length = every bin in the band, and the
# reconstruction is gain * y / ||y||. K is however many pulses the band's own bits can
# hold. Dead bands are not touched, so noise fill on a band the allocator left closed
# stays noise. The index is the combinatorial number of the vector, written in 16-bit
# chunks so a Luau port never holds the whole integer in one bit32 op. K stops at 64
# because that is already more pulses than a 16-bin band can usefully spend.
PVQ_K_MAX = 64
# How far the tables go, as distinct from how far a band is allowed to reach unless it is told
# to. The index of a K-pulse vector is the whole cost of K, so K is not free and the cap is a
# rate decision rather than a size limit - but the tables are what make a named K decodable at
# all, and every K an old file can name is already inside this, which is why raising the ceiling
# for a new encode cannot make an old file decode differently.
#
# It was worth asking whether 64 is the wrong cap, and it is not. Widening it to 128 and 256 was
# measured on moz.wav: nothing at all changes at 12 or 24 kbit/s, and at 64 kbit/s it buys
# 20.30 -> 20.57 dB for 1% more bytes, which is a wash. Taking it *down* is what moves, ES
# dropping from 20.30 to 18.91 at 32 pulses and to 15.68 at 16, so the marginal pulse is worth
# roughly what its index costs right up to about 64 and not much past that. That is what the
# rule in pvq_k_for_depth already says, which is the reason it is written as a budget and not a
# constant: the encoder is choosing K the way it chooses depth, and on this material both land
# on the same number.
PVQ_K_TABLE = 256
# How far the pyramid tables reach in bins, which is not the same question as how wide a band the
# encoder writes. A band wider than this is coded by the recursive count, and that is exact but it
# walks a Python stack one pulse deep: a 32-bin band at a low rate recursed nine hundred frames
# deep and died in the decoder rather than in the encoder, which is the worst place for it, since
# the encoder's own measure still said the file was good. The reach is therefore a capability the
# tables have to hold, not a preference about what looks tidy.
#
# Building to 64 bins costs 3 ms of import and nothing else, so the width an encoder is allowed to
# write is set by BAND_MAX in rsc3_encode, which reads this, rather than by what the tables happen
# to hold. What a wider band does *not* get for free is speed: past 62 bits of index the compiled
# walk stands aside and the reference walk answers, and an index that big arrives long before the
# band does anything interesting.
_PVQ_N = 64
_PVQ_COUNT = {}


def _pvq_tables(n_max, k_max):
    """V(n, k) for the band width this codec actually uses. The recurrence is the one
    pvq_count walks. A list beats a dict lookup on every pulse of every band."""
    tab = [[0] * (k_max + 1) for _ in range(n_max + 1)]
    for n in range(1, n_max + 1):
        tab[n][0] = 1
    for k in range(1, k_max + 1):
        tab[1][k] = 2
    for n in range(2, n_max + 1):
        row, prev = tab[n], tab[n - 1]
        acc = row[0]
        for k in range(1, k_max + 1):
            acc = acc + prev[k] + prev[k - 1]
            row[k] = acc
    bits = [[(v - 1).bit_length() if v > 1 else 0 for v in row] for row in tab]
    return tab, bits


_PVQ_TAB, _PVQ_BITS = _pvq_tables(_PVQ_N, PVQ_K_TABLE)

# The same table as one numpy integer array, clamped to the bound a walk's index is checked
# against, so a compiled walk can hold the whole search in int64. A count larger than the bound
# becomes the bound, and that is exact rather than close: an index below the bound is below the
# true count as well, so every comparison lands in the same place, and a count that large is
# never the one subtracted.
_PVQ_BOUND = 1 << 62
_PVQ_CNT = np.zeros((_PVQ_N + 1, PVQ_K_TABLE + 1), np.int64)
_PVQ_NBITS = np.zeros((_PVQ_N + 1, PVQ_K_TABLE + 1), np.int64)
for _n in range(_PVQ_N + 1):
    for _k in range(PVQ_K_TABLE + 1):
        _v = _PVQ_TAB[_n][_k]
        _PVQ_CNT[_n, _k] = _v if _v.bit_length() <= 62 else _PVQ_BOUND
        _PVQ_NBITS[_n, _k] = _PVQ_BITS[_n][_k]


def pvq_claims(b):
    """Every live band. Those are the ones whose scalar mantissas are not in the file.
    A dead band has no scalar field to replace."""
    return np.asarray(b) > 0


def pvq_count(n, k):
    """How many signed integer vectors of length n have L1 norm k. The zero vector is the
    one vector of norm 0. Length 1 is just +k and -k."""
    n, k = int(n), int(k)
    if k < 0 or n <= 0:
        return 0
    if n <= _PVQ_N and k <= PVQ_K_TABLE:
        return _PVQ_TAB[n][k]
    hit = _PVQ_COUNT.get((n, k))
    if hit is not None:
        return hit
    if k == 0:
        v = 1
    elif n == 1:
        v = 2
    else:
        # Last coordinate 0, or +m, or -m. This is the split the index walks.
        v = pvq_count(n, k - 1) + pvq_count(n - 1, k) + pvq_count(n - 1, k - 1)
    _PVQ_COUNT[(n, k)] = v
    return v


def _index_bits(n, k):
    v = pvq_count(n, k)
    if v <= 1:
        return 0
    return (v - 1).bit_length()


def _gamma_bits(k):
    return 2 * (int(k).bit_length() - 1) + 1


def _write_gamma(w, k):
    """Elias gamma. K = 1 is a single 1-bit, which is the common low-rate band."""
    k = int(k)
    z = k.bit_length() - 1
    if z:
        w.put(0, z)
    w.put(k, z + 1)


def _read_gamma(r):
    z = 0
    while r.get(1) == 0:
        z += 1
        if z > 16:
            break
    if z == 0:
        return 1
    return (1 << z) | r.get(z)


# --------------------------------------------------------- rank entropy coding
#
# The pyramid shape index names one of up to 2**107 pulse vectors, and the placer
# uses a few thousand of them, spread over the whole codebook, so no bit of the
# index is biased on its own. What is biased is the vector: pulses land on the loud
# bins, magnitudes repeat from frame to frame, and most coordinates are small. The
# coder is therefore a range coder over the combinadic walk itself - the recursion
# `pvq_count` splits the codebook on, last coordinate first, remaining pulses as
# the state - with adaptive frequencies per (previous frame's pulse at this bin,
# pulses remaining). Coding the walk rather than the index's bits is the whole
# point: the bits of the index-value carry no frame-to-frame context, and the
# walk's decisions are the coordinates a sustained spectrum repeats. The model is
# rebuilt from the symbols on both sides, so it costs no bits in the file, and it
# is carried across the frames of one channel.
#
# A frame's indexes are one segment: the bytes are length-prefixed in the bit
# grammar, and the segment carries its own flush. That is what lets a decoder that
# reads a whole bit grammar step out of it for one field and back in again - a
# range coder fed from, and feeding into, the shared bitstream would hold bits of
# the next field in its lookahead when the field ends, and the resync would be a
# guess. The price is the length word (24 bits a frame) and the flush (a handful of
# bytes a frame); measured against what the fixed width spends, both are noise.

_RANK_TOT = 4096
_RANK_LEN_BITS = 24
_RANK_MAX = (1 << 16) - 1
_RANK_HALF = 1 << 15
_RANK_Q1 = 1 << 14
_RANK_Q3 = 3 << 14


class _RankModel:
    """Adaptive counts for the combinadic walk's branch decisions.

    The walk codes a band's pulse vector from its last coordinate down, exactly the
    recursion the combinadic index is built from: at each coordinate the remaining
    pulse count `krem` bounds the magnitude, and the sign is one more choice. The
    context for both choices is (previous frame's pulse at this same bin, krem) -
    the previous frame is the strongest predictor a sustained spectrum has, and it
    is one the decoder holds for free, because it decoded that frame and unranked
    the same vector a frame ago. `prev` is that state: band index to its last pulse
    vector, updated after each band on both sides at the same point.

    Counts halve back toward uniform at _RANK_TOT/2 total, which keeps every
    symbol's scaled frequency at least 1 - the arithmetic coder's splits are never
    empty, and a symbol nobody has sent yet keeps a price instead of becoming
    impossible.
    """

    __slots__ = ("mag", "sign", "prev")

    def __init__(self):
        self.mag = {}
        self.sign = {}
        self.prev = {}

    @staticmethod
    def _cumfreq(counts):
        total = sum(counts)
        cum = [0]
        acc = 0
        for c in counts:
            acc += c
            cum.append(acc * _RANK_TOT // total)
        return cum

    def mag_cum(self, key, nomag):
        c = self.mag.get(key)
        if c is None:
            c = [1] * nomag
            self.mag[key] = c
        elif len(c) < nomag:
            c.extend([1] * (nomag - len(c)))
        return self._cumfreq(c)

    def mag_update(self, key, sym):
        c = self.mag[key]
        c[sym] += 1
        if sum(c) >= _RANK_TOT // 2:
            self.mag[key] = [(x + 1) >> 1 or 1 for x in c]

    def sign_cum(self, key):
        c = self.sign.get(key)
        if c is None:
            c = [1, 1]
            self.sign[key] = c
        total = c[0] + c[1]
        mid = max(1, min(_RANK_TOT - 1, c[0] * _RANK_TOT // total))
        return [0, mid, _RANK_TOT]

    def sign_update(self, key, sym):
        c = self.sign[key]
        c[sym] += 1
        if c[0] + c[1] >= _RANK_TOT // 2:
            self.sign[key] = [(c[0] + 1) >> 1 or 1, (c[1] + 1) >> 1 or 1]


class _RankEncoder:
    __slots__ = ("low", "high", "pending", "bits")

    def __init__(self):
        self.low = 0
        self.high = _RANK_MAX
        self.pending = 0
        self.bits = bytearray()

    def _emit(self, bit):
        self.bits.append(bit)
        if self.pending:
            self.bits.extend([1 - bit] * self.pending)
            self.pending = 0

    def encode(self, cum_lo, cum_hi):
        rng = self.high - self.low + 1
        new_high = self.low + (rng * cum_hi) // _RANK_TOT - 1
        new_low = self.low + (rng * cum_lo) // _RANK_TOT
        self.low = new_low
        self.high = new_high if new_high >= new_low else new_low
        while True:
            if self.high < _RANK_HALF:
                self._emit(0)
                self.low <<= 1
                self.high = (self.high << 1) | 1
            elif self.low >= _RANK_HALF:
                self._emit(1)
                self.low = (self.low - _RANK_HALF) << 1
                self.high = ((self.high - _RANK_HALF) << 1) | 1
            elif self.low >= _RANK_Q1 and self.high < _RANK_Q3:
                self.pending += 1
                self.low = (self.low - _RANK_Q1) << 1
                self.high = ((self.high - _RANK_Q1) << 1) | 1
            else:
                break

    def finish(self):
        self.pending += 1
        self._emit(0 if self.low < _RANK_Q1 else 1)
        return np.packbits(np.frombuffer(bytes(self.bits), dtype=np.uint8)).tobytes()


class _RankDecoder:
    __slots__ = ("data", "at", "low", "high", "code")

    def __init__(self, data):
        self.data = bytes(data)
        self.at = 0
        self.low = 0
        self.high = _RANK_MAX
        self.code = 0
        for _ in range(16):
            self.code = (self.code << 1) | self._raw_bit()

    def _raw_bit(self):
        byte_at = self.at >> 3
        if byte_at >= len(self.data):
            self.at += 1
            return 0
        bit = (self.data[byte_at] >> (7 - (self.at & 7))) & 1
        self.at += 1
        return bit

    def decode(self, cum):
        rng = self.high - self.low + 1
        scaled = ((self.code - self.low + 1) * _RANK_TOT - 1) // rng
        sym = bisect.bisect_right(cum, scaled) - 1
        if sym < 0:
            sym = 0
        elif sym >= len(cum) - 1:
            sym = len(cum) - 2
        new_high = self.low + (rng * cum[sym + 1]) // _RANK_TOT - 1
        new_low = self.low + (rng * cum[sym]) // _RANK_TOT
        self.low = new_low
        self.high = new_high if new_high >= new_low else new_low
        bit = sym
        while True:
            if self.high < _RANK_HALF:
                self.low <<= 1
                self.high = (self.high << 1) | 1
                self.code = (self.code << 1) | self._raw_bit()
            elif self.low >= _RANK_HALF:
                self.low = (self.low - _RANK_HALF) << 1
                self.high = ((self.high - _RANK_HALF) << 1) | 1
                self.code = ((self.code - _RANK_HALF) << 1) | self._raw_bit()
            elif self.low >= _RANK_Q1 and self.high < _RANK_Q3:
                self.low = (self.low - _RANK_Q1) << 1
                self.high = ((self.high - _RANK_Q1) << 1) | 1
                self.code = ((self.code - _RANK_Q1) << 1) | self._raw_bit()
            else:
                break
        return bit


def _rank_walk(items, model, enc):
    """One pass over a frame's pulse vectors along the combinadic walk.

    With an encoder attached the symbols are coded; without one they are only
    learned from. Both forms update the model identically, because the model is a
    function of the pulse vectors themselves: a frame written at the fixed width
    still teaches it, on the writer side from the vectors it placed and on the
    reader side from the vectors it unranked out of the fixed indexes. That is
    what keeps a cold model from being starved by its own fallback - the segment
    has to be allowed to lose its first frames and learn from them anyway.
    """
    for y, j in items:
        y = [int(v) for v in y]
        prev = model.prev.get(int(j))
        krem = sum(abs(v) for v in y)
        for pos in range(len(y) - 1, -1, -1):
            py = prev[pos] if prev is not None and len(prev) == len(y) else 0
            key = (py, krem)
            v = y[pos]
            cum = model.mag_cum(key, krem + 1)
            if enc is not None:
                enc.encode(cum[abs(v)], cum[abs(v) + 1])
            model.mag_update(key, abs(v))
            if v:
                scum = model.sign_cum(key)
                s = 0 if v > 0 else 1
                if enc is not None:
                    enc.encode(scum[s], scum[s + 1])
                model.sign_update(key, s)
            krem -= abs(v)
        model.prev[int(j)] = tuple(y)


def _rank_segment(items, model=None):
    """Range-code one frame's pulse vectors along the combinadic walk.

    items are (pulse vector, band index) in field order. Each vector is coded from
    its last coordinate down - the recursion `pvq_count` splits on - with the pulse
    count still unplaced bounding the next magnitude. Coding the walk instead of
    the index's bits is what lets the model condition on the previous frame: the
    index is a number whose bits carry no such context, while the walk's decisions
    are the coordinates themselves.
    """
    if model is None:
        model = _RankModel()
    enc = _RankEncoder()
    _rank_walk(items, model, enc)
    return enc.finish()


def _rank_learn(items, model):
    """Teach the model from pulse vectors recovered out of the fixed-width form."""
    _rank_walk(items, model, None)


def _rank_unsegment(specs, data, model=None):
    """Mirror of _rank_segment. specs are (bin count, pulse count, band index)."""
    if model is None:
        model = _RankModel()
    dec = _RankDecoder(data)
    out = []
    for w, k, j in specs:
        w = int(w)
        krem = int(k)
        prev = model.prev.get(int(j))
        y = [0] * w
        for pos in range(w - 1, -1, -1):
            py = prev[pos] if prev is not None and len(prev) == w else 0
            key = (py, krem)
            cum = model.mag_cum(key, krem + 1)
            m = dec.decode(cum)
            model.mag_update(key, m)
            if m:
                scum = model.sign_cum(key)
                s = dec.decode(scum)
                model.sign_update(key, s)
                y[pos] = -m if s else m
            krem -= m
        model.prev[int(j)] = tuple(y)
        out.append(pvq_index(np.asarray(y, np.int64))[0])
    return out


def _rank_frame_segment(items, fixed_bits, model):
    """The segment for one frame, or None when the fixed width is cheaper.

    Both shapes are measured and the cheaper is written, the same rule the counts
    field already follows: a segment the model cannot predict (noise-like material
    whose frames do not resemble their predecessors) must not be forced on the file
    just because the flag is set. The model learns from the frame either way - the
    decoder unranks the fixed indexes back into pulse vectors and teaches it the
    same symbols - so a cold model is not starved by losing its first frames.
    Returns (segment or None, index bits including the choice bit).
    """
    seg = _rank_segment(items, model)
    seg_bits = _RANK_LEN_BITS + 8 * len(seg)
    if seg_bits < fixed_bits:
        return seg, 1 + seg_bits
    return None, 1 + int(fixed_bits)


def _put_wide(w, value, width):
    """MSB-first, 16 bits at a time. Writer.put stores the value in an int64."""
    value = int(value)
    left = int(width)
    while left > 0:
        n = 16 if left > 16 else left
        left -= n
        w.put((value >> left) & ((1 << n) - 1), n)


def _enc_pvq(y, n, k):
    """Combinadic index. For a 16-bin band the counts are the table, and the walk
    stays on the same list: slicing a new array per coordinate was most of the cost.
    The split is unchanged, last coordinate 0, then +m, then -m."""
    n = int(n)
    k = int(k)
    if 0 < n <= _PVQ_N and 0 <= k <= PVQ_K_MAX:
        seq = y if isinstance(y, list) else [int(v) for v in y[:n]]
        return _enc_pvq_tab(seq, n, k)
    return _enc_pvq_slow(y, n, k)


def _enc_pvq_tab(y, n, k):
    tab = _PVQ_TAB
    total = 0
    while True:
        if k == 0 or n == 0:
            return total
        if n == 1:
            return total + (0 if y[0] > 0 else 1)
        last = y[n - 1]
        if last == 0:
            n -= 1
            continue
        base = tab[n - 1][k]
        m = -last if last < 0 else last
        if m > 1:
            row = tab[n - 1]
            acc = 0
            for t in range(k - 1, k - m, -1):
                acc += row[t]
            base += acc << 1
        if last < 0:
            base += tab[n - 1][k - m]
        total += base
        n -= 1
        k -= m


def _enc_pvq_slow(y, n, k):
    if k == 0 or n == 0:
        return 0
    if n == 1:
        return 0 if int(y[0]) > 0 else 1
    last = int(y[n - 1])
    if last == 0:
        return _enc_pvq(y[:n - 1], n - 1, k)
    base = pvq_count(n - 1, k)
    m = abs(last)
    for j in range(1, m):
        base += 2 * pvq_count(n - 1, k - j)
    if last < 0:
        base += pvq_count(n - 1, k - m)
    return base + _enc_pvq(y[:n - 1], n - 1, k - m)


def pvq_index(y):
    """Index and codebook size of one signed pulse vector."""
    y = np.asarray(y, np.int64).reshape(-1)
    k = int(np.abs(y).sum())
    n = int(y.size)
    return _enc_pvq(y, n, k), pvq_count(n, k)


def _pvq_shape(index, n, k):
    """The point of the pyramid `index` names, as coefficients from the top bin down.

    The recursion is the shape of the answer, and it wrote a numpy slice per level of itself:
    sixteen slice objects and an array to carry sixteen small integers, for every live band of
    every frame the decoder reads. This is the same walk with no recursion and no slicing.

    The arithmetic is a copy of the recursion's, including the two places where it looks like a
    slip: the +m branch is handed the index as it arrived, and the -m branch is handed the index
    after the one subtraction the check itself needed. Neither gets the subtraction that belongs
    to stepping to the next m. Reading that as symmetry and levelling it up produces a different
    vector for the same index, so this function is written to match, not to look tidy.
    """
    out = []
    while True:
        if k == 0 or n == 0:
            out.extend([0] * n)
            return out
        if n == 1:
            out.append(k if index == 0 else -k)
            return out
        left = pvq_count(n - 1, k)
        if index < left:
            out.append(0)
            n -= 1
            continue
        index -= left
        m = 1
        while m <= k:
            block = pvq_count(n - 1, k - m)
            if index < block:
                out.append(m)
                k -= m
                n -= 1
                break
            index -= block
            if index < block:
                out.append(-m)
                k -= m
                n -= 1
                break
            index -= block
            m += 1
        else:
            out.extend([0] * n)
            return out


def _pvq_shape_fast(index, n, k):
    """The pyramid walk, as int64 coordinates from the top bin down.

    A real stream asks for this a quarter of a million times per decode, and almost every ask is
    inside what the table and a 64-bit index cover, so the check is worth its cost: a width the
    table was built for, a pulse count it holds, an index under the bound. Beyond that the big
    integers are genuinely big and the reference walk is what answers.
    """
    index = int(index)
    n = int(n)
    k = int(k)
    if (_BITS.pvq_walk is not None and 1 <= n <= _PVQ_N and 0 <= k <= PVQ_K_TABLE
            and index.bit_length() <= 62):
        return _BITS.pvq_walk(_PVQ_CNT, index, n, k)
    return np.asarray(_pvq_shape(index, n, k), np.int64)


def pvq_from_index(index, n, k):
    return _pvq_shape_fast(int(index), int(n), int(k))[::-1]


def pvq_synth_band(y, q, E, b):
    """Band energy times the unit-energy shape.

    `q * 2**(E-b)` is the band's L2. E is the exponent stored for that gain, and y
    is the integer point on the pyramid. Dividing by ||y|| puts the gain on the
    band. The tallest bin is then whatever share of the shape it has, and the
    other bins keep theirs.
    """
    y = np.asarray(y, np.float64)
    if int(q) == 0:
        return np.zeros(y.shape, np.float64)
    n2 = float(np.dot(y, y))
    if n2 <= 0.0:
        return np.zeros(y.shape, np.float64)
    gain = int(q) * 2.0 ** (float(E) - float(b))
    return y * (gain / np.sqrt(n2))


def _pvq_place(x, k):
    """Greedy pyramid search. Pulses may stack, so one gain can follow a slope."""
    x = np.asarray(x, np.float64)
    n = int(x.size)
    y = np.zeros(n, np.int64)
    if k <= 0 or n == 0:
        return y, 0.0
    ax = np.abs(x)
    sx = np.sign(x).astype(np.int64)
    sx[sx == 0] = 1
    corr = 0.0
    ny = 0.0
    for _ in range(int(k)):
        score = (corr + ax) ** 2 / (ny + 2.0 * np.abs(y) + 1.0)
        i = int(np.argmax(score))
        if ax[i] <= 0.0:
            break
        ny += 2.0 * abs(int(y[i])) + 1.0
        corr += float(ax[i])
        y[i] += int(sx[i])
    if ny <= 0.0:
        return y, 0.0
    return y, corr / ny


def pvq_k_for_depth(b, width, k_cap=0):
    """Pulses the band's shape bits can hold.

    The shape budget is one bit per bin of the band's depth. The gain is sent
    on its own, in `b` bits, so it stays out of this. K is the largest pyramid
    that fits, which is the resolution the band was given.
    """
    b = int(b)
    width = int(width)
    if b <= 0 or width <= 0:
        return 0
    shape_bits = width * b
    k_hi = PVQ_K_MAX if not k_cap else min(PVQ_K_TABLE, max(int(k_cap), 1))
    bits_row = _PVQ_BITS[width] if 0 < width <= _PVQ_N else None
    best = 1
    for k in range(1, k_hi + 1):
        ib = bits_row[k] if bits_row is not None else _index_bits(width, k)
        if _gamma_bits(k) + ib <= shape_bits:
            best = k
        else:
            break
    return best


def _k_vec(b, width, k_cap):
    """`pvq_k_for_depth` for many bands. The cost grows with K, so the largest K
    that fits is the count of sizes that fit."""
    b = np.asarray(b, np.int64)
    if int(width) > _PVQ_N:
        return np.array([pvq_k_for_depth(int(v), width, k_cap) for v in b], np.int64)
    bits = np.asarray(_PVQ_BITS[int(width)], np.int64)
    gamma = np.array([_gamma_bits(k) for k in range(PVQ_K_TABLE + 1)], np.int64)
    cost = gamma + bits
    shape_bits = np.int64(width) * b
    ok = cost[None, :] <= shape_bits[:, None]
    ok[:, 0] = False
    ok[:, (PVQ_K_MAX if not k_cap else min(int(k_cap), PVQ_K_TABLE)) + 1:] = False
    return np.where(b > 0, ok.sum(axis=1), 0).astype(np.int64)


_PVQ_K_BY_DEPTH = {}


def pvq_k_table(width):
    """K for every depth a band can name, one row per width.

    The reader has to derive K for every pyramid band of every frame, and `pvq_k_for_depth` walks
    the codebook sizes from 1 to PVQ_K_MAX to answer - sixty-odd table lookups per band, which on
    a decoder that reads a quarter of a million bands is the difference between a real-time
    question and a silly one. A depth is at most MAX_BITS, so the whole answer is sixteen numbers
    and it is the same sixteen for every band of every file of this width.
    """
    width = int(width)
    tab = _PVQ_K_BY_DEPTH.get(width)
    if tab is None:
        tab = np.array([pvq_k_for_depth(d, width) for d in range(MAX_BITS + 1)], np.int64)
        _PVQ_K_BY_DEPTH[width] = tab
    return tab


def pvq_gain_width(b, compact=False):
    """How many bits a band's gain costs.

    The full field is `b` bits, but see PVQ_COMPACT_FLAG: the written value is always at least
    2**(b-1), so a compact field carries the excess over that and costs b-1. Depth 1 then costs
    nothing at all, which is right - it had exactly one value to name.
    """
    b = int(b)
    return max(b - 1, 0) if compact else max(b, 0)


def pvq_gain_value(q, b, compact=False):
    """The integer that goes in the gain field.

    The inverse is one shift inside `read_pvq_field`, which is the decoder's hottest loop and does
    not pay a call per band for it.
    """
    b = int(b)
    q = int(q)
    if not compact:
        return q
    # The floor is what `_choose_bands` guarantees; taking the max is not covering for it, it is
    # the one case the guarantee cannot reach: a band whose step underflowed to zero has no gain
    # to send and decodes to silence whichever number is sent.
    return max(q - (1 << (b - 1)), 0) if b >= 1 else 0


def refine_bands(x, y, max_sweeps=8, u_max=16, block=256):
    """Closed-loop shape: move whole pulses until the score stops improving.

    The placer climbs `(x·y)²/(y·y)` one pulse at a time, and that climb is optimal
    for the step it is on, not for the vector it leaves behind. This score is not a
    heuristic either: the gain `q * 2**(E-b)` is chosen from the band's energy before
    the shape is placed, so `||x - g*y/||y||||` is minimised exactly when this ratio is
    maximised. Refinement therefore buys real error, not a proxy of it.

    A sweep tries moving one unit pulse from one of the fullest bins to every bin that
    is empty or already carries the same sign, plus turning one single-pulse bin around.
    The same-sign rule is what makes a move *move* and not an erase: placing a pulse
    against an opposite one would cancel a pair and change `sum(abs(y))`, which is the
    one number the derived counts in this format promise the reader. A cancelled pair
    is not a shape refinement, it is a different K, so cancellation is out of the
    neighbourhood by construction rather than checked after.

    Ties keep the vector as it is. A move that scores the same changes the file for
    nothing, and a codec whose encoder flaps between equal shapes is a codec whose
    measurements drift with its luck.
    """
    x = np.asarray(x, np.float64)
    y = np.asarray(y, np.int64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    if y.ndim == 1:
        y = y.reshape(1, -1)
    y = y.copy()
    rows = x.shape[0]
    for lo in range(0, rows, block):
        hi = min(lo + block, rows)
        xb, yb = x[lo:hi], y[lo:hi]
        n = xb.shape[1]
        v = np.arange(n)
        active = np.abs(yb).sum(axis=1) > 1  # one pulse has nowhere to improve from but its own bin
        for _ in range(max_sweeps):
            if not active.any():
                break
            idx = np.flatnonzero(active)
            xA, yA = xb[idx], yb[idx]
            d = (xA * yA).sum(axis=1)
            qy = (yA * yA).sum(axis=1)
            base = d * d / np.maximum(qy, 1.0)
            # The fullest bins are where a misplaced pulse hurts, so they are the u's.
            order = np.argsort(-np.abs(yA), axis=1)[:, :u_max]
            yu = np.take_along_axis(yA, order, axis=1)
            xu = np.take_along_axis(xA, order, axis=1)
            pu = np.where(yu > 0, 1, np.where(yu < 0, -1, 0))
            has = yu != 0
            # Move (u,v): one unit of sign p leaves u for v. L1 is conserved whenever v
            # does not carry the opposite sign; the +2 on qy is the two unit squares the
            # pulse occupies once, never counted twice.
            dv = d[:, None, None] + pu[:, :, None] * (xA[:, None, :] - xu[:, :, None])
            qv = qy[:, None, None] + 2.0 * pu[:, :, None] * (yA[:, None, :] - yu[:, :, None]) + 2.0
            ok = (has[:, :, None] & (v[None, None, :] != order[:, :, None])
                  & ((yA[:, None, :] == 0) | (np.sign(yA[:, None, :]) == pu[:, :, None])))
            sc = np.where(ok, dv * dv / np.maximum(qv, 1.0), -1.0)
            # Flip: turn one lone pulse around. Its bin's square is untouched, so only
            # the correlation moves. A bin holding several pulses cannot flip one unit
            # without an internal cancel, so only singletons qualify.
            dfl = d[:, None, None] - 2.0 * pu[:, :, None] * xu[:, :, None]
            okf = has[:, :, None] & (np.abs(yu) == 1)[:, :, None]
            sf = np.where(okf, dfl * dfl / np.maximum(qy[:, None, None], 1.0), -1.0)
            flat = np.concatenate([sc.reshape(idx.size, -1), sf.reshape(idx.size, -1)], axis=1)
            pick = flat.argmax(axis=1)
            best = flat[np.arange(idx.size), pick]
            go = best > base + 1e-12 * (1.0 + base)
            if not go.any():
                active[idx] = False
                break
            # The flat layout is [moves: U*n cells, then flips: U cells], so an index is a
            # move while it is under U*n and a flip above it. Reading it as a square grid
            # sends an applied move to bins that were never scored.
            rr = np.arange(idx.size)
            U = min(n, u_max)
            isf = pick >= U * n
            uu = np.where(isf, pick - U * n, pick // n)
            vv = np.where(isf, n, pick % n)
            ub = order[rr, uu]
            pb = pu[rr, uu]
            im = np.flatnonzero(go)
            mv = im[~isf[im]]
            yA[mv, vv[mv]] += pb[mv]
            yA[mv, ub[mv]] -= pb[mv]
            fl = im[isf[im]]
            yA[fl, ub[fl]] -= 2 * pb[fl]
            yb[idx] = yA
            active[idx[~go]] = False
    return y


def _choose_bands(x, b, k_cap=0, refine=False):
    """Gain and shape for many bands at once.

    One row is what `_choose_band` used to do alone: energy in bin order, then
    exactly K greedy pulses. The score is `(corr + |x|)^2 / (ny + 2*|y| + 1)`,
    and a tie keeps the earlier bin. Stacking the rows is the same arithmetic
    per band, which is what makes a loud file's placement cheap. On a machine
    with the JIT the pulses go through the compiled per-band form, which stops
    walking a band once it is done; the block below is the same rule for every
    other box, and `perf_check` is what says they agree.

    `refine` runs `refine_bands` on whatever the placer left, JIT path or not, so
    the two placements arrive at the closed loop from the same vector and agree
    by construction. It is an encoder-only claim: the field, the K and the reader
    see a shape and cannot tell which placed it.
    """
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    b = np.asarray(b, np.int64).reshape(-1)
    nband, width = x.shape
    y = np.zeros((nband, width), np.int64)
    energy = np.zeros(nband, np.float64)
    for i in range(width):
        energy += x[:, i] * x[:, i]
    live = (energy > 0.0) & (b > 0)
    q = np.zeros(nband, np.int64)
    E = np.zeros(nband, np.int64)
    if live.any():
        rms = np.zeros(nband, np.float64)
        rms[live] = energy[live] ** 0.5
        Ee = np.zeros(nband, np.float64)
        Ee[live] = np.ceil(np.log2(rms[live]))
        E = Ee.astype(np.int64)
        step = np.zeros(nband, np.float64)
        step[live] = 2.0 ** (E[live].astype(np.float64) - b[live].astype(np.float64))
        good = live & (step > 0.0)
        ratio = np.zeros(nband, np.float64)
        ratio[good] = rms[good] / step[good]
        lim = (np.int64(1) << np.maximum(b, 0)) - 1
        # The lower clip is not a guard, it is the invariant PVQ_COMPACT_FLAG spends bits on:
        # ratio is rms / 2**(E-b) with E = ceil(log2 rms), so it lands in (2**(b-1), 2**b] and
        # rounding it can never come out under 2**(b-1). Clamping is therefore a no-op on every
        # band that got this far, and the only band it can bite is one whose step underflowed to
        # zero - which decodes to 0 * gain either way, so giving it the floor costs nothing and
        # keeps the field width a function of b alone.
        lo = (np.int64(1) << np.maximum(b - 1, 0)).astype(np.float64)
        qq = np.clip(np.round(ratio), lo, lim.astype(np.float64)).astype(np.int64)
        # A row with b = 0 is not a pyramid band and keeps gain 0, which is what keeps its forced
        # single pulse silent. The floor is only for bands the format will actually write.
        q = np.where(good, qq, np.where(b > 0, lo, 0.0)).astype(np.int64)
        kk = _k_vec(b, width, k_cap)
        if _BITS.pvq_place is not None:
            # One band at a time, so a band that stopped is not walked again. The rule and the
            # arithmetic are the ones just below, in the same order, which is why perf_check can
            # call it a byte-for-byte match rather than a close one.
            y = _BITS.pvq_place(np.ascontiguousarray(x, np.float64),
                                np.where(live, kk, 0).astype(np.int64))
            y[np.abs(y).sum(axis=1) == 0, 0] = 1
            if refine:
                y = refine_bands(x, y)
            return q, y, E
        ax = np.abs(x)
        # A silent bin has no direction. np.sign(0) is 0, which would plant a
        # later pulse with no sign, so a non-negative sample stays positive.
        sx = np.where(x >= 0.0, np.int64(1), np.int64(-1))
        ay = np.zeros((nband, width), np.float64)
        corr = np.zeros(nband, np.float64)
        ny = np.zeros(nband, np.float64)
        left = np.where(live, kk, 0)
        active = left > 0
        rows = np.arange(nband)
        while active.any():
            den = ny[:, None] + 2.0 * ay + 1.0
            num = corr[:, None] + ax
            score = (num * num) / den
            pick = np.argmax(score, axis=1)
            best_ax = ax[rows, pick]
            step_on = active & (best_ax > 0.0)
            if not step_on.any():
                break
            sel = rows[step_on]
            ii = pick[step_on]
            ay_i = ay[sel, ii]
            ny[sel] = ny[sel] + 2.0 * ay_i + 1.0
            corr[sel] = corr[sel] + best_ax[step_on]
            y[sel, ii] += sx[sel, ii]
            ay[sel, ii] += 1.0
            left[sel] -= 1
            active = left > 0
    y[np.abs(y).sum(axis=1) == 0, 0] = 1
    if refine:
        y = refine_bands(x, y)
    return q, y, E


def _synth_bands(y, q, E, b):
    """`pvq_synth_band` on many bands. The pulse vector is small integers, so
    its energy is an exact integer and the square root is the scalar one."""
    yf = np.asarray(y, np.float64)
    n2 = (yf * yf).sum(axis=1)
    gain = np.asarray(q, np.float64) * 2.0 ** (
        np.asarray(E, np.float64) - np.asarray(b, np.float64))
    scale = np.where((np.asarray(q) > 0) & (n2 > 0.0), gain / np.sqrt(n2), 0.0)
    return yf * scale[:, None]


def _choose_band(x, b, k_cap, refine=False):
    """Gain and shape for one band. The batch placer does the work."""
    q, y, E = _choose_bands(np.asarray(x, np.float64).reshape(1, -1), [b], k_cap, refine)
    return int(q[0]), y[0], int(E[0])


# Rows of live bands handed to one placer/refine call. Bands are independent, and the chunk is a
# multiple of `refine_bands`' own 256-row block, so chunking leaves every vector unchanged while
# letting a long file report progress through the part of the encode that used to look frozen.
PVQ_PLAN_CHUNK = 4096


def plan_pvq_frames(A3, E, b, k_cap=0, synth=True, W=None, refine=False, progress=None):
    """Every frame's pyramid bands in one pass.

    `A3` is (frames, bands, bins). The returned records follow `plan_pvq`:
    None on a scalar band, and `(q, y)` on a pyramid band. Exponents on those
    bands are the band-energy exponents. `synth` is the samples reconstruct
    plays. A rate check that only needs the payload skips them.

    `W` is the band's own bin count where the grid is ragged. A pyramid is bought with pulses
    spread over a band's bins, so the number of bins decides both the K its depth names
    (`pvq_k_for_depth`) and the size of the index space the shape is ranked in. Handing the
    placer the padded stack would charge a 6-bin band the index space of the widest band and
    let the placer stop short when the real bins run out; grouping the claimed bands by their
    own width is the one call site that makes a pyramid honest about a ragged grid. The flat
    grid reaches the same answer in one group, because every band shares the one width.

    `progress`, when set, is called with the chunk's row count after each `PVQ_PLAN_CHUNK` rows
    so the CLI status line moves during planning instead of only when frames begin to be written.
    """
    A3 = np.asarray(A3, np.float64)
    E = np.array(E, copy=True)
    b = np.asarray(b)
    frames, nbands, width = A3.shape
    ff, jj = np.nonzero(b > 0)
    recs = [[None] * nbands for _ in range(frames)]
    if ff.size == 0:
        pulses = np.zeros(A3.shape, np.float64) if synth else None
        return recs, pulses, E
    if W is None:
        ws = np.full(nbands, int(width), np.int64)
    else:
        ws = np.asarray(W, np.int64).reshape(-1)
        if ws.size != nbands:
            raise ValueError(f"the stack has {nbands} bands and the geometry {ws.size}")
    pulses = np.zeros(A3.shape, np.float64) if synth else None
    # Group the claimed bands by their own bin count. A group is one batched placer call, and
    # inside it the shape, the K and the index all see one width, which is what keeps the
    # derived counts on both sides identical.
    for w in np.unique(ws[jj]):
        m = ws[jj] == w
        w = int(w)
        fi = ff[m]
        ji = jj[m]
        for lo in range(0, fi.size, PVQ_PLAN_CHUNK):
            hi = min(lo + PVQ_PLAN_CHUNK, fi.size)
            fc = fi[lo:hi]
            jc = ji[lo:hi]
            q, y, Ee = _choose_bands(A3[fc, jc, :w], b[fc, jc], k_cap, refine)
            E[fc, jc] = Ee
            if synth:
                pulses[fc, jc, :w] = _synth_bands(y, q, Ee, b[fc, jc])
            for n in range(fc.size):
                recs[int(fc[n])][int(jc[n])] = (int(q[n]), y[n])
            if progress is not None:
                progress(int(fc.size))
    return recs, pulses, E


def plan_pvq(A, E, b, mant, sr, n2, width, k_cap=0):
    """Per-band records for one frame, the samples to play, and the exponents to store.

    A record is None on a band that stays scalar. Claimed bands are (q, y). The
    returned exponents are the band-energy exponents on those bands and the
    caller's exponents everywhere else, which is what write_frame has to send:
    the decoder rebuilds the gain from that exponent and q.
    """
    A = np.asarray(A, np.float64)
    recs, pulses, E = plan_pvq_frames(
        A.reshape(1, A.shape[0], A.shape[1]),
        np.asarray(E).reshape(1, -1),
        np.asarray(b).reshape(1, -1),
        k_cap=k_cap)
    return recs[0], pulses[0], E[0]


def pvq_bands_cost(recs, b, compact=False, rank=False, rank_model=None):
    """Bits write_frame will spend on the pyramid bands of one frame.

    `compact` is the header flag, not a preference: it decides whether the frame pays the
    per-frame derived-count bit and whether a band pays a count and a whole gain.
    """
    return pvq_field_cost(recs, b, compact, rank=rank, rank_model=rank_model)


def pvq_field_cost(recs, b, compact=False, rank=False, rank_model=None):
    """Bits `write_pvq_bands` will spend, computed without writing them.

    The estimator and the writer have to agree bit for bit or every rate the solve prints is
    wrong in the same direction forever, so this walks the same records the writer is handed,
    in the same order, and asks the same two questions: does every band keep the K its depth
    names, and how wide is each piece.

    With `rank` the index piece is not a width but a segment: the cost is the exact segment
    the writer would emit, which is why the adaptive model is an argument. A caller pricing a
    whole channel passes one model and lets it learn across the loop, the way the writer's
    does; a caller pricing one frame gets a fresh model, which is what the writer does with
    no model handed to it.
    """
    rows = []
    seg_items = []
    for j, rec in enumerate(recs):
        if rec is None:
            continue
        y = np.asarray(rec[1], np.int64)
        k = int(np.abs(y).sum())
        idx = pvq_index(y)[0] if rank else 0
        rows.append((int(b[j]), int(y.size), k, idx))
        if rank:
            seg_items.append((y, j))
    if not rows:
        return 0
    if rank:
        if rank_model is None:
            rank_model = _RankModel()
        fixed_bits = sum(_index_bits(n, k) for _bj, n, k, _idx in rows)
        _seg, idx_bits = _rank_frame_segment(seg_items, fixed_bits, rank_model)
    else:
        idx_bits = None
    if not compact:
        if rank:
            return (sum(_gamma_bits(max(k, 1)) + bj for bj, _n, k, _idx in rows) + idx_bits)
        return sum(_gamma_bits(max(k, 1)) + bj + _index_bits(n, k) for bj, n, k, _idx in rows)
    ktabs = {}
    derived = True
    for bj, n, k, _idx in rows:
        if n not in ktabs:
            ktabs[n] = pvq_k_table(n)
        ktab = ktabs[n]
        derived = derived and (max(k, 1) == int(ktab[min(bj, MAX_BITS)]))
    # An escape frame pays the gamma code as well as the bit that announced it.
    extra = 0 if derived else sum(_gamma_bits(max(k, 1)) for _bj, _n, k, _idx in rows)
    if rank:
        return (1 + extra
                + sum(pvq_gain_width(bj, True) for bj, _n, _k, _idx in rows) + idx_bits)
    return 1 + extra + sum(pvq_gain_width(bj, True) + _index_bits(n, k)
                           for bj, n, k, _idx in rows)


_MODEL_COST = {}


def _model_cost_table(width, hi, compact=False):
    """What one band of each depth costs, as the writer will spend it.

    Depth 0 is not a pyramid. The per-frame derived-count bit is not here: it is one bit for the
    frame, not one per band, and `frame_costs` adds it where the frames are.
    """
    width = int(width)
    hi = max(int(hi), 0)
    hit = _MODEL_COST.get((width, bool(compact)))
    if hit is not None and hit.size > hi:
        return hit
    top = max(hi, MAX_BITS)
    table = np.zeros(top + 1, np.int64)
    ktab = pvq_k_table(width)
    for depth in range(1, top + 1):
        if compact:
            table[depth] = pvq_gain_width(depth, True) + _index_bits(width, int(ktab[depth]))
        else:
            k = pvq_k_for_depth(depth, width)
            table[depth] = _gamma_bits(k) + depth + _index_bits(width, k)
    _MODEL_COST[(width, bool(compact))] = table
    return table


def pvq_model_costs(band_bits, width, compact=False, W=None):
    """Per-frame pyramid bits the rate model charges.

    Same total as `pvq_bands_cost` on a stand-in that puts all K pulses in the
    first bin. The real encoder places those pulses, and the count it writes is
    this K unless a band runs out of energy first. One payload sample corrects
    that. Depth 0 is not a pyramid.

    `W` prices each band with its own bin count. That is not bookkeeping for
    symmetry: the codebook an index is drawn from grows with the bins a pulse
    can sit in, so a 6-bin band at depth d is cheaper than a 64-bin band at the
    same depth, and a model that charges both the widest price makes the rate
    search believe an ERB frame costs more than the file does.
    """
    b = np.asarray(band_bits, np.int64)
    if b.size == 0:
        return np.zeros(b.shape[0], np.int64)
    if W is None:
        table = _model_cost_table(width, int(b.max()), compact)
        return table[b].sum(axis=1)
    W = np.asarray(W, np.int64).reshape(-1)
    if W.size != b.shape[1]:
        raise ValueError(f"the stack has {b.shape[1]} bands and the geometry {W.size}")
    if int(W.min()) == int(W.max()):
        table = _model_cost_table(int(W[0]), int(b.max()), compact)
        return table[b].sum(axis=1)
    out = np.zeros(b.shape[0], np.int64)
    for w in np.unique(W):
        cols = np.flatnonzero(W == w)
        table = _model_cost_table(int(w), int(b.max()), compact)
        out += table[b[:, cols]].sum(axis=1)
    return out


def write_pvq_bands(w, recs, b, compact=False, rank=False, rank_model=None):
    """Every pyramid band of one frame, as one field.

    A band's piece is short and fixed in shape: a pulse count, that band's gain, and the index
    written 16 bits at a time. With 128 live bands that is four put() calls per band, which was
    where a loud file spent the encode; collected into value and width arrays it is one field, and
    the writer packs the frame once.

    The count and the gain go together, because their combined width is well under 63 bits and the
    index cannot: a band with many pulses has an index wider than one numpy integer holds, which is
    the whole reason _put_wide exists.

    `compact` is PVQ_COMPACT_FLAG. It drops the two pieces that named something the decoder can
    derive for itself: the count, because K is `pvq_k_for_depth(b, width)` and `b` is already in
    the counts field, and the gain's top bit, which is always 1. A frame whose placer stopped short
    of K says so with the bit that opens the field and pays the gamma code back for every band in
    it. The escape is there so that the derived count is a claim the reader can always check rather
    than an assumption it has to trust.

    `rank` is RANK_FLAG: the count and gain fields are written exactly as without it, and the
    index bits - all of them, for the frame, in band order - go into one range-coded segment
    behind a 24-bit byte length instead of being spelled out at their fixed widths. The
    segment is closed (it carries its own flush), so the grammar after this field is read
    from a known bit position on both sides. `rank_model` carries the adaptive probabilities
    across the frames of a channel; left out, each call starts a fresh model, which is
    what a reader handed no model does.
    """
    rows = []
    seg_items = []
    derived = True
    ktabs = {}
    for j, rec in enumerate(recs):
        if rec is None:
            continue
        q, y = rec
        y = np.asarray(y, np.int64)
        idx, ncode = pvq_index(y)
        k = max(int(np.abs(y).sum()), 1)
        wj = int(y.size)
        if compact:
            # The same question the estimator asks, asked once here so the flag and the fields
            # cannot disagree about what this frame contains. On a ragged grid the table is a
            # function of the band's own bin count, so one table per width seen, in a dict the
            # flat grid never notices.
            if wj not in ktabs:
                ktabs[wj] = pvq_k_table(wj)
            ktab = ktabs[wj]
            bj = int(b[j])
            if k != int(ktab[bj if bj <= MAX_BITS else MAX_BITS]):
                derived = False
        rows.append((int(b[j]), int(q), k, idx,
                     (int(ncode) - 1).bit_length() if ncode > 1 else 0, wj))
        if rank:
            seg_items.append((y, j))
    if not rows:
        return
    vals = []
    wds = []
    if compact:
        vals.append(1 if derived else 0)
        wds.append(1)
    for bj, q, k, idx, bits, _wj in rows:
        if compact:
            gw = max(bj - 1, 0)
            gv = pvq_gain_value(q, bj, True)
            if derived:
                vals.append(gv)
                wds.append(gw)
            else:
                z = k.bit_length() - 1
                vals.append((k << gw) | gv)
                wds.append(2 * z + 1 + gw)
        else:
            z = k.bit_length() - 1
            vals.append((k << bj) | q)
            wds.append(2 * z + 1 + bj)
        if rank:
            continue
        left = bits
        while left > 0:
            m = 16 if left > 16 else left
            left -= m
            vals.append((idx >> left) & ((1 << m) - 1))
            wds.append(m)
    w.put_fields(np.asarray(vals, np.int64), np.asarray(wds, np.int64))
    if rank:
        if rank_model is None:
            rank_model = _RankModel()
        fixed_bits = sum(bits for _bj, _q, _k, _idx, bits, _wj in rows)
        seg, _seg_bits = _rank_frame_segment(seg_items, fixed_bits, rank_model)
        if seg is None:
            w.put(0, 1)
            fvals = []
            fwds = []
            for _bj, _q, _k, idx, bits, _wj in rows:
                left = bits
                while left > 0:
                    m = 16 if left > 16 else left
                    left -= m
                    fvals.append((idx >> left) & ((1 << m) - 1))
                    fwds.append(m)
            if fvals:
                w.put_fields(np.asarray(fvals, np.int64), np.asarray(fwds, np.int64))
            return
        if len(seg) >= (1 << _RANK_LEN_BITS):
            raise ValueError("range-coded segment does not fit its length word")
        w.put(1, 1)
        w.put(len(seg), _RANK_LEN_BITS)
        if seg:
            w.put_bits(np.unpackbits(np.frombuffer(seg, dtype=np.uint8)))


def _read_pvq_rank(r, at, depths, width, widths, compact, rank_model):
    """The rank-coded pyramid field: count/gain in the shipped order, indexes in one segment.

    The gains are read exactly as the fixed field reads them - the segment comes after all
    of them, which is the one place the two grammars differ in order - and the segment is
    then handed to the range decoder as a closed byte string. The reader's bit position
    after the segment is the writer's, by the length word, whatever the coder did or did
    not consume of its own flush.
    """
    if widths is None:
        ws = [int(width)] * len(depths)
    else:
        ws = [int(w) for w in np.asarray(widths, np.int64).reshape(-1)]
    ks = []
    qs = []
    specs = []
    ktabs = {}
    derived = bool(r.get(1)) if compact else False
    for j, w, bj in zip(at, ws, depths):
        bj = int(bj)
        if compact:
            if derived:
                if w not in ktabs:
                    ktabs[w] = pvq_k_table(w)
                k = int(ktabs[w][bj if bj <= MAX_BITS else MAX_BITS])
            else:
                k = _read_gamma(r)
            qs.append(r.get(bj - 1) + (1 << (bj - 1)))
        else:
            k = _read_gamma(r)
            qs.append(r.get(bj))
        specs.append((w, k, int(j)))
        ks.append(k)
    if not r.get(1):
        # The segment lost this frame, so the indexes are at their fixed widths. The
        # model still learns from them: unranking the fixed indexes gives the same
        # pulse vectors the writer coded through its walk, so both sides' counts and
        # previous-frame state stay identical whichever form carried the frame.
        idxs = []
        for w, k, _j in specs:
            ncode = pvq_count(w, k)
            nbits = (int(ncode) - 1).bit_length() if ncode > 1 else 0
            idxs.append(r.get(nbits) if nbits else 0)
        if rank_model is not None:
            _rank_learn([(pvq_from_index(idx, w, k), j)
                         for idx, (w, k, j) in zip(idxs, specs)], rank_model)
        return ks, qs, idxs
    seglen = r.get(_RANK_LEN_BITS)
    data = bytes(r.get(8) for _ in range(seglen))
    idxs = _rank_unsegment(specs, data, rank_model)
    return ks, qs, idxs


def read_pvq_field(r, at, b, width, compact=False, W=None, rank=False, rank_model=None):
    """One pyramid field, read in band order: (pulse counts, gains, indices).

    The mirror of `write_pvq_bands`, and the only place that grammar is read: `read_frame` calls
    this, so the whole-frame path and the one-band path cannot grow two answers. `at` is the
    claimed bands, in the order the writer put them.

    With `compact` the field opens with one bit that says every band kept the K its own depth
    names, which is the case the encoder writes almost always and the reader then derives instead
    of decoding - no gamma walk, and one bit less to walk per band. When it says otherwise the
    counts are spelled out again, because a placer that ran out of energy early has a number to
    report and there is no honest way to guess it.

    `W` carries this frame's band widths, derived from the header like everything else in the
    geometry. A band's width decides its K table and the size of the index space, so on a ragged
    grid the reader must ask per band; when the claimed bands are all the same width - which is
    every file this codec shipped before the ERB flag - the widths fold away and the compiled
    single-table walk reads the same bytes it always did.

    `rank` is RANK_FLAG: no compiled walk runs, because the indexes are not in this bitstream
    at their fixed widths - they are in the segment that follows the gains, read by
    `_read_pvq_rank`. `rank_model` is the decoder's half of the adaptive model, carried
    across the channel's frames exactly as the writer carried its own.

    The two loops are written out separately rather than branched inside one, because this is the
    decoder's hottest path: a quarter of a million calls over a long file, and a helper call per
    band is a quarter of a million calls more than the grammar needs.
    """
    at = np.asarray(at, np.int64).reshape(-1)
    if at.size == 0:
        return [], [], []
    ks = []
    qs = []
    idxs = []
    depths = np.asarray(b, np.int64).reshape(-1)[at].tolist()
    if W is None:
        widths = None
    else:
        warr = np.asarray(W, np.int64).reshape(-1)
        if warr.size == 1:
            widths = None
        else:
            widths = warr[at]
    if rank:
        return _read_pvq_rank(r, at, depths, width, widths, compact, rank_model)
    buf = r.bitbuf()
    get = r.get
    seek = r.seek
    tell = r.tell
    # One width seen means one table, which is what the compiled walks index by. A ragged frame
    # is read band by band; it is a 38-band file and the walk is not what ships slowly.
    if widths is not None and len(np.unique(widths)) != 1:
        return _read_pvq_ragged(r, at, widths, depths, compact)
    if widths is not None:
        width = int(widths[0])
    if compact and r.get(1):
        ktab = pvq_k_table(width)
        fixed = _BITS.pvq_band_fixed
        if fixed is not None:
            for bj in depths:
                k = int(ktab[bj if bj <= MAX_BITS else MAX_BITS])
                q, idx, pos = fixed(buf, tell(), bj - 1, k, _PVQ_NBITS, width)
                if pos < 0:
                    # an index wider than a 64-bit integer holds, and the cursor never moved
                    q = get(bj - 1)
                    ncode = pvq_count(width, k)
                    nbits = (int(ncode) - 1).bit_length() if ncode > 1 else 0
                    idx = get(nbits) if nbits else 0
                else:
                    seek(pos)
                ks.append(k)
                qs.append(q + (1 << (bj - 1)))
                idxs.append(idx)
            return ks, qs, idxs
        for bj in depths:
            k = int(ktab[bj if bj <= MAX_BITS else MAX_BITS])
            q = get(bj - 1)
            ncode = pvq_count(width, k)
            nbits = (int(ncode) - 1).bit_length() if ncode > 1 else 0
            ks.append(k)
            qs.append(q + (1 << (bj - 1)))
            idxs.append(get(nbits) if nbits else 0)
        return ks, qs, idxs
    # The count is in the field: either this file has no compact flag at all, or this frame said
    # its placer stopped short of the K its depths name.
    walk = _BITS.pvq_band
    for bj in depths:
        gw = (bj - 1) if compact else bj
        q = 0
        idx = 0
        pos = -1
        if walk is not None:
            k, q, idx, pos = walk(buf, tell(), gw, _PVQ_NBITS, width, PVQ_K_TABLE)
        if pos < 0:
            # The band is outside what the compiled form reads: no compiler, a pulse count the
            # table does not hold, or an index wider than 64 bits. All rare, and the cursor never
            # moved, so this is the grammar read the way it always was.
            k = _read_gamma(r)
            q = get(gw)
            ncode = pvq_count(width, k)
            nbits = (int(ncode) - 1).bit_length() if ncode > 1 else 0
            idx = get(nbits) if nbits else 0
        else:
            seek(pos)
        ks.append(k)
        qs.append(q + (1 << (bj - 1)) if compact else q)
        idxs.append(idx)
    return ks, qs, idxs


def _read_pvq_ragged(r, at, widths, depths, compact):
    """The same grammar, read one band at a time, each band in its own width.

    This is what the compiled single-table walk above is for the flat grid. It is not faster and
    it is not trying to be: a ragged frame is at most a few dozen bands, and the alternative -
    indexing a shared table with the wrong bin count - is a desync that reads the next band's
    index as the tail of this one.
    """
    ks = []
    qs = []
    idxs = []
    ktabs = {}
    if compact:
        derived = r.get(1)
        for j, (w, bj) in enumerate(zip(widths, depths)):
            w = int(w)
            if derived:
                if w not in ktabs:
                    ktabs[w] = pvq_k_table(w)
                k = int(ktabs[w][bj if bj <= MAX_BITS else MAX_BITS])
            else:
                k = _read_gamma(r)
            q = r.get(bj - 1)
            ncode = pvq_count(w, k)
            nbits = (int(ncode) - 1).bit_length() if ncode > 1 else 0
            ks.append(k)
            qs.append(q + (1 << (bj - 1)))
            idxs.append(r.get(nbits) if nbits else 0)
        return ks, qs, idxs
    for w, bj in zip(widths, depths):
        w = int(w)
        k = _read_gamma(r)
        q = r.get(bj)
        ncode = pvq_count(w, k)
        nbits = (int(ncode) - 1).bit_length() if ncode > 1 else 0
        ks.append(k)
        qs.append(q)
        idxs.append(r.get(nbits) if nbits else 0)
    return ks, qs, idxs


def read_pvq_band(r, width, E, b, compact=False, rank=False, rank_model=None):
    """One pyramid band, read and synthesised.

    read_frame reads a whole frame's live bands in one go through `read_pvq_field`, so this is
    what is left for callers that want a single band - and it goes through the same reader, which
    is the only way this file can claim there is one pyramid grammar.
    """
    ks, qs, idxs = read_pvq_field(r, [0], [b], width, compact, rank=rank,
                                  rank_model=rank_model)
    return pvq_synth_band(pvq_from_index(idxs[0], width, ks[0]), qs[0], E, b)


def fill_codes_all(A3all, ball, mode="safe"):
    """
    Per-frame transport words for a whole file, derived only from the analysis and the allocation
    - so the estimator that picks a bitrate charges exactly what the writer will write, without
    being told anything extra. One iteration of the zip is one frame.
    """
    return [run_fill_words(band_fill_level(A3), b, mode)
            for A3, b in zip(A3all, ball)]


def write_frame(w, E_band, b_band, mant, prev_E, prev_bits, width, fill=None, shape=None,
                pvq=None, pvq_compact=False, W=None, rank=False, rank_model=None):
    """
    Append one frame's bands to `w`. The writer is told E, b and the mantissas and invents
    nothing: the encoder derives them with quantise_bands, and what the writer serialises is
    exactly what the encoder reconstructed.

    fill is this frame's dead-run level codes, or None for no fill field. When present it goes
    last, after the mantissas, because the run structure is derived from b and the decoder can
    only read it once it has those counts.

    pvq_compact is PVQ_COMPACT_FLAG: the pyramid field derives each band's pulse count from that
    band's own depth and sends the gain without the top bit that is always 1. It changes what is
    written, not what is decided, so the samples are the other flag's business, not this one's.

    rank is RANK_FLAG, and rank_model is the channel's adaptive model for it, carried
    across frames by the caller the same way prev_E and prev_b are.

    Returns (E, field_bits), counting this frame's cost in each of the four fields, read off
    the writer itself. The size report is then the truth about the file rather than a model of
    it, and it cannot drift when the grammar changes.
    """
    E = np.asarray(E_band, np.int64)
    b = np.asarray(b_band, np.int64)
    mant = np.asarray(mant, np.int64)
    live = b > 0
    # The widths this frame is written with. Left as None the flat grid answers for every band,
    # which is what a file without ERB_FLAG wants; with them, `gb` and `cb` become per band and
    # every field below is priced and packed off the same array the reader will use.
    W = band_width_field(W, len(b))
    if W is None:
        W = np.full(len(b), int(width), np.int64)
    width = int(W.max())
    gb, cb = gap_bits_w(W), count_bits_w(W)
    t0 = w.bits()

    # The bit counts come first, even though the exponents are what the quantiser was built
    # from: the decoder cannot read scalefactors until it knows which bands exist.
    #
    # This field then says how it is shaped. Below roughly a hundred bits per frame, almost
    # nothing changes allocation between frames, and the dense field still pays a Rice
    # terminator per band: 128 bits of "no" for a frame whose actual audio is 22 bits. Naming
    # only the bands that moved beats that by about 120 b/f, which is most of the remaining
    # floor. Above that the 7-bit gap fields make sparse the more expensive answer, so the
    # encoder measures both shapes and writes the cheaper one - it is not a preference.
    #
    # The shape is told with a prefix-free code, because "sparse, nothing moved" has to be
    # distinguishable from "sparse, here is the list" without reading a field the frame has
    # not got: 0 = dense, 10 = sparse and static, 11 = sparse with changes.
    prev_b = np.asarray(prev_bits, np.int64)
    nbands = len(b)
    gb_n, cb_n = gap_bits(nbands), count_bits(nbands)
    z_all = zz_vec(b - prev_b)
    k_all = pick_k(z_all)
    _, wd_all = rice_fields(z_all, k_all)
    dense_cost = 1 + 5 + int(wd_all.sum())
    ch = np.nonzero(b != prev_b)[0]
    if len(ch):
        z_s = zz_vec(b[ch] - prev_b[ch])
        k_s = pick_k(z_s)
        _, wd_s = rice_fields(z_s, k_s)
        sparse_cost = 2 + 5 + cb_n + int(len(ch)) * gb_n + int(wd_s.sum())
    else:
        z_s, k_s = None, 0
        sparse_cost = 2
    if sparse_cost <= dense_cost:
        if len(ch):
            w.put(0b11, 2)
            gaps = np.empty(len(ch), np.int64)
            gaps[0] = ch[0]
            if len(ch) > 1:
                gaps[1:] = ch[1:] - ch[:-1] - 1
            w.put(k_s, 5)
            w.put(int(len(ch)), cb_n)
            w.put_fields(gaps, np.full(len(ch), gb_n, np.int64))
            write_rice(w, z_s, k_s)
        else:
            w.put(0b10, 2)
    else:
        w.put(0, 1)
        w.put(k_all, 5)
        write_rice(w, z_all, k_all)
    t1 = w.bits()

    # Scalefactors only for live bands. A band with b = 0 decodes to silence - band_steps
    # forces its step to 1 and quantise_bands zeroes its mantissas - so its exponent is
    # information the decoder can never use, and it was costing ~2 bits x every band.
    # The exponent of a dead band stays parked at whatever it was, on both sides, so a band
    # that goes quiet and comes back is still delta-coded against its own history.
    if live.any():
        zE = zz_vec(E[live] - np.asarray(prev_E, np.int64)[live])
        k = pick_k(zE)
        w.put(k, 5)
        write_rice(w, zE, k)
    t2 = w.bits()
    E_next = np.where(live, E, np.asarray(prev_E, np.int64))

    # The mantissa field, and the only place a band gets to choose its own shape.
    #
    # A live band is written one of two ways, and the 1-bit flag that says which is the whole
    # cost of the choice:
    #
    #   gap    count, then (gap, sign, magnitude) per nonzero.  Cheapest when a band is sparse.
    #   flat   (sign, magnitude) for all W bins, no count, no positions.  Cheapest when dense.
    #
    # The gap shape is what this format used everywhere, and it is not free at low rate: the
    # encoder pays gb + 1 bits to point at a coefficient and then b bits to say what it is, so
    # once a band is mostly full it is spending more to describe *where* than *what*. Measured,
    # flat wins at 10 kbit/s on both reference files and everywhere above budget 64, and it
    # decodes faster as well, because there is no count to read and no running position to
    # maintain. Same grid, same step, same clamp, so no decoded value can move.
    nz = mant != 0
    if np.any(nz[~live]):
        raise ValueError("a dead band carries mantissas: the allocation and the quantiser "
                         "disagree, and no rate number from this frame would be meaningful")
    n_cnt = nz.sum(axis=1).astype(np.int64)
    b1 = np.maximum(b, 1)
    cost_gap = cb + n_cnt * (gb + 1 + b1)
    cost_flat = W * (1 + b1)
    # Pyramid bands are not in this field. With the flag clear, pack is every live band and
    # the bits are the ones this function has always written.
    pack = live
    if pvq is not None:
        claimed = np.array([rec is not None for rec in pvq], dtype=bool)
        pack = live & ~claimed
    flat = pack & (cost_flat < cost_gap)
    sizes = np.where(pack, 1 + np.where(flat, cost_flat, cost_gap), 0)
    start = np.zeros_like(sizes)
    start[1:] = np.cumsum(sizes)[:-1]
    total = int(sizes.sum())
    if total:
        out = np.zeros(total, np.uint8)
        scatter(out, flat[pack].astype(np.int64), np.ones(int(pack.sum()), np.int64), start[pack])
        jg = np.flatnonzero(pack & ~flat)
        jf = np.flatnonzero(flat)
        if jg.size:
            # The count field is per band, so its width is the band's own. A narrow band does not
            # get to spend the widest band's bit on a count it cannot reach.
            scatter(out, n_cnt[jg], cb[jg], start[jg] + 1)
            sel = nz[jg]
            hit = np.flatnonzero(sel)              # band-major, then coefficient order
            bj = hit // width
            pos_e = hit % width
            first = np.zeros(jg.size, np.int64)
            first[1:] = np.cumsum(n_cnt[jg])[:-1]
            rank = np.arange(hit.size) - first[bj]
            prev = np.where(rank > 0, np.concatenate(([-1], pos_e[:-1])), -1)
            v_e = mant[jg][sel]
            b_e = b1[jg][bj]
            gaps = pos_e - prev - 1
            vals = (gaps << (1 + b_e)) | ((v_e < 0).astype(np.int64) << b_e) | np.abs(v_e)
            wd = gb[jg][bj] + 1 + b_e
            scatter(out, vals, wd, start[jg][bj] + 1 + cb[jg][bj] + rank * wd)
        if jf.size:
            m = mant[jf]
            wv = (1 + b1[jf])[:, None]
            c2 = np.arange(width, dtype=np.int64)
            vals = ((m < 0).astype(np.int64) << b1[jf][:, None]) | np.abs(m)
            # Only the bins that belong to the band. The stack is padded to the widest band, and
            # a padded column is zero by construction, but writing it would be the reader reading
            # bits that were never written, which is the definition of a desync.
            keep = (c2[None, :] < W[jf][:, None]).reshape(-1)
            at = (start[jf][:, None] + 1 + c2[None, :] * wv)
            scatter(out, vals.reshape(-1)[keep], np.repeat(wv, width, axis=1).reshape(-1)[keep],
                    at.reshape(-1)[keep])
        w.put_bits(out)
    # Live bands, in band order, where the scalar mantissas would have been.
    npvq = 0
    if pvq is not None:
        t_pvq = w.bits()
        write_pvq_bands(w, pvq, b, compact=pvq_compact, rank=rank, rank_model=rank_model)
        npvq = w.bits() - t_pvq
    # The fill field, last, because its run structure is derived from b and the decoder only
    # knows b after reading the counts. Nothing new is invented here: these are the very codes
    # the encoder synthesised with, so the bits and the sound cannot disagree.
    t3 = w.bits()
    nfill = 0
    if fill is not None:
        write_fill(w, b, fill)
        nfill = w.bits() - t3
    # The shape field, last of all: like the fill, its run structure is derived from b, so it
    # can only be read once the counts are known. Nothing here re-decides the levels - the same
    # per-run streams were synthesised with on both sides of reconstruct_bands.
    nshape = 0
    if shape is not None:
        t4 = w.bits()
        write_shape(w, shape)
        nshape = w.bits() - t4
    # E is returned as the decoder's own state: live bands updated, dead ones parked. Handing
    # this back is what makes the retention rule the same in both directions.
    return E_next, (t2 - t1, t1 - t0, w.bits() - t2 - nfill - nshape - npvq,
                    nfill, nshape, npvq)


def frame_costs(Eall, ball, mant, width, fill_levels=None, shape_fields=None,
                pvq_frames=None, pvq_costs=None, pvq_compact=False, W=None, rank=False):
    """
    What one frame's fields cost, in bits, computed without writing a single bit.

    This exists because a rate search has no business encoding the file 15 times to answer a
    question that is arithmetic: the mantissa field is a count plus (gap, sign, magnitude) per
    nonzero, and the two delta fields are Rice codewords whose lengths are known the moment k
    is chosen. Returns (scale, bits, mantissa, fill, shape, pvq) totals over the given frames.

    The numbers have to match write_frame's byte measurement. That is checked against a packed
    payload in the round trip, not assumed, because an estimator that quietly drifts would
    make every bitrate claim wrong in the same direction forever.
    """
    W = band_width_field(W)
    ball = np.asarray(ball, np.int64)
    Eall = np.asarray(Eall, np.int64)
    mant = np.asarray(mant, np.int64)
    if W is None:
        W = np.full(ball.shape[1], int(width), np.int64)
    width = int(W.max())
    gb, cb = gap_bits_w(W), count_bits_w(W)
    nfr, nb = ball.shape
    gb_n, cb_n = gap_bits(nb), count_bits(nb)
    tot = np.zeros(6, np.int64)
    # The two delta fields and the mantissa field are all reductions over a frame stack, and
    # each is one arithmetic question: given the codeword widths, what does the frame cost.
    # Asked frame by frame that is a few hundred small numpy calls per budget the search tries,
    # so the rows go through together and the loop is left to the fields that are ragged.
    prev_b = np.zeros_like(ball)
    if nfr > 1:
        prev_b[1:] = ball[:-1]
    Z = zz_vec(ball - prev_b)
    changed = ball != prev_b
    nch = changed.sum(axis=1)
    _, dense = _rice_rows(Z)
    _, sparse_w = _rice_rows(np.where(changed, Z, 0), counts=nch)
    sparse = np.where(nch > 0, 7 + cb_n + nch * gb_n + sparse_w, 2)
    tot[1] = int(np.minimum(dense + 6, sparse).sum())
    # The scalefield is delta-coded against the last frame that had this band live, which is
    # the same retention rule the writer runs, and a dead band's exponent parks rather than
    # moving. Forward-filled here, priced with the live bins only.
    Pe = np.empty_like(ball)
    prev_E = np.zeros(nb, np.int64)
    for f in range(nfr):
        Pe[f] = prev_E
        prev_E = np.where(ball[f] > 0, Eall[f], prev_E)
    live = ball > 0
    nlive = live.sum(axis=1)
    _, elen = _rice_rows(np.where(live, zz_vec(Eall - Pe), 0), counts=nlive)
    tot[0] = int(np.where(nlive > 0, 5 + elen, 0).sum())
    scalar = live
    if pvq_costs is not None:
        # A pyramid band writes no mantissas: its bits are the sixth field, priced from the
        # depth, and every live band is a pyramid, so this is the whole of the frame's cost
        # beyond the two delta fields. The compact field opens with one bit for the frame.
        tot[5] = int(np.sum(pvq_costs))
        if pvq_compact:
            tot[5] += int(live.any(axis=1).sum())
        scalar = None
    if scalar is not None:
        n = (mant != 0).sum(axis=2)
        b1 = np.maximum(ball, 1)
        per = 1 + np.minimum(cb + n * (gb + 1 + b1), W * (1 + b1))
        tot[2] = int(np.where(scalar, per, 0).sum())
    if pvq_frames is not None:
        # The mask comes from the records the writer was handed, so which bands the scalar
        # field skipped is a per-frame list. This is the path that measures a real payload.
        # The rank model is carried across the loop for the same reason the writer carries
        # it across frames: its state after frame f is part of what frame f+1 costs.
        rank_model = _RankModel() if rank else None
        for f in range(nfr):
            claimed = np.array([rec is not None for rec in pvq_frames[f]], dtype=bool)
            tot[2] += int(np.where(live[f] & ~claimed,
                                   1 + np.minimum(cb + (mant[f] != 0).sum(axis=1) *
                                                  (gb + 1 + np.maximum(ball[f], 1)),
                                                  W * (1 + np.maximum(ball[f], 1))),
                                   0).sum())
            tot[5] += pvq_bands_cost(pvq_frames[f], ball[f], pvq_compact,
                                     rank=rank, rank_model=rank_model)
    if fill_levels is not None:
        for f in range(nfr):
            tot[3] += fill_cost(ball[f], fill_levels[f])
    if shape_fields is not None:
        for f in range(nfr):
            tot[4] += shape_cost(shape_fields[f])
    return tot
def read_frame(r, prev_E, prev_bits, width, fill=False, shape=False, reg=None,
               pvq=False, sr=0, n2=0, sblock=SHAPE_BLOCK, pvq_compact=False, W=None,
               rank=False, rank_model=None):
    """
    The mirror of write_frame, and the only path a decoder takes. It returns E, b and the
    mantissas; the caller reconstructs with reconstruct_bands, which is the same function the
    encoder used, so the decoded sound is the encoded sound by construction rather than by
    two tools agreeing twice.

    fill=True says the frame carries the fourth field, and then it also returns that frame's
    level codes, which is what reconstruct_bands needs. Passing it from the header flag rather
    than deriving it is deliberate: the decoder is told whether to expect bits, it does not
    infer that a stream was made with a fill on.

    shape=True is the fifth field, read after the fill and derived from the same b. The region
    comes from reg = shape_reg(...), which is computed, not sent. How wide each of its words is
    comes from sblock, which is the header's business too - see shape_block.

    pvq=True means every live band is a pyramid vector, read in place of its scalar
    mantissas. sr and n2 are the header's. Dead-band noise after that is unchanged.

    pvq_compact is the header's PVQ_COMPACT_FLAG: the counts are derived from each band's depth
    and the gains arrive without their fixed top bit. It is taken from the header rather than
    guessed for the same reason the fill flag is - a decoder that inferred which field a file has
    is a decoder that decodes some files wrong.

    rank is the header's RANK_FLAG, and rank_model is this channel's half of the adaptive
    model, carried across frames exactly as the writer carried its own.
    """
    # The counts field, both shapes, mirrored from write_frame. A prefix-free code decides the
    # rest of the frame, so a decoder never has to guess whether a list follows.
    prev_b = np.asarray(prev_bits, np.int64)
    nbands = len(prev_b)
    gb_n, cb_n = gap_bits(nbands), count_bits(nbands)
    if r.get(1) == 0:
        k_all = r.get(5)
        b = np.clip(prev_b + np.array([unz(v) for v in read_rice(r, nbands, k_all)], np.int64),
                    0, MAX_BITS).astype(np.int64)
    elif r.get(1) == 0:
        b = prev_b.copy()
    else:
        k_s = r.get(5)
        n_c = r.get(cb_n)
        b = prev_b.copy()
        idx = np.empty(n_c, np.int64)
        for i in range(n_c):
            g = r.get(gb_n)
            idx[i] = g if i == 0 else idx[i - 1] + g + 1
        # the writer emits every gap first and then every codeword, so the gaps are not
        # interleaved with the values here even though that would read more naturally
        if n_c:
            b[idx] = np.clip(b[idx] + np.array([unz(v) for v in read_rice(r, n_c, k_s)],
                                               np.int64), 0, MAX_BITS).astype(np.int64)
    live = b > 0
    E = np.asarray(prev_E, np.int64).copy()
    if live.any():
        k = r.get(5)
        dE = np.array([unz(v) for v in read_rice(r, int(live.sum()), k)], np.int64)
        E[live] = np.asarray(prev_E, np.int64)[live] + dE

    # Mantissas: one flag per live band, then that band in the shape it chose. The flat shape
    # is just the same (sign, magnitude) tuple for every bin, so the two branches share their
    # inner read and the only difference is whether positions are spelled out.
    #
    # `W` is this frame's band widths, derived from the same function the writer used. The rows are
    # padded to the widest band, so `mant[j]` has room for bins a narrow band does not have, and
    # those columns stay zero - which is what makes `reconstruct_bands` the same call for both
    # grids. Per-band widths arrive as numbers, never as a field: `gap_bits` and `count_bits` are
    # asked per band, and a band that is 6 bins wide does not get to spend 6 bits on a count.
    W = band_width_field(W, len(b))
    if W is None:
        W = np.full(len(b), int(width), np.int64)
    width = int(W.max())
    mant = np.zeros((len(b), width), np.int64)
    gb_a, cb_a = gap_bits_w(W), count_bits_w(W)
    claims = pvq_claims(b) if pvq else None
    for j in range(len(b)):
        if b[j] <= 0:
            continue
        if claims is not None and claims[j]:
            continue
        gb, cb = int(gb_a[j]), int(cb_a[j])
        nw = int(W[j])
        bw = max(int(b[j]), 1)
        lim = (1 << bw) - 1
        step = 1 + bw
        mask = (1 << step) - 1
        if r.get(1):
            # Flat: every bin is the same width, so the band is one integer and the split
            # stays in this loop. Sixteen get() calls were most of read_frame at a full band.
            blob = r.take(nw * step)
            shift = nw * step
            row = mant[j]
            for i in range(nw):
                shift -= step
                v = (blob >> shift) & mask
                row[i] = -(v & lim) if (v >> bw) else (v & lim)
            continue
        n = r.get(cb)
        if _BITS.gap_decode is not None and n >= 4:
            vals, at, pos = _BITS.gap_decode(r.bitbuf(), r.tell(), n, gb, step, bw)
            r.seek(pos)
            mant[j, at] = vals
            continue
        base = -1
        for _ in range(n):
            i = base + 1 + r.get(gb)
            v = r.get(step)
            mant[j, i] = -(v & lim) if (v >> bw) else (v & lim)
            base = i
    pulses = None
    if pvq:
        # The pyramid bands in the order the writer put them, and their synthesis in one batch
        # when every band shares a width. A shape is small integers, so its energy is exact and
        # the square root is the same scalar either way. On the ragged grid each band is read in
        # its own bin count and its shape lands in the row padded to the widest, where those
        # columns stay exactly as silent as the padded mantissa columns do.
        at = np.flatnonzero(claims)
        ks, qs, idxs = read_pvq_field(r, at, b, width, compact=pvq_compact, W=W,
                                      rank=rank, rank_model=rank_model)
        ws = np.asarray(W, np.int64).reshape(-1)[at]
        rows = [_pvq_shape_fast(int(idx), int(w), int(k))[::-1]
                for idx, w, k in zip(idxs, ws, ks)]
        es = np.asarray([int(E[j]) for j in at], np.float64)
        bs = np.asarray([int(b[j]) for j in at], np.int64)
        pulses = np.zeros((len(b), width), np.float64)
        if rows:
            if int(ws.size) and int(ws.min()) == int(ws.max()):
                w0 = int(ws[0])
                pulses[at, :w0] = _synth_bands(np.asarray(rows, np.float64),
                                               np.asarray(qs, np.float64), es, bs)
            else:
                # Ragged: the gain law is per band and its shape is the length of that band, so
                # this is one call per band. A few dozen bands, and the walk is not what ships
                # slowly; correctness of the shape is what ships.
                for i, (rw, wj) in enumerate(zip(rows, ws)):
                    pulses[at[i], :int(wj)] = _synth_bands(
                        np.asarray(rw, np.float64).reshape(1, -1),
                        np.asarray([qs[i]], np.float64), es[i:i + 1], bs[i:i + 1])[0]
    if fill or shape or pvq:
        codes = read_fill(r, b) if fill else None
        words = read_shape(r, b, reg, sblock) if shape else None
        if pvq:
            return E, b, mant, codes, words, pulses
        if shape:
            return E, b, mant, codes, words
        return E, b, mant, codes
    return E, b, mant


# --------------------------------------------------------------- container
# The header is what the two tools must agree on without talking, so it lives here and no
# CLI packs it by hand. Little-endian, no padding, fixed size, then one length per payload.

# Little-endian, so `<` means no alignment padding and mixed field widths are safe; the size
# is just the sum of the fields. Fixed size, fixed order, then one length per payload. The
# flags word is what makes a fill stream self-describing: a decoder that ignores it can still
# read the frame, and one that heeds it can hear the difference, which is the whole reason
# "it is only 6 bits a frame" is not an excuse for an undeclared bit map.
HEADER_FMT = "<4sBIBHHIIII"
HEADER_SIZE = struct.calcsize(HEADER_FMT)


def playback_gain(peak, ceiling=1.0):
    """The linear gain that puts `peak` on `ceiling`, or 1 when it is already under.

    Stored as the float32 the header will write. That rounding can land a hair over the
    ceiling, so the value is stepped down until peak times gain fits. A non-positive
    ceiling means the caller is leaving the level alone.
    """
    if ceiling <= 0 or not np.isfinite(peak) or peak <= ceiling:
        return 1.0
    g = np.float32(ceiling / peak)
    while peak * float(g) > ceiling and g > np.float32(0):
        g = np.nextafter(g, np.float32(0.0))
    return float(g)


def pack_header(sr, nch, n2, width, n_samples, budget, payload_lens, flags=0, gain=1.0):
    gain = float(gain)
    if gain < 1.0:
        flags |= GAIN_FLAG
    h = struct.pack(HEADER_FMT, MAGIC, VERSION, int(sr), int(nch), int(n2), int(width),
                    int(n_samples), int(budget), len(payload_lens), int(flags))
    h += b"".join(struct.pack("<I", int(L)) for L in payload_lens)
    if flags & GAIN_FLAG:
        h += struct.pack("<f", np.float32(gain))
    return h


def unpack_header(h):
    magic, ver, sr, nch, n2, width, n_samp, budget, n_pl, flags = struct.unpack(
        HEADER_FMT, h[:HEADER_SIZE])
    if magic != MAGIC:
        raise ValueError(f"not an RSC3 file: {magic!r}")
    if ver != VERSION:
        raise ValueError(f"unsupported RSC3 version {ver}")
    off = HEADER_SIZE
    lens = [struct.unpack("<I", h[off + 4 * i:off + 4 * (i + 1)])[0] for i in range(n_pl)]
    off += 4 * n_pl
    gain = 1.0
    if flags & GAIN_FLAG:
        gain = float(struct.unpack("<f", h[off:off + 4])[0])
        off += 4
    return dict(sr=sr, nch=nch, n2=n2, width=width, n_samples=int(n_samp),
                budget=int(budget), lens=lens, flags=int(flags), gain=gain,
                body_off=off)


def _ms_fold(row):
    """One decision per `MS_GROUP` bands. Each group in `row` has to agree.

    The last group may be shorter when the band count is not a multiple of MS_GROUP: the ERB grid
    has 38 bands, so the tenth group carries two. The partial group is still one decision, and the
    reader derives the group count from nbands with ceil rather than requiring divisibility.
    """
    row = np.asarray(row, np.uint8).reshape(-1) & np.uint8(1)
    g = MS_GROUP
    n = int(row.size)
    if g <= 1:
        return row
    full = n // g
    tail = n - full * g
    groups = np.empty(full + (1 if tail else 0), np.uint8)
    if full:
        blocks = row[:full * g].reshape(full, g)
        if np.any(blocks != blocks[:, :1]):
            raise ValueError("mid/side mask changes inside a group of bands")
        groups[:full] = blocks[:, 0]
    if tail:
        last = row[full * g:]
        if np.any(last != last[0]):
            raise ValueError("mid/side mask changes inside the last group of bands")
        groups[full] = last[0]
    return groups


def _ms_choice(row):
    """How `write_ms` stores one frame of decisions.

    0 is left/right and 2 is mid/side, each two bits. A mixed frame is whichever
    of the two lists is shorter: a bit per group (mode 1), or the smaller set of
    group numbers (mode 3). A tie in that set lists the mid/side groups.
    `row` is already one entry per group.
    """
    row = np.asarray(row, np.uint8).reshape(-1) & np.uint8(1)
    n = int(row.size)
    if n == 0 or not np.any(row):
        return 0, True, np.zeros(0, np.int64)
    if np.all(row):
        return 2, True, np.zeros(0, np.int64)
    ms_at = np.flatnonzero(row)
    k_ms = int(ms_at.size)
    if k_ms <= n - k_ms:
        listed = ms_at.astype(np.int64)
        list_is_ms = True
        k = k_ms
    else:
        listed = np.flatnonzero(row == 0).astype(np.int64)
        list_is_ms = False
        k = n - k_ms
    sparse = 2 + 1 + count_bits(n) + k * gap_bits(n)
    if sparse < 2 + n:
        return 3, list_is_ms, listed
    return 1, True, np.zeros(0, np.int64)


def _ms_row_bits(row):
    """Bits for one frame of decisions. `row` is already one entry per group."""
    row = np.asarray(row).reshape(-1)
    mode, _, listed = _ms_choice(row)
    if mode in (0, 2):
        return 2
    if mode == 1:
        return 2 + int(row.size)
    return 2 + 1 + count_bits(row.size) + int(listed.size) * gap_bits(row.size)


def ms_bits(row):
    """Bits `write_ms` spends on one frame's mask."""
    return _ms_row_bits(_ms_fold(row))


def write_ms(w, row):
    """The mask for one frame, one decision per `MS_GROUP` bands.

    See `_ms_choice` for which shape gets written. The row is the per-band
    mask, and every band in a group carries the same decision.
    """
    row = _ms_fold(row)
    mode, list_is_ms, listed = _ms_choice(row)
    w.put(mode, 2)
    if mode == 1:
        w.put_bits(row & np.uint8(1))
    elif mode == 3:
        n = int(row.size)
        w.put(0 if list_is_ms else 1, 1)
        w.put(int(listed.size), count_bits(n))
        if listed.size:
            gaps = np.empty(listed.size, np.int64)
            gaps[0] = listed[0]
            if listed.size > 1:
                gaps[1:] = listed[1:] - listed[:-1] - 1
            w.put_fields(gaps, np.full(listed.size, gap_bits(n), np.int64))
    return _ms_row_bits(row)


def read_ms(r, nbands):
    """The mask `write_ms` stored. 1 where that band was coded mid/side.

    The file has one decision per `MS_GROUP` bands. This repeats it so the
    caller still has one entry per band.
    """
    g = MS_GROUP
    n_full = int(nbands)
    n = (n_full + g - 1) // g if g > 1 else n_full
    mode = r.get(2)
    if mode == 0:
        out = np.zeros(n, np.uint8)
    elif mode == 2:
        out = np.ones(n, np.uint8)
    elif mode == 1:
        out = np.empty(n, np.uint8)
        i = 0
        while i < n:
            take = 16 if n - i > 16 else n - i
            v = r.get(take)
            for k in range(take):
                out[i + k] = (v >> (take - 1 - k)) & 1
            i += take
    elif mode == 3:
        list_is_ms = r.get(1) == 0
        k = r.get(count_bits(n))
        out = np.zeros(n, np.uint8) if list_is_ms else np.ones(n, np.uint8)
        gb = gap_bits(n)
        pos = -1
        for _ in range(k):
            pos += 1 + r.get(gb)
            if pos < 0 or pos >= n:
                raise ValueError(f"mid/side group {pos} outside 0..{n - 1}")
            out[pos] = 1 if list_is_ms else 0
    else:
        raise ValueError(f"mid/side mode {mode}")
    if g > 1:
        return np.repeat(out, g)[:n_full]
    return out


def _ms_band_use(use, nfr, nc, width, edges, widths):
    """Broadcast a per-band mask to coefficients on the flat or the ragged grid.

    The flat path keeps the old reshape-and-broadcast so its arithmetic is unchanged bit for bit.
    On a ragged grid there is no reshape: each coefficient is assigned its band's decision, which
    is the same mask a reshape would build on a uniform grid.
    """
    U = np.asarray(use, bool)
    if U.ndim == 1:
        U = U[None, :]
    if edges is None and widths is None:
        width = int(width)
        return U[:, :, None]
    if widths is None:
        w = np.diff(np.asarray(edges, np.int64))
    else:
        w = np.asarray(widths, np.int64).reshape(-1)
    if int(w.sum()) != int(nc):
        raise ValueError(f"band widths sum to {int(w.sum())}, expected {int(nc)} coefficients")
    band_of_bin = np.repeat(np.arange(w.size, dtype=np.int64), w)
    return U[:, band_of_bin]


def ms_rotate(L, R, use, width=16, edges=None, widths=None):
    """Mid and side on the bands `use` marks. Mid is (L+R)/sqrt(2).

    The scale keeps the band's total energy, so the waterfill sees the same
    loudness it would have split across left and right. A band left unmarked
    is copied through unchanged. `edges`/`widths` carry the ragged ERB geometry; without them
    the fixed-width reshape is the same operation the first stereo files used.
    """
    L = np.asarray(L, np.float64)
    R = np.asarray(R, np.float64)
    if edges is None and widths is None:
        width = int(width)
        Ls = L.reshape(L.shape[0], -1, width)
        Rs = R.reshape(R.shape[0], -1, width)
        u = np.asarray(use, bool)[..., None]
        mid = (Ls + Rs) * _MS_SCALE
        side = (Ls - Rs) * _MS_SCALE
        return (np.where(u, mid, Ls).reshape(L.shape),
                np.where(u, side, Rs).reshape(R.shape))
    u = _ms_band_use(use, L.shape[0], L.shape[1], width, edges, widths)
    mid = (L + R) * _MS_SCALE
    side = (L - R) * _MS_SCALE
    return np.where(u, mid, L), np.where(u, side, R)


def ms_unrotate(M, S, use, width=16, edges=None, widths=None):
    """Inverse of `ms_rotate`. Same scale, so an unquantized pair comes back exactly."""
    M = np.asarray(M, np.float64)
    S = np.asarray(S, np.float64)
    if edges is None and widths is None:
        width = int(width)
        Ms = M.reshape(M.shape[0], -1, width)
        Ss = S.reshape(S.shape[0], -1, width)
        u = np.asarray(use, bool)[..., None]
        left = (Ms + Ss) * _MS_SCALE
        right = (Ms - Ss) * _MS_SCALE
        return (np.where(u, left, Ms).reshape(M.shape),
                np.where(u, right, Ss).reshape(S.shape))
    u = _ms_band_use(use, M.shape[0], M.shape[1], width, edges, widths)
    left = (M + S) * _MS_SCALE
    right = (M - S) * _MS_SCALE
    return np.where(u, left, M), np.where(u, right, S)


def frame_count(n_samples, n2):
    """must match analyse(), which zero-pads rather than dropping the tail"""
    return int(np.ceil(n_samples / (n2 // 2))) + 1


# ------------------------------------------------- temporal noise shaping (TNS)
# A short prediction filter along the frequency axis of one block, run by the encoder before
# quantisation and inverted by the decoder after it. What it is for is worth saying precisely,
# because the name invites a claim the arithmetic does not make on its own.
#
# The filter is A(z) = 1 + sum_i a_i z^-i, the monic error filter of a linear prediction of the
# coefficient sequence along frequency. The encoder writes Y = A X and quantises Y, and the
# decoder recovers X = (1/A)(Y + e) = X + (1/A)e. The signal itself is reconstructed exactly;
# the error is the residual error, filtered. In coefficient space the operator is a lower
# triangular Toeplitz matrix, so one bin's error becomes a weighted sum of its neighbours'
# residual errors with a correlation length set by the fitted envelope. That is the mechanism, it
# is a measurable claim rather than a metaphor, and `_probe_tns.py` is what tests it: it scores
# the decoded error against each bin's own level and says whether the error moved under the
# peaks or just got redistributed.
#
# Three rules keep it a stream and not an experiment.
#
#   * What is transmitted is the reflection coefficients, not the taps. A linear prediction of a
#     spectrum is routinely ill-conditioned, and quantising the taps can put the inverse filter's
#     pole outside the unit circle, which is a decoder that runs away. The step-up recursion is
#     stable exactly while |k_i| < 1, and the field's grid is built so it can never name +-1, so a
#     quantised filter cannot be unstable.
#   * The encoder's filter is the one the code carries. Both sides expand k with the same
#     recursion and the encoder predicts, prices and reconstructs with that expansion, so a
#     coefficient the grid could not hold is absent or coarse rather than different.
#   * Nothing about it is guessed. `tns_order` comes from n2, the coefficient widths are grammar,
#     and the count field says how many taps exist, so a decoder has no decision to make and a
#     rate search has nothing it can charge for twice.
#
# It is header-flagged (TNS_FLAG, header bit 11) because it changes samples: the same counts and
# the same mantissas decode to different numbers with the bit set, and a file that says nothing
# keeps the samples it was written for.
#
# What it is not is a replacement for the dead-band floor. The fill and the fold are drawn after
# the inverse filter, on the reconstructed frame, so a level word keeps meaning "this band's own
# energy" instead of describing a whitened spectrum nobody can hear.

TNS_FLAG = 2048
# Header bit 11: the frame's coefficients passed through a prediction filter before the mantissas
# were taken, and the decoder inverts it. The filter's coefficients are this frame's side info,
# read ahead of the frame the way the mid/side mask is read ahead of channel 0's.
#
# Taps along frequency that a block of this length carries. It is a function of n2 and nothing
# else, so both sides derive it; the cap is not physics, it is the point past which an order-8
# prediction of a 2048-bin envelope buys a response the frame cannot use and pays bits for.
TNS_ORDER_MAX = 8
# Grid per coefficient, front to back: a signed field of that many bits reading
# k = q / 2**(B-1), clipped on both sides to +-(1 - 2**(1-B)) so no code names +-1. Steep at the
# front and coarse at the back for the reason any LPC field has the same shape: the first taps set
# the slope the whole response follows, and the last taps of an order-8 prediction are usually
# telling the decoder nothing. Summed, a full eight-tap frame costs 34 bits.
TNS_COEF_BITS = (5, 4, 4, 4, 4, 3, 3, 3)
# Largest grid step the encoder will accept before it calls the fit hopeless. Two reflection
# coefficients a whole grid step apart is the same statement as a filter the code cannot carry.
_TNS_EPS = 1e-12


def tns_order(n2):
    """Taps a block of this length carries. Derived from n2, because that is what bounds the
    transform's own frequency resolution and the decoder has n2 from the header."""
    return int(max(1, min(TNS_ORDER_MAX, int(n2) // 512)))


def tns_count_bits(order):
    """Bits to name how many of `order` coefficients a frame sends."""
    return max(1, (int(order) - 1).bit_length())


def tns_coef_bits(i, bits=None):
    """Grid width of coefficient i. Past the end of the table the last entry stands, so a wider
    order keeps working and keeps costing the same."""
    tab = TNS_COEF_BITS if bits is None else tuple(bits)
    j = min(int(i), len(tab) - 1)
    return int(tab[j])


def tns_quantise(k, order=None, bits=None):
    """Round the fit onto the field's grid.

    `k` is what Levinson-Durbin produced; this returns what both sides will run their filter on,
    plus how many of the taps that leaves. A coefficient that rounds to zero is still in the
    filter if a later one survives, because the count is the last *nonzero* one and not a count of
    nonzero taps - the zeros inside the run are real zeros of the encoder's filter either way.
    """
    k = np.atleast_2d(np.asarray(k, np.float64))
    order = k.shape[1] if order is None else int(order)
    kq = np.zeros_like(k)
    for i in range(order):
        scale = float(1 << (tns_coef_bits(i, bits) - 1))
        kq[:, i] = np.clip(np.rint(k[:, i] * scale), 1.0 - scale, scale - 1.0) / scale
    return kq, _tns_count(kq)


_TNS_JIT = getattr(_BITS, "lpc_inverse", None)


def _tns_count(kq):
    """One past the last coefficient that is not zero, per row."""
    nz = np.flatnonzero(kq != 0.0) if kq.ndim == 1 else None
    if kq.ndim == 1:
        return int(nz[-1] + 1) if nz.size else 0
    out = np.zeros(kq.shape[0], np.int64)
    hit = kq != 0.0
    idx = np.flatnonzero(hit)
    if idx.size:
        rows = idx // kq.shape[1]
        cols = idx % kq.shape[1]
        np.maximum.at(out, rows, cols + 1)
    return out


def _tns_lpc(k):
    """Step-up recursion, parcor to the monic error filter, row by row.

    This is the only place the taps are formed, and it is arithmetic the decoder runs too. The
    update is A_i[m] = A_{i-1}[m] + k_i A_{i-1}[i-m]: the reversed slice is read before anything is
    written, which is the one place a careless vectorisation gets the recursion wrong.
    """
    k = np.atleast_2d(np.asarray(k, np.float64))
    L = int(k.shape[1])
    A = np.zeros((k.shape[0], L + 1), np.float64)
    A[:, 0] = 1.0
    for i in range(1, L + 1):
        ki = k[:, i - 1:i]
        if i > 1:
            A[:, 1:i] = A[:, 1:i] + ki * A[:, 1:i][:, ::-1]
        A[:, i] = ki[:, 0]
    return A


def tns_predict(X, k):
    """Y = A X along frequency: the prediction, and the spectrum the quantiser is given.

    FIR, so it goes through numpy in one call per tap and needs no recursion. Bins with fewer than
    i of history see nothing added, which is the zero-initial-condition choice the inverse makes the
    same way. A frame whose `k` is all zeros comes back untouched, and that is what an off frame
    means.
    """
    X = np.atleast_2d(np.asarray(X, np.float64))
    Y = X.copy()
    if k is None:
        return Y
    A = _tns_lpc(k)
    if A.shape[0] == 1 and X.shape[0] > 1:
        A = np.repeat(A, X.shape[0], axis=0)
    for i in range(1, A.shape[1]):
        if np.any(A[:, i]):
            Y[:, i:] = Y[:, i:] + A[:, i:i + 1] * X[:, :-i]
    return Y


def tns_synthesise(Y, k):
    """X = (1/A) Y along frequency: the inverse recursion, which is where the shaping happens.

    Sequential by construction, in the same order the compiled path walks it, so the machine that
    has the JIT and the machine that does not agree sample for sample. Everything the error costs
    is here: a residual error on any bin arrives at this bin and at its neighbours with the weights
    of the inverse filter.
    """
    Y = np.atleast_2d(np.asarray(Y, np.float64))
    if k is None:
        return Y
    A = _tns_lpc(k)
    if A.shape[0] == 1 and Y.shape[0] > 1:
        A = np.repeat(A, Y.shape[0], axis=0)
    # No size threshold: the decoder calls this one frame at a time, and one row of bins is
    # already 2048 values. An earlier `>= 1 << 12` gate sent every real frame to the pure Python
    # recursion below (about 5 ms per frame) while the JIT path takes microseconds; the fallback
    # is what RSC3_NO_JIT=1 is for, not a size class.
    if _TNS_JIT is not None:
        return _TNS_JIT(Y, A)
    nc = Y.shape[1]
    out = np.empty_like(Y)
    L = A.shape[1] - 1
    # One row at a time is what a decode actually asks for, and at one row this loop's cost is the
    # number of numpy calls rather than the arithmetic: 2048 bins and L taps, each call multiplying
    # a row of one value. Plain float64 walks the same taps in the same ascending order, which is
    # `rsc3_bits.lpc_inverse`'s order too, so it agrees sample for sample at about seventeen times
    # the speed. That is what makes RSC3_NO_JIT=1 a check and not an hour.
    if Y.shape[0] == 1 and A.shape[0] == 1:
        y, a = Y[0], A[0]
        o = [0.0] * nc
        o[0] = float(y[0])
        for n in range(1, nc):
            s = float(y[n])
            for i in range(1, (L if L < n else n) + 1):
                s -= float(a[i]) * o[n - i]
            o[n] = s
        out[0] = o
        return out
    # One vector row per frequency bin: the recursion is sequential along frequency and parallel
    # across frames, and that is the only way both can be true at once.
    #
    # The first `head` bins are not free. `predict` writes the taps' history as zero for bins that
    # have none, so the inverse has to run from bin 1 and subtract whatever it has already made;
    # copying the first L bins of Y through, which is what a head loop does, leaves the frame's
    # lowest bins filtered by 1 instead of by 1/A and is an error the whole block then carries.
    out[:, 0] = Y[:, 0]
    for n in range(1, nc):
        s = Y[:, n].copy()
        for i in range(1, min(L, n) + 1):
            s -= A[:, i] * out[:, n - i]
        out[:, n] = s
    return out


def tns_response_db(k, n_coef, n_fft=None):
    """20 log10 |A(e^{j w})| on the grid the block actually resolves.

    Bin k sits at w_k = pi (k + 0.5) / n_coef, which is what the DCT-IV kernel of this transform
    says, and the same fact is used nowhere else. This is what makes the mask mean what the
    encoder means: a residual noise of N dB becomes N + response dB of audio noise, so a threshold
    that hides audio at T has to be stated in the coded domain as T + response. Where the fit says
    the signal is loud the response is negative, and the encoder is asked to be *more* careful
    there, which is the whole shaping claim in one sign.
    """
    A = _tns_lpc(k)
    L = A.shape[1] - 1
    w = np.pi * (np.arange(n_coef) + 0.5) / float(n_coef)
    z = np.exp(-1j * w)
    pw = np.arange(L + 1, dtype=np.float64)[:, None]
    Z = np.power(z[None, :], pw)
    step = max(1, int(1 << 22 // max(1, (L + 1) * n_coef * 16)))
    out = np.empty((A.shape[0], n_coef), np.float64)
    for s in range(0, A.shape[0], step):
        vals = np.einsum("ml,lk->mk", A[s:s + step], Z)
        out[s:s + step] = 20.0 * np.log10(np.maximum(np.abs(vals), _TNS_EPS))
    return out


def write_tns(w, k, order=None):
    """One frame's filter. Returns the bits it took.

    Off is one bit. On is that bit, a count, and then the coefficients the frame still has. The
    count is the last one that is not zero rather than a number of nonzero ones, because the zeros
    inside the run belong to the encoder's filter and the decoder has to expand the same one.
    """
    k = np.asarray(k, np.float64).reshape(-1)
    n = int(_tns_count(k.reshape(1, -1))[0])
    if order:
        n = min(n, int(order))
    if n == 0:
        w.put(0, 1)
        return 1
    t0 = w.bits()
    w.put(1, 1)
    w.put(n - 1, tns_count_bits(order or k.size))
    for i in range(n):
        b = tns_coef_bits(i)
        scale = 1 << (b - 1)
        v = int(np.rint(k[i] * scale))
        v = int(np.clip(v, -(scale - 1), scale - 1))
        w.put(v & ((1 << b) - 1), b)
    return w.bits() - t0


def read_tns(r, order):
    """The mirror of `write_tns`: (k, bits), with k None meaning the frame was not filtered.

    The count includes the one-bit flag. `write_tns` returns the whole field it wrote, and a reader
    that reported only what came after the flag was under-asking by one bit per frame — harmless to
    the samples, fatal to the claim that the reader's bits are what the writer spent.
    """
    t0 = r.tell()
    if r.get(1) == 0:
        return None, r.tell() - t0
    n = r.get(tns_count_bits(order)) + 1
    k = np.zeros(int(order), np.float64)
    for i in range(n):
        b = tns_coef_bits(i)
        v = r.get(b)
        lim = 1 << (b - 1)
        k[i] = ((v - (1 << b)) if v >= lim else v) / float(lim)
    return k, r.tell() - t0


def tns_field_bits(k, order=None):
    """What `write_tns` spends over a stack of frames, without writing it."""
    k = np.atleast_2d(np.asarray(k, np.float64))
    order = k.shape[1] if order is None else int(order)
    n = _tns_count(k)
    if np.ndim(n) == 0:
        n = np.atleast_1d(n)
    bits = np.where(n > 0, 1 + tns_count_bits(order), 1).astype(np.int64)
    for i in range(int(n.max()) if n.size else 0):
        bits += np.where(n > i, tns_coef_bits(i), 0)
    return int(bits.sum())


def tns_boost_db(k, n_coef):
    """How far each frame's inverse filter lifts a bin, in dB. The gate a response ceiling reads.

    A bin where the fit's response is 20 dB down is a bin the decoder's inverse filter lifts by
    20 dB, so this is the number that separates a shaping filter from a resonator, and it is not
    the same number as the prediction gain: a fit can be accurate and still be unsafe, which is
    exactly the shape of the answer the measurements came back with.
    """
    resp = tns_response_db(k, n_coef)
    return np.max(-resp, axis=1) if resp.ndim > 1 else float(np.max(-resp))


def tns_enabled(k):
    """Which frames a filter array actually filters. A row of all zeros is the same statement as
    no filter at all, and both sides treat it that way."""
    k = np.atleast_2d(np.asarray(k, np.float64))
    return np.any(k != 0.0, axis=1)


def _tns_flat_cols(widths, width):
    """The band stack's columns in coefficient order, padded columns dropped. Cached, because a
    file asks for the same geometry once per frame and nothing about it moves."""
    key = (tuple(int(v) for v in np.asarray(widths).reshape(-1)), int(width))
    hit = _TNS_FLAT_CACHE.get(key)
    if hit is None:
        w = np.asarray(key[0], np.int64)
        cols = np.empty(int(w.sum()), np.int64)
        off = 0
        for j, wj in enumerate(w):
            cols[off:off + wj] = j * key[1] + np.arange(wj)
            off += wj
        _TNS_FLAT_CACHE[key] = cols
        hit = cols
    return hit


_TNS_FLAT_CACHE = {}


def tns_filter_stack(X3, k, widths=None, width=16):
    """The inverse filter across a band stack, in coefficient order.

    A stack is not a reshape when the grid is ragged, and the padded columns are not coefficients.
    Both are dropped on the way out and put back zero on the way in, which is what a coefficient
    row is: the padding never had a value for the filter to see.
    """
    if k is None:
        return X3
    k = np.asarray(k, np.float64).reshape(-1)
    if not np.any(k != 0.0):
        return X3
    if widths is None:
        row = X3.reshape(1, -1)
        return tns_synthesise(row, k).reshape(X3.shape)
    cols = _tns_flat_cols(widths, width)
    flat = X3.reshape(1, -1)[:, cols]
    back = tns_synthesise(flat, k)
    out = np.zeros_like(X3.reshape(1, -1))
    out[:, cols] = back
    return out.reshape(X3.shape)

