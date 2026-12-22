"""
RSC3 prototype codec: block-transform coding on an MDCT, with a perceptual bit allocation.

Everything here is measured, not assumed:

* The transform is the ISO/IEC-23003-3 / wiki form, kernel
      C[n,k] = cos( pi/N * (n + 0.5 + N/2) * (k + 0.5) ),  block 2N, hop N,
  with the lapped window w[n] = sin( pi (n+0.5) / (2N) ). Analysis X = C^T (w*x), synthesis
  y = w * (2/N) C X, and windowed overlap-add is exact to ~1e-15 (see transform_check.py).
  Both directions run through one complex DFT, so this is the form a Luau decoder would port.
* A full-scale sine measures |X| = N/2 (measured to 0.3%), so `amplitude()` puts coefficients
  in dBFS-comparable units. Every perceptual threshold below is in those units. The threshold
  is the simultaneous mask. A flat floor stands in only where no masker reaches, so a silent
  bin is not chased downward and a hearing curve cannot delete a band the rate can carry.
* The quantiser is the classical scalefactor + mantissa split, so the model's 6.02 dB/bit
  assumption is true of the output rather than merely asserted.

Speed: every stage is vectorized across frames, chunked so the intermediates stay bounded.
The per-frame scalar forms are kept as `*_1` helpers because the reference implementation is
what says a vectorized rewrite is still the same codec, not a plausible new one.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

MAX_BITS_PER_COEF = 16
BAND_WIDTH = 16                      # coefficients per scalefactor band
CHUNK = 128                          # frames per vectorized batch
# No-masker floor, dBFS. Simultaneous masking is the threshold wherever a real masker
# reaches. This only replaces the "nothing is masking" sentinel: 16-bit dither sits near
# -96 dBFS, and -120 stops the waterfill short of numerical silence. It is not a hearing
# curve. The old absolute-threshold table ended at 16 kHz and was held there, which pinned
# everything above that to about -36 dBFS and made those bands illegal at any bitrate.
QUIET_FLOOR_DBFS = -120.0


# ---------------------------------------------------------------- transform

_WIN = {}
_DCT4 = {}


def window(N2):
    """Lapped analysis/synthesis window, length N2 = 2N. Tabulated: every frame uses the same one."""
    w = _WIN.get(N2)
    if w is None:
        w = np.sin(np.pi * (np.arange(N2) + 0.5) / N2)
        _WIN[N2] = w
    return w


def _dct4_tabs(L):
    """The three twiddles and the even/odd index, once per length. Same values dct4 used to
    build on every call, so a cached table does not move a coefficient."""
    tab = _DCT4.get(L)
    if tab is None:
        m = np.arange(L)
        r = np.arange(L // 2)
        tab = (
            np.exp(1j * np.pi * m / (2 * L)),
            np.exp(1j * np.pi * m / L),
            np.exp(1j * np.pi * (m + 0.5) / (2 * L)),
            r,
            2 * r,
            2 * r + 1,
        )
        _DCT4[L] = tab
    return tab


def dct4(v):
    """
    DCT-IV via one length-L complex inverse DFT, read out in even/odd bin pairs:
        C_k = 2 Re( e^{i pi (k+0.5)/(2L)} * sum_m v_m e^{i pi m/(2L)} e^{i pi m k / L} )
    which is two half-used inverse DFTs, i.e. one length-L complex FFT's worth of work.
    Verified against scipy's DCT-IV to 1e-15 for L = 8 .. 2048. Works on any stack of rows.

    A single length-L/2 FFT reaches the same cosine and runs faster, and it disagrees with
    this one by ~1e-13 at L = 2048. That is enough to move a mantissa sitting on a rounding
    boundary, so the transform that already matches the kernel stays.
    """
    L = v.shape[-1]
    e1, e2, tw, r, ke, ko = _dct4_tabs(L)
    q = v * e1
    A = np.fft.ifft(q, axis=-1) * L                       # output bins k = 0, 2, 4, ...
    B = np.fft.ifft(q * e2, axis=-1) * L                  # bins 1, 3, 5, ...
    C = np.empty(v.shape, float)
    C[..., ke] = 2 * (tw[ke] * np.take(A, r, axis=-1)).real
    C[..., ko] = 2 * (tw[ko] * np.take(B, r, axis=-1)).real
    return C


def mdct(x, N2):
    """One windowed block of N2 samples -> N2/2 coefficients. Fold verified against the kernel."""
    h = N2 // 4
    a, b = x[:h], x[h:2 * h]
    c, d = x[2 * h:3 * h], x[3 * h:]
    return 0.5 * dct4(np.concatenate([-c[::-1] - d, a - b[::-1]]))


def imdct(X, N2):
    """N2/2 coefficients -> N2 samples, before window and overlap-add. Fold transpose, scale 1/N."""
    v = dct4(X)
    h = N2 // 4
    p, q = v[:h], v[h:2 * h]
    return (2.0 / N2) * np.concatenate([q, -q[::-1], -p[::-1], -p])


def _mdct_blocks(B, N2):
    """Rows of windowed blocks -> rows of coefficients. Same fold, batched."""
    h = N2 // 4
    u = -B[:, 2 * h:3 * h][:, ::-1] - B[:, 3 * h:4 * h]
    v = B[:, :h] - B[:, h:2 * h][:, ::-1]
    return 0.5 * dct4(np.concatenate([u, v], axis=1))


def _imdct_blocks(X, N2):
    """Rows of coefficients -> rows of time-domain samples, before windowing. Same transpose."""
    h = N2 // 4
    v = dct4(X)
    p, q = v[:, :h], v[:, h:2 * h]
    return (2.0 / N2) * np.concatenate([q, -q[:, ::-1], -p[:, ::-1], -p], axis=1)


def analyse(x, N2):
    """
    Signal -> (frames, coefficients). Hop is N2/2. Trailing frames are zero-padded rather than
    dropped, so the last windowed block still reconstructs its samples; nothing is thrown away.
    """
    n_samples = len(x)
    hop = N2 // 2
    n_frames = int(np.ceil(n_samples / hop)) + 1
    w = window(N2)
    X = np.empty((n_frames, hop), float)
    for s in range(0, n_frames, CHUNK):
        e = min(s + CHUNK, n_frames)
        a, b = s * hop, e * hop + N2
        buf = np.zeros(b - a, float)
        take = max(0, min(b, n_samples) - a)
        buf[:take] = x[a:a + take]
        idx = np.arange(e - s)[:, None] * hop + np.arange(N2)
        X[s:e] = _mdct_blocks(w * buf[idx], N2)
    return X, hop


def synthesise(X, N2, out_len):
    """
    Coefficients -> signal. Windowed overlap-add, the exact inverse of analyse() to ~1e-15.

    With hop = N2/2 every sample is covered by exactly two frames, so the overlap-add is a
    pairwise sum rather than a loop: the block at output position i*hop is
        acc[i, 0 : hop] + acc[i-1, hop : N2]
    which flattens straight into the output.
    """
    hop = N2 // 2
    w = window(N2)
    out = []
    tail = None
    for s in range(0, X.shape[0], CHUNK):
        e = min(s + CHUNK, X.shape[0])
        acc = _imdct_blocks(X[s:e], N2) * w
        d = acc[:, :hop].copy()
        d[1:] += acc[:-1, hop:]
        if tail is not None:
            # this chunk's first block still needs the previous chunk's second half,
            # which lives one chunk back and would otherwise be dropped per CHUNK frames
            d[0] += tail
        tail = acc[-1, hop:].copy()
        out.append(d.reshape(-1))
    full = np.concatenate(out)
    return full[:out_len]


def amplitude(X, N2):
    """Coefficients in amplitude units, where a full-scale sine is 1.0. The MDCT gain is N/2."""
    return X * (2.0 / (N2 / 2))


# ------------------------------------------------------------- psychoacoustics

def _erb_rate(n_coefs, sr):
    """ERB-rate axis (21.4 log10(1 + 0.006 f), f in Hz). One convention, on purpose: two
    conventions for the same axis is how masking slopes end up mis-scaled by 15%, and the
    first version divided f by 1000, which squeezed 24 kHz into about one ERB."""
    hz = np.maximum(np.arange(n_coefs) * sr / (2 * n_coefs), 1.0)
    return 21.4 * np.log10(1.0 + 0.006 * hz)


def _window_min(Xdb, w):
    """lmin[i] = min of the w bins left of i, rmin[i] = min of the w bins right of i.
    Padded so the ends read +inf rather than inventing a valley that isn't there."""
    inf = np.full((Xdb.shape[0], w), np.inf)
    lp = np.concatenate([inf, Xdb[:, :-1]], axis=1)
    rp = np.concatenate([Xdb[:, 1:], inf], axis=1)
    lmin = sliding_window_view(lp, w, axis=1).min(axis=-1)[:, :Xdb.shape[1]]
    rmin = sliding_window_view(rp, w, axis=1).min(axis=-1)[:, :Xdb.shape[1]]
    return lmin, rmin


def _ex_cumsum(x):
    """
    Prefix sums that EXCLUDE the element at each position: out[i] = sum(x[:i]). The exclusion
    is the whole point, since it keeps a bin's own power out of its own threshold sum instead
    of adding and subtracting it. The reversed-array case is handled by the caller reversing
    the result back.
    """
    c = np.cumsum(x, axis=1)
    return np.concatenate([np.zeros_like(c[:, :1]), c[:, :-1]], axis=1)


def _mask_db_blocks(Xdb, sr, spread_up, spread_down, scale, prominence_db, prom_window,
                    max_maskers):
    """
    Simultaneous-masking threshold for a stack of frames. Identical model to mask_db(), which
    documents what each part is for; this is the same computation with the frame loop gone.
    """
    n = Xdb.shape[1]
    z = _erb_rate(n, sr)
    w = max(int(prom_window), 1)
    lmin, rmin = _window_min(Xdb, w)
    left = np.concatenate([np.ones((Xdb.shape[0], 1), bool), Xdb[:, :-1] < Xdb[:, 1:]], axis=1)
    right = np.concatenate([Xdb[:, :-1] > Xdb[:, 1:], np.ones((Xdb.shape[0], 1), bool)], axis=1)
    dip = Xdb - np.maximum(lmin, rmin)        # drops into a valley on BOTH sides
    peak = left & right & (dip > prominence_db)

    # loudest maskers win: rank every bin by level, keep the first max_maskers peaks, then
    # PACK them to the front. The pack is the part that is easy to get wrong: peaks sit in a
    # level-rank order that is full of non-peaks, so the r-th peak is not in column r, and
    # slicing [:max_maskers] without packing drops every peak that landed further down the
    # rank. That deletes maskers rather than adding them, which reads as a quiet frame and
    # not as an error. Stable sort by "is this an active masker" compacts them while keeping
    # the level order, and the rest of the row falls away.
    order = np.argsort(-Xdb, axis=1)
    is_peak = np.take_along_axis(peak, order, 1)
    active = np.logical_and(np.cumsum(is_peak, axis=1) <= max_maskers, is_peak)
    got = active.any(axis=1)
    out = np.full(Xdb.shape, -200.0)
    if not got.any():
        return out
    m = max(int(active.sum(axis=1).max()), 1)
    # np.argsort orders False before True, so sorting `~active` stably is what leaves the real
    # maskers in the leading columns; sorting `active` (the obvious-looking version) keeps the
    # empty slots in front and drops every masker off the end, silently.
    perm = np.argsort(~active, axis=1, kind="stable")
    packed = np.take_along_axis(np.where(active, order, 0), perm, 1)
    sel = np.take_along_axis(active, perm, 1)[:, :m]
    cand = np.where(sel, packed[:, :m], 0)
    # Only real maskers contribute; an empty slot carries no power, or the frame gains a
    # phantom masker at bin 0 that raises thresholds and steals bits from the real ones.
    P = np.where(sel, 10.0 ** (0.1 * np.take_along_axis(Xdb, cand, 1)), 0.0)
    # The skirt is LINEAR in ERB-rate distance, which makes the kernel rank-1:
    #     10**(-c*(z_i - z_j)) = 10**(-c*z_i) * 10**(+c*z_j)
    # so summing maskers above or below bin i is a cumulative sum, not a matrix. The old form
    # built (frames x maskers x bins) of exponentials - 35M elements on this material, and it
    # was the stage that dominated allocate. This is 66x faster and agrees with the definition
    # to 1e-15; mask_speed.py measures both, skirt_debug.py proves the algebra.
    dense = np.zeros(Xdb.shape)
    rows = np.arange(Xdb.shape[0])[:, None] * np.ones((1, cand.shape[1]), int)
    np.add.at(dense, (rows, cand), P)
    cu = 0.1 * spread_up            # decades per ERB, up and down, so the kernel is exact
    cd = 0.1 * spread_down
    # EXCLUSIVE prefix sums, so a masker's own power never enters and the threshold at a
    # masker bin is the sum of the OTHER maskers, computed at full precision. Summing self and
    # subtracting is the same algebra and a catastrophic one: at a loud bin the two agree to
    # ~16 decades, which leaves cancellation residue where the answer should be zero. Measured:
    # the inclusive form drifts 1.2e-2 dB off the explicit loop on real frames, the exclusive
    # form 5.6e-8 dB. Both spend identical bit maps, and the exclusive one costs nothing.
    x_up = dense * (10.0 ** (cu * z))
    x_dn = (dense * (10.0 ** (-cd * z)))[:, ::-1]
    up = (10.0 ** (-cu * z)) * _ex_cumsum(x_up)
    dn = (10.0 ** (cd * z)) * _ex_cumsum(x_dn)[:, ::-1]
    # A masker is never masked by itself, or the threshold sits at the masker's own level and
    # zeroes every loudest bin in the frame - the single most destructive mistake this model makes.
    combined = up + dn
    res = 10.0 * np.log10(np.maximum(combined, 1e-30)) + 10.0 * np.log10(scale)
    return np.where(got[:, None], res, -200.0)


def mask_db(Xdb, sr, n_coefs, spread_up=10.0, spread_down=25.0, scale=0.15,
            prominence_db=6.0, prom_window=16, max_maskers=48):
    """
    Simultaneous-masking threshold of one frame, in dBFS (Xdb must already be dBFS).

    Only real maskers mask. Taking every bin as a masker buries the frame in its own broadband
    energy, which is why the first version of this model allocated zero bits: the threshold rose
    above the signal everywhere. A bin only imposes a threshold if it is a local peak standing
    prominence_db above its neighbours, and at most `max_maskers` of them — real codecs cap the
    masker list for exactly this reason, and a frame that needs more than 48 is a noisy frame
    where the skirts are the least of its problems.

    Masker power spreads in ERB-rate, 10 dB/ERB upward and 25 dB/ERB downward (Glasberg-Moore),
    overlapping skirts add in power, and 15% of that sum is what actually masks.

    Prominence is a *local* contrast. Two wrong versions both make the filter inert or
    destructive: a global gate (Xdb > max - 6) admits one masker per frame whose skirt then
    covers everything, and a running min from both ends puts the "valley" at the quietest bin
    anywhere in the frame, which is 50+ dB below every peak, so every local maximum passes and
    noise bumps impose thresholds too.
    """
    if Xdb.ndim > 1:
        return _mask_db_blocks(np.atleast_2d(Xdb), sr, spread_up, spread_down, scale,
                               prominence_db, prom_window, max_maskers)
    z = _erb_rate(n_coefs, sr)
    lmin, rmin = _window_min(Xdb[None, :], max(int(prom_window), 1))
    lmin, rmin = lmin[0], rmin[0]
    left = np.concatenate([[True], Xdb[:-1] < Xdb[1:]])
    right = np.concatenate([Xdb[:-1] > Xdb[1:], [True]])
    peak = (left & right) & ((Xdb - np.maximum(lmin, rmin)) > prominence_db)
    cand = np.nonzero(peak)[0]
    if cand.size == 0:
        return np.full(n_coefs, -200.0)
    if cand.size > max_maskers:
        cand = cand[np.argsort(-Xdb[cand])[:max_maskers]]
    P = 10.0 ** (0.1 * Xdb[cand])
    d = z[None, :] - z[cand, None]
    att = np.where(d >= 0, spread_up * d, spread_down * (-d))
    combined = (P[:, None] * 10.0 ** (-0.1 * att)).sum(axis=0)
    self_p = np.zeros(n_coefs)
    self_p[cand] = P
    combined = np.maximum(combined - self_p, 0.0)
    return 10.0 * np.log10(np.maximum(combined, 1e-30)) + 10.0 * np.log10(scale)


# ---------------------------------------------------------------- allocation

def band_edges(n_coefs, width=None):
    """Contiguous coefficient groups sharing one scalefactor.

    `width` is read from the module when it is not given, rather than bound when the function was
    defined, because the encoder is allowed to pick a band width per file and a default frozen at
    import time is how it ends up grouping coefficients one way and spending bits another.
    """
    width = BAND_WIDTH if width is None else int(width)
    return np.unique(np.concatenate([[0], np.arange(width, n_coefs + 1, width), [n_coefs]]))


# Band geometry for --erb-bands. The step is what the flat grid's single knob cannot buy: a
# 32-bin band is 688 Hz wide at 600 Hz, where one ERB is 130 Hz and one band therefore covers
# about five critical bands, and 750 Hz wide at 15 kHz, where one ERB is 2170 Hz and one band is
# wider than the ear's own window. The spacing below is what makes both ends correct at once.
#
# The edges derive from (n_coefs, sr) alone, so a file that says ERB_FLAG carries no geometry
# side info: the decoder recomputes them and there is nothing to send, and nothing to drift.
ERB_DZ = 3.0
ERB_MAXW = 64
ERB_MINW = 2


def erb_band_edges(n_coefs, sr, dz=ERB_DZ, maxw=ERB_MAXW, minw=ERB_MINW):
    """Band edges stepping `dz` ERB-rate per band, floored and capped in bins.

    Same axis as `_erb_rate`, on the bin-index convention that function uses, so a band edge and
    the masking skirt that decided it agree about where a coefficient sits. `maxw` is a cap and
    not a failure of the axis: above roughly 6 kHz a uniform grid is already wider than one ERB,
    and 64 is what the existing pyramid tables can name (`BAND_MAX` is `_PVQ_N`). `minw` is the
    floor the advance cannot go below, so a band cannot be squeezed to nothing where the axis is
    finer than the grid.
    """
    z = _erb_rate(n_coefs, sr)
    df = sr / (2.0 * n_coefs)
    edges = [0]
    k = 0
    while k < n_coefs:
        k2 = int(round(((10.0 ** ((z[k] + dz) / 21.4) - 1.0) / 0.006) / df))
        k2 = min(max(k2, k + minw), min(k + maxw, n_coefs))
        if k2 <= k:                      # the axis is out of room inside minw
            k2 = min(k + minw, n_coefs)
            if k2 <= k:
                break
        edges.append(k2)
        k = k2
    return np.array(edges, np.int64)


def stream_edges(n2, sr, width, erb=False):
    """One geometry for one file: (edges, bins per band), from the header fields alone.

    Both tools call this and nothing else. The flat answer is what `band_edges` has always given,
    so a file without ERB_FLAG stacks coefficients exactly as it did, and an ERB file needs no
    geometry beyond `sr` and `n2` - which is the whole reason the change is a bit and not a field.
    """
    n_coefs = int(n2) // 2
    if erb:
        edges = erb_band_edges(n_coefs, sr)
    else:
        edges = band_edges(n_coefs, width)
    return edges, np.diff(edges).astype(np.int64)


def band_widths(n_coefs, sr, erb=False, width=None):
    """Bins per band, as both tools must agree on them.

    The flat grid is the `erb=False` case, so the flag is the only thing that changes the shape of
    this array and a uniform file can never be affected by it.
    """
    edges = (erb_band_edges(n_coefs, sr) if erb else band_edges(n_coefs, width))
    return np.diff(edges).astype(np.int64)


# ---------------------------------------------------------------- absolute threshold
#
# There is no absolute threshold in this codec, and the reason is a measurement and not a taste.
# `ath_dbfs` used to be the floor under the ERB-domain mask: a young-adult fit whose last term
# rises without bound past about 11 kHz, so its authority over the top octaves came from an
# extrapolation that measured nothing. Bounding it took two commits - holding the frequency
# argument at 16 kHz, then capping the value at 12 dB SPL - and both measured neutral, because a
# threshold is a legality test and the waterfill spends by rank, so the only regime where the floor
# had any say was past the point where every legal bit is bought. That is the same answer the mask
# itself gave when its strength was swept: in a rate-limited frame the rank cut decides the
# spending, and the floor is only a list of which bins are allowed to exist.
#
# So the list comes from the masking model now. `mask_db_erb` reaches a band with no masker in it
# through its spread skirts, and `--erb-open` is what stops a masker's skirt closing a band that
# has signal in it; neither of those needs a loudness scale to be worth anything. `_ref_codec.py`
# still carries the table it used to use, untouched, because that is what lets "byte-identical"
# mean something.


# Band edges for masking, at one ERB per band. The coding grid spends three; the mask model
# wants the auditory filter's own width, and no coding constraint applies to it. Derived from
# (n_coefs, sr) alone, cached because a full file asks for the same grid thousands of times.
_MASK_DZ = 1.0
_MASK_EDGES_CACHE = {}

# Partial-masking headroom, in dB, or None for full masking. `mask_db_erb` lets every band be
# a masker, and on tonal material that is all skirt: the measured shape of it was 84% of the
# bands closing against the bin model's 24%, because a threshold raised by distant maskers
# leaves the allocator nothing to buy. This caps any band's mask at `open_db` below its own
# power, so a band above silence always keeps some ladder. A module constant and not another
# argument for the same reason as TEMPORAL_MASK: the mask is read from three call sites and
# threading arguments through them is how a codec grows two masks. None is the shipped model,
# so setting nothing changes no byte and no decision.
ERB_OPEN_DB = None


# ------------------------------------------------------- mask shape dials
# Three questions about the SHAPE of the masking curve rather than its strength: does the skirt
# steepen with masker level, does it depend on where the masker sits, and does the band being
# masked matter on its own side. All three live on the band-domain model, because that is the only
# one of the two that writes the skirt as a matrix: the bin model's kernel is rank-1 by design
# (see `mask_db`, where the cumsum replaced a 35M-element tensor), and a slope that varies by
# masker is not rank-1. So these dials are unreachable on the shipping bin path without giving up
# that speedup, which is why they are here and not there, and why anything measured with them is
# about `--erb-mask` and not about a file that ships.
#
# Each is a single signed scalar, neutral at 0.0, so that "dial off" is one number and reproduces
# every byte. The reference constants beside them are not measurements; they exist so that a
# nonzero value says which way the curve moved and from where.
SLOPE_LEVEL_REF_DB = -30.0     # a masker here carries the shipping slope
SLOPE_LEVEL_DB = 0.0           # extra dB/ERB upward per 10 dB of masker level above the reference
SLOPE_CF_REF_ERB = 23.1        # the middle of the ERB-rate axis, about 1.9 kHz at this geometry
SLOPE_CF_DB = 0.0              # extra dB/ERB upward per 10 ERB of masker centre above the middle
PROBE_FLAT_DB = 0.0            # offset charged on the PROBE side by its own tonality, +tonal -noise


def _slope_up(masker_db, z, spread_up):
    """The upward skirt's slope, dB per ERB, one value per masker per frame.

    `SLOPE_LEVEL_DB` is the level question: a loud masker's skirt is not the same shape as a quiet
    one's, and which way this goes is not assumed - it is what a run with the dial on either side
    says. `SLOPE_CF_DB` is the same question about place. Both add to `spread_up` only, so the
    downward skirt keeps the constant it ships with and a dial set to zero returns that exactly.
    """
    s = spread_up + SLOPE_LEVEL_DB * (masker_db - SLOPE_LEVEL_REF_DB) / 10.0 \
        + SLOPE_CF_DB * (z - SLOPE_CF_REF_ERB) / 10.0
    # A slope that came out negative would make the skirt rise with distance, which is what a dial
    # set backwards looks like. It is clamped rather than trusted.
    return np.maximum(s, 0.0)


def _mask_band_edges(n_coefs, sr, dz=_MASK_DZ):
    key = (int(n_coefs), float(sr), float(dz))
    edges = _MASK_EDGES_CACHE.get(key)
    if edges is None:
        edges = erb_band_edges(n_coefs, sr, dz=dz, maxw=10 ** 9, minw=1)
        _MASK_EDGES_CACHE[key] = edges
    return edges


# Clip for the geometric mean, as a fraction of the band mean. A geometric mean over silence
# collapses: the numerical floor (1e-30) drags it down regardless of what the loud bins are, and
# every band reads tonal, which puts +3 dB on the noise frame this offset is supposed to see
# through. Clipping at a thousandth of the band's own mean makes flatness a measure of
# *contrast* - noise bins sit at the mean, one bin of tone sits far above the clip - and keeps
# the index continuous in between. It also makes flatness work inside a one-bin band, which an
# absolute floor never does, and that is why the window is the band itself and not a wider
# slice of the spectrum: a window padded with silence asks the wrong question, "is there
# anything near here", and answers it with "no" in every band. This clip was measured as a
# bug, not reasoned around: with it absent, a white-noise masker masked like a sine.
MASK_TONE_FLOOR = 1e-3


def mask_db_erb(Xdb, sr, n_coefs, spread_up=10.0, spread_down=25.0, scale=0.15,
                tone_db=3.0, noise_db=3.0, dz=_MASK_DZ, open_db=None):
    """
    Simultaneous-masking threshold in the ERB band domain instead of the bin domain.

    The bin model (`mask_db`) picks peaks one bin at a time and drags their skirts across the
    axis. That is one step short of the auditory periphery: the ear sums the excitation inside
    a critical band before it masks anything, and where a spectrum is flat, no bin is a peak
    and the bin model goes quiet on exactly the noisy frames the periphery is best at hiding.
    Here every band is a masker, the masker is a band power and not a bin, and the whole model
    is four steps:

    1. excitation per band = the band's power, on a one-ERB grid;
    2. spread it to the other bands, asymmetrically: 10 dB/ERB upward and 25 dB/ERB downward
       (Glasberg-Moore, and the same slopes the bin model uses, so the two are comparable);
    3. a tonality offset per masker - tonal maskers mask harder than noise of equal power. The
       tonality index is 1 minus the spectral flatness of the band, which is near 1 on a tone
       and near 0 on noise, so a masker shifts by `tone_db` on a tone and by -`noise_db` on
       noise. Flatness inside a band is the whole question, but only measured with the clip
       below: a raw geometric mean says "tonal" for every band that has anything silent in it,
       including a one-bin band with one noise bin in it;
    4. self is excluded, same as the bin model: a masker that raises its own band's threshold
       zeroes its own loudest bins, which is documented as the most destructive mistake here.

    The result is broadcast back over bins, and the allocator stays exactly where it is: the
    price it pays per bit is level minus threshold, so handing it a band-domain threshold is
    how this spends by signal-to-masker ratio without a new allocator. `scale` is the same
    masking efficiency the bin model calibrated (15%), so the two arms differ in domain and
    not in strength.
    """
    edges = _mask_band_edges(n_coefs, sr, dz)
    X2 = np.atleast_2d(Xdb)
    was1d = Xdb.ndim == 1
    p = 10.0 ** (X2 / 10.0)
    lo = edges[:-1]
    hi = edges[1:]
    pw = np.add.reduceat(p, lo, axis=1)                      # band power, (frames x bands)
    tau = np.zeros(pw.shape, np.float64)
    for j in range(len(lo)):                                # one band at a time, about 46 loops
        win = p[:, lo[j]:hi[j]]
        am = np.maximum(win.mean(axis=1), 1e-30)
        gm = np.log(np.maximum(win, (MASK_TONE_FLOOR * am)[:, None])).mean(axis=1)
        tau[:, j] = 1.0 - np.exp(np.minimum(gm - np.log(am), 0.0))   # flatness -> tonality
    pwr_db = 10.0 * np.log10(np.maximum(pw, 1e-30))
    masker_db = pwr_db + tone_db * tau - noise_db * (1.0 - tau)
    if open_db is None:
        open_db = ERB_OPEN_DB

    # Asymmetric skirts as a matrix, not a cumsum: at one ERB per band there are about 25 of
    # them, and the matrix is exact by definition where the rank-1 trick assumed a linear
    # spacing. Distances are in ERB-rate, the one axis both models share.
    z = _erb_rate(n_coefs, sr)[(lo + hi) // 2]               # z at each band's centre bin
    d = z[None, :] - z[:, None]                              # masker j minus probe i
    # Maskers BELOW a probe mask UPWARD, and that skirt is the shallow one: same convention as
    # mask_db, where d = z_probe - z_masker > 0 takes spread_up. With d read the other way the
    # matrix flips the two slopes and a tone hides its upper neighbours at 25 dB/ERB.
    if SLOPE_LEVEL_DB or SLOPE_CF_DB:
        # A slope that varies by masker is not one matrix any more: the level dial makes it a
        # function of (frame, masker), so the kernel becomes a per-frame tensor. At 46 mask bands
        # that is about 750k floats for this file, which is why the model is allowed to do it.
        #
        # The axes are the trap here, and `d` is what keeps them honest: it is indexed (probe,
        # masker), so broadcasting the slope onto its last axis is what puts one slope value per
        # masker and not one per probe. Getting that backwards raises no exception and disagrees
        # with the right kernel by about 0.5-0.9 dB on the loudest frames of `_soup15.wav` at these
        # dial values, which is small enough to read as a tuning difference and far too large to
        # ship on a guess. `_mask_gate.py` is what settles it, against a loop that has to name its
        # axes to exist.
        slope = _slope_up(masker_db, z, spread_up)                  # (frames, maskers)
        att = np.where(d >= 0.0, spread_down * d, (-d) * slope[:, None, :])
        W = 10.0 ** (-0.1 * att)
        i = np.arange(d.shape[0])
        W[:, i, i] = 0.0                                             # self is excluded, same rule
        exc = np.einsum("fm,fpm->fp", 10.0 ** (masker_db / 10.0), W)
    else:
        att = np.where(d >= 0.0, spread_down * d, spread_up * (-d))
        W = 10.0 ** (-0.1 * att)
        np.fill_diagonal(W, 0.0)
        exc = (10.0 ** (masker_db / 10.0)) @ W.T
    exc_db = 10.0 * np.log10(np.maximum(exc, 1e-30)) + 10.0 * np.log10(scale)
    if PROBE_FLAT_DB:
        # The tonality the shipping model charges the MASKER, charged on the band being masked
        # instead. A tonal probe is a concentrated probe, so the same masker noise hides under it
        # more easily; a noise-like probe is spread over the band and has nowhere to hide. Which
        # way the dial goes is the measurement, and it is signed. The guard keeps the dial-off path
        # on exactly the shipped arithmetic.
        exc_db = exc_db + PROBE_FLAT_DB * tau
    if open_db is not None:
        # A band keeps its ladder: its threshold may rise, but never past `pwr_db - open_db`,
        # so there is always a step of room left to buy in a band that has signal in it.
        exc_db = np.minimum(exc_db, pwr_db - open_db)
    out = np.empty(X2.shape, np.float64)
    for j in range(len(lo)):
        out[:, lo[j]:hi[j]] = exc_db[:, j:j + 1]
    return out[0] if was1d else out


def threshold_dbfs(A_db, sr, n_coefs=None, psycho=True, **kw):
    """
    The highest noise level that stays masked at each coefficient of one frame, or of a stack
    of frames. With psycho on, that level is the simultaneous-masking curve from `mask_db`.
    Where no masker reaches, the curve falls away and `QUIET_FLOOR_DBFS` takes over.

    psycho=False is the blind arm: the same flat floor and no frequency masking, so allocation
    follows level alone. psycho=True is the shipping bin-domain mask and writes the same bits it
    always wrote. psycho="erb" runs the band-domain model, `mask_db_erb`, over no floor at all:
    it is the only mode whose threshold is the mask alone, so a band is closed because a louder
    band is near it and never because of a loudness scale, and the only dial that loosens it is
    `--erb-open`. The name is what says which mask reached the file.
    """
    if n_coefs is None:
        n_coefs = A_db.shape[-1]
    erb = str(psycho).lower() == "erb"
    floor = np.full(n_coefs, QUIET_FLOOR_DBFS)
    if not psycho:
        return np.broadcast_to(floor, A_db.shape).copy() if A_db.ndim > 1 else floor.copy()
    m = mask_db_erb(A_db, sr, n_coefs, **kw) if erb else mask_db(A_db, sr, n_coefs, **kw)
    m = np.atleast_2d(m) if A_db.ndim > 1 else m
    if A_db.ndim > 1 and TEMPORAL_MASK > 0.0:
        m = m - _attack_cut(A_db, TEMPORAL_MASK)[:, None]
    if A_db.ndim > 1 and FORWARD_MASK_DB > 0.0 and FORWARD_DECAY_DB > 0.0:
        # Both dials have to be set, because a cap with no decay is a hold over the whole file.
        m = m + _forward_hold(m, FORWARD_MASK_DB, FORWARD_DECAY_DB)
    # The erb arm is the mask alone. The bin arm is floored where the bin model goes quiet on a
    # frame with no peak to be, which is the only thing that keeps silence from looking legal.
    return m if erb else np.maximum(floor, m)


# ------------------------------------------------------------- temporal mask
# A simultaneous mask is a picture of one frame, so it cannot tell an arriving sound from a
# steady one. On a frame that is mostly attack that costs real fidelity: the loudest, broadest
# bins of the hit pass as "masked" by the sum of their own skirts, get zero bits, and decode as
# holes in the transient - which is what listening to it sounds like. The fix here is only this:
# on a frame that just took a step up in energy, and on the frame leading into it, the threshold
# is lowered, so the ladder is allowed to buy what it was told not to.
#
# It is a module constant rather than another argument, and that is deliberate. The mask is read
# from three separate call sites (the prepared stack, the fill ceiling, and the band planner) and
# threading a new argument through all of them is how a codec ends up with two masks, one of them
# only in the encoder. Off by default, which is the only thing that keeps an old file's decisions
# reproducible, and the decoder never learns about it either way.
#
# Measured with it off, a uniform change to the mask strength does nothing: moz.wav writes the
# same file and the same error at 1.5, 3 and 6 dB of shift, because in a rate-limited frame the
# rank cut decides the spending and the mask only says which bins are allowed to exist. So the
# win here is the shape and not the amount, which is also why it survives. At 64 kbit/s moz.wav
# goes 20.30 -> 21.12 dB at 6 dB of cut and 22.55 dB at 48, each time writing a slightly smaller
# file, and a click train gains 5 dB at the hit. Nothing changes on material that does not move,
# and the frames it does touch are the ones that were losing detail anyway.
TEMPORAL_MASK = 0.0

# How far a frame's energy has to climb in one hop to be called an attack, in dB. Six is about the
# steepest slope the ear reads as a onset rather than a tremolo, and the cut saturates there so a
# frame that only half qualifies pays half.
ATTACK_RISE_DB = 6.0


# Forward masking, the other half of the same temporal picture. `_attack_cut` gives the bits BACK
# to a frame that just arrived; nothing gives the frame that follows a loud one its threshold, and
# a loud frame does keep masking for a few hops after it ends. The shape is a hold that decays: the
# mask's own level is held across frames, and whatever of it is still above the current frame's
# mask is added, up to a cap.
#
# It needs two numbers, and both are dials rather than claims. `FORWARD_MASK_DB` is the cap, the
# most a following frame's threshold may be lifted, and `FORWARD_DECAY_DB` is the hop it survives
# over, which is what stops a single transient from raising threshold for the rest of the file.
# The cap exists because a hold is not free: lift a following frame's threshold over its own level
# and that band closes and decodes as silence, which is the failure this line has to be measured
# for before it is worth anything. Both off is zero, and zero is the shipped file.
FORWARD_MASK_DB = 0.0
FORWARD_DECAY_DB = 0.0


def _forward_hold(m_db, amount, decay_db):
    """dB to add to each frame's threshold, from the mask that is still holding from earlier ones.

    A loop over frames is the whole point: a hold is a recursive quantity and a vectorized rewrite
    of it is a different model. The frames here are one file's, so the cost is one pass.
    """
    nfr = m_db.shape[0]
    lift = np.zeros_like(m_db)
    hold = m_db[0].copy()
    for t in range(nfr):
        hold = np.maximum(m_db[t], hold - decay_db)
        lift[t] = np.minimum(amount, np.maximum(hold - m_db[t], 0.0))
    return lift


def _attack_cut(Xdb, amount):
    """dB to take off each frame's threshold, by how much that frame's energy just arrived."""
    e = 10.0 * np.log10(np.mean(10.0 ** (Xdb / 10.0), axis=-1) + 1e-30)
    rise = np.clip((e - np.roll(e, 1)) / ATTACK_RISE_DB, 0.0, 1.0)
    rise = rise.copy()
    rise[0] = 0.0          # the first frame has no history to have arrived against
    return amount * np.maximum(rise, np.roll(rise, -1))


def _band_level_db(A_db, edges):
    """Each band's loudest coefficient, broadcast back over the band. A bin sitting well below
    its band's peak needs more bits to reach the same absolute noise, and this is where that
    charge comes from - the thing a per-coefficient formula gets wrong and why scalefactors exist."""
    b = np.zeros_like(A_db)
    for j in range(len(edges) - 1):
        lo, hi = int(edges[j]), int(edges[j + 1])
        b[:, lo:hi] = A_db[:, lo:hi].max(axis=1, keepdims=True)
    return b


def _band_level_abs(A, edges):
    s = np.zeros_like(A)
    for j in range(len(edges) - 1):
        lo, hi = int(edges[j]), int(edges[j + 1])
        s[:, lo:hi] = np.abs(A[:, lo:hi]).max(axis=1, keepdims=True)
    return np.where(s > 0, s, 1.0)


def waterfill(A_db, threshold_db, band_level_db, budget_bits):
    """
    Reverse water-filling for one frame, in the shape a scalefactor coder actually spends.

    A coefficient in a band whose scale sits at S gets step S*2^-b, so its noise is S - 6.02b and
    the bits that reach the threshold T_k are
        b_k = ceil( (S_band(k) - max(T_k, floor)) / 6.02 )
    which correctly charges extra for coefficients that sit far below their band's peak. But a
    coefficient already UNDER T_k takes zero bits: zeroing it leaves an error equal to its own
    level, which is under the threshold by definition, while quantising it with the coarse step
    its bits can buy would ADD noise above what it was hiding. Omitting this turns masked bins
    into error sources, which is why a pure tone's quiet neighbours ate 96% of its residual and
    capped the tone at 14.5 dB no matter how many bits the budget offered.
    Shared floor is the only degree of freedom; bisection keeps the *lowest* floor that fits,
    since a lower floor puts bits on more coefficients. Returning the highest feasible floor,
    the obvious mistake, starves the frame and reads as silence.
    """
    return _waterfill_all(A_db[None, :], threshold_db[None, :],
                          band_level_db[None, :], budget_bits)[0]


def _waterfill_all(A_db, threshold_db, band_level_db, budget_bits):
    """
    The bisection, kept as the reference: it is what says the selection below is the same
    codec and not a plausible new one. It is not used by `allocate` any more.

    60 iterations is not padding. Measured on real material the bit map is still changing at
    iteration 56, and that is correct rather than wasteful, because the bracket is roughly
    300 dB wide - its lower bound is the frame's most negative threshold, which can read
    -308 dBFS when every interesting bin sits near -20. So the search spends most of its
    steps resolving decibels no coefficient can occupy. The fix is not fewer iterations, it
    is not searching.
    """
    lo = threshold_db.min(axis=1) - 6.02
    hi = band_level_db.max(axis=1) + 6.02 * MAX_BITS_PER_COEF + 1.0
    best = np.zeros(A_db.shape, int)
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        floor = np.maximum(threshold_db, mid[:, None])
        room = np.where(A_db > floor, (band_level_db - floor) / 6.02, 0.0)
        bits = np.clip(np.where(room > 0, np.ceil(room), 0), 0, MAX_BITS_PER_COEF).astype(int)
        fits = bits.sum(axis=1) <= budget_bits
        hi = np.where(fits, mid, hi)
        lo = np.where(fits, lo, mid)
        best = np.where(fits[:, None], bits, best)
    return best


def ear_filter_share_db(level_db, hz, share=0.5):
    """Half the level of the auditory filter each band sits in, in dB.

    Filters are Glasberg and Moore's cam scale, z = 21.4 log10(1 + 0.00437 f).
    One cam is one filter. `level_db` is 10 log10 of the band power, which is
    what the pyramid waterfill already passes as 20 log10 of the band's L2.
    The masking skirts keep their own 0.006 axis. This scale is only the rank.

    Subtracting the whole filter level was measured to flatten every open band
    to one plane and lower the filter score (domain, 48 planes, 2.77 dB down
    to 2.14 dB). Half of it raised that score to 3.28 dB.
    """
    hz = np.asarray(hz, np.float64)
    z = 21.4 * np.log10(1.0 + 0.00437 * np.maximum(hz, 1.0))
    g = np.floor(z).astype(np.int32)
    power = 10.0 ** (np.asarray(level_db, np.float64) / 10.0)
    ng = int(g.max()) + 1
    nfr = power.shape[0]
    acc = np.zeros((nfr, ng), np.float64)
    np.add.at(acc, (np.arange(nfr)[:, None], np.broadcast_to(g, power.shape)), power)
    gdb = 10.0 * np.log10(np.maximum(acc, 1e-30))
    return float(share) * gdb[:, g]


# ---------------------------------------------------------------- price reference
# The rank is `band_level - 6.02*(b-1)` with nothing subtracted unless a caller hands `share_db`
# in, and no caller on the scalar path does. So a frame's auction is a race in absolute dBFS, and
# material that rolls off - everything, at some rate - loses the top octaves by the size of its own
# spectrum and not by the size of its audibility. That is what the census saw as bands "outbid by
# 28 to 34 dB", and it is why retuning the threshold could not reach it: the threshold is a legality
# test, and a floor of -120 dBFS makes a quiet high band *more* sellable, never less.
#
# The reference is the band's own level averaged over the frames of the channel, and `PRICE_REF_SHARE`
# says how much of that tilt leaves the price. It is a dial and not a model: the knee measured by
# `_hf_ref.py` is around 0.3, which is about a third of the natural roll-off, and past 0.45 the file
# starts buying treble with midband audibility. At 1.0 it is a disaster - 8 dB of error on
# `_cat15hf.wav` - and a reference that is applied whole is the mistake the first pass made.
#
# What is deliberately absent is a header field. The allocation is written into every stream, so the
# decoder never sees the reference: this changes which bits are bought, not what is read back, and
# a file it writes decodes on the old decoder. It also costs nothing, because the encoder computes
# it from the same `A` it was given and needs no second pass beyond the one it already does.
PRICE_REF_SHARE = 0.0           # fraction of the long-term band tilt taken off the price
PRICE_REF_REF = "mean"          # mean or median over frames; mean is what the knee was measured with


def price_ref_db(band_level_db, share=None, how=None):
    """The price reference, one value per coefficient, or None when the dial is off.

    `band_level_db` is what `allocate` prices on, so the reference is taken on the same quantity and
    not on a proxy for it. Averaging over frames is what makes it a reference and not a running
    level: it must not move with the frame it is correcting, or it stops being a shape and starts
    being a gain.
    """
    s = PRICE_REF_SHARE if share is None else float(share)
    if s == 0.0:
        return None
    how = PRICE_REF_REF if how is None else how
    if how == "median":
        ref = np.median(band_level_db, axis=0)
    else:
        ref = np.mean(band_level_db, axis=0)
    return np.broadcast_to(s * ref, band_level_db.shape)


def waterfill_select(A_db, threshold_db, band_level_db, budget_bits, max_bits=MAX_BITS_PER_COEF,
                     share_db=None):
    """
    Which bits a frame can afford.

    A bit's price is its level, S - 6.02*(b-1). `share_db` is subtracted from
    that when the caller has one. Pyramid bands pass half the level of the
    auditory filter the band sits in, so a band is priced as part of that
    filter. Without it the price is the raw level.

    A price at or below a bin's own threshold is not for sale, and a bit past
    the bin's own level is not either. Both of those buy quantisation noise
    above what the bin was hiding. The sale check stays on the raw level.
    `band_level_db` must already be floored at the threshold.
    """
    # Chunked, and the price table of a chunk is discarded. Holding every frame's prices
    # is about a gigabyte on a long file, which is the batch this codec already stopped doing.
    step = 6.02
    b = np.arange(1, max_bits + 1, dtype=np.float64)
    out = np.zeros(A_db.shape, np.int16)
    nc = A_db.shape[1]
    for s in range(0, A_db.shape[0], CHUNK):
        e = min(s + CHUNK, A_db.shape[0])
        part = None if share_db is None else share_db[s:e]
        flat = _price_chunk(A_db[s:e], threshold_db[s:e], band_level_db[s:e], b, step, part)
        out[s:e] = bits_from_prices(flat, budget_bits, nc, max_bits)
    return out


def _price_chunk(A_db, threshold_db, band_level_db, b, step, share_db=None):
    """Level, in dB, of bits 1..max. -inf where the bit cannot be bought.

    `share_db` is per bin and is removed from the rank only. The threshold
    test stays on the raw level, so a masked bin cannot become legal by sitting
    in a quiet filter.
    """
    S = band_level_db[:, None, :, None]
    A = A_db[:, None, :, None]
    thr = threshold_db[:, None, :, None]
    level = S - step * (b[None, None, None, :] - 1.0)
    legal = (thr < level) & (A > thr)
    if share_db is not None:
        level = level - np.asarray(share_db, np.float64)[:, None, :, None]
    return np.where(legal, level, -np.inf).reshape(A_db.shape[0], -1)


def waterfill_prices(A_db, threshold_db, band_level_db, max_bits=MAX_BITS_PER_COEF):
    """Price of every legal bit, shape (frames, coefficients * max_bits), chunked so the
    4-wide temporary stays inside a block of CHUNK frames."""
    step = 6.02
    b = np.arange(1, max_bits + 1, dtype=np.float64)
    nfr = A_db.shape[0]
    flat = np.empty((nfr, A_db.shape[1] * max_bits), np.float64)
    for s in range(0, nfr, CHUNK):
        e = min(s + CHUNK, nfr)
        flat[s:e] = _price_chunk(A_db[s:e], threshold_db[s:e], band_level_db[s:e], b, step)
    return flat


def bits_from_prices(flat, budget_bits, ncoefs, max_bits=MAX_BITS_PER_COEF, sorted_asc=None):
    """How many of each coefficient's prices sit strictly above the (budget+1)th largest.

    `sorted_asc` is `np.sort(flat, axis=1)` when the caller is about to ask this of many
    budgets. Ties at the rank are left unbought.
    """
    nfr, n = flat.shape
    j = min(int(budget_bits), n - 1)
    if sorted_asc is None:
        floor = -np.partition(-flat, j, axis=1)[:, j]
    else:
        floor = sorted_asc[:, n - 1 - j]
    got = flat > floor[:, None]
    return got.reshape(nfr, ncoefs, max_bits).sum(axis=2).astype(np.int16)


def allocate(A, sr, budget_bits, psycho=True, edges=None, search=False,
             A_db=None, thr=None):
    """
    Bits per (frame, coefficient). A is `amplitude()`-converted coefficients, one row per frame.

    A_db and thr are the log magnitude and the masking threshold, when the caller already
    has them. The fill ceiling is that same threshold, and recomputing it is a second mask
    for a number this function just threw away. Passing them in is optional: omitted, they
    are computed here, and the bits are the bits either way.
    """
    n_coefs = A.shape[1]
    if edges is None:
        edges = band_edges(n_coefs)
    if A_db is None:
        A_db = 20 * np.log10(np.maximum(np.abs(A), 1e-30))
    if thr is None:
        thr = threshold_dbfs(A_db, sr, n_coefs, psycho)
    blevel = _band_level_db(A_db, edges)
    bl = np.maximum(blevel, thr)
    if search:
        if PRICE_REF_SHARE:
            # The bisection prices and counts with the same quantity - room = (S - floor)/6.02 -
            # so there is no rank to subtract a reference from. A dial that is honoured on one
            # path and quietly ignored on the other is how a rate search stops matching the
            # encoder, so it is refused here rather than averaged out later.
            raise ValueError("PRICE_REF_SHARE is set, and the bisection path cannot carry a price "
                             "reference. Drop the dial or run without search=True.")
        return _waterfill_all(A_db, thr, bl, budget_bits)
    return waterfill_select(A_db, thr, bl, budget_bits,
                            share_db=price_ref_db(bl)).astype(int)


def quantise(A, bits, edges=None):
    """
    Round amplitudes onto the grid the allocation allows: step = band_scale * 2^-b, the band
    scale being that band's loudest coefficient in this frame, exactly the scale the allocation
    charged bits against. The step the decoder rebuilds from the transmitted scale and mantissa
    is bit-for-bit this one, so the 6.02 dB/bit the allocation spent is what actually comes out.
    (This is the uniform-mantissa stand-in for PVQ: real PVQ changes the error's shape, not the
    allocation that produced it.)
    """
    n_coefs = A.shape[1]
    if edges is None:
        edges = band_edges(n_coefs)
    scale = _band_level_abs(A, edges)
    step = np.where(bits > 0, 2.0 ** (-bits).astype(float), 0.0) * scale
    return np.round(A / np.where(step > 0, step, 1.0)) * step * (bits > 0)
