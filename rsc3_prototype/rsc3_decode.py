"""
rsc3_decode.py - RSC3 decoder CLI.

The point of this file is that it must not need the encoder. It reads the container and the
transform, and nothing else: no allocation model, no thresholds, no band maxima, no
encoder-side state. Until this file can produce sound from a .rsc3 alone, RSC3 has no
decoder, and every quality number in the prototype describes a codec that cannot be heard.

Usage:
    python rsc3_decode.py out.rsc3 -o decoded.wav
"""
from __future__ import annotations

import argparse
import os
import sys
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rsc3_codec as r3
import rsc3_progress as prog
import rsc3_stream as st


def _unstack(X3, edges, W):
    """Band-major form back to one row of coefficients. Without a geometry, a reshape.

    With one, the padded columns have to be dropped where they were added, and no reshape can say
    which those were. Both tools end their frames here, so this is where an encoder that guessed
    and a decoder that guessed differently would finally disagree.
    """
    if edges is None or W is None:
        X = np.asarray(X3)
        return X.reshape(X.shape[:-2] + (-1,))
    return st.ragged_unstack(X3, edges)


def decode_channel(payload, nfr, n2, width, fill=False, shape=False, sr=None, pvq=False,
                   progress=None, ms=False, sblock=st.SHAPE_BLOCK, pvq_compact=False,
                   edges=None, W=None, fold=False, tns=False, rank=False):
    """
    Rebuild the amplitude-domain coefficients using only what the stream says. The step comes
    from E and b in the file, and the amplitudes come out of reconstruct_bands, which is the
    encoder's own formula.

    `edges` and `W` are this file's band geometry, and the caller derives them from the header
    rather than being told them. Left out, every band is `width` bins, which is what a file whose
    ERB bit is clear has. That is the whole contract: a stream that says ERB is read on the ERB
    grid, and one that does not is read on the flat one, and the decoder is never given a geometry
    the encoder did not write.

    fill comes from the header flag, not from guessing. Everything else the decoder needs for
    the noise - which bands are dead, and what values the noise takes - it can derive, and that
    is precisely why the fill is affordable. What it cannot derive is how loud, so that is the
    one thing the file has to say. shape is likewise the header's business: the region comes
    from sr and the block geometry, both of which the header already carries.

    pvq is the header flag for a pyramid on every live band: the band's energy and
    a shape over all of its bins, in place of the scalar mantissas. Dead bands,
    including shaped noise, are read the same way either way.

    pvq_compact is PVQ_COMPACT_FLAG: the pulse count of each band comes from that band's own
    depth and the gain arrives without the top bit that is always 1. Read from the header rather
    than assumed, because a decoder that guesses which fields a file carries guesses wrong about
    half of them.

    progress, when set, is called once per frame. The CLI's status line uses it. Other
    callers leave it unset.

    ms reads the mid/side mask that channel 0 stores ahead of each frame. The file
    has one decision per four bands, and the mask comes back with that decision
    repeated per band. The spectra come back still rotated. The caller unmixes
    the pair. With ms clear the return is the coefficient array alone, which is
    what every older caller expects.

    fold is FOLD_FLAG: the dead bands above the crossover are band-folded from the longest
    contiguous live run below it instead of drawn as noise, at the same fill words. It is read
    from the header rather than assumed, because an old file with the bit clear must keep
    decoding to the noise it was written for.

    tns is TNS_FLAG: each frame carries the reflection coefficients of a prediction filter that
    its mantissas were coded through, read here ahead of the frame and inverted by
    reconstruct_bands. It is a per-frame field and not a header-sized one, so a file's filter can
    be switched off frame by frame without the format changing. With the bit clear nothing is read
    and the reconstruction is what it always was, which is the whole point of flagging it.

    rank is RANK_FLAG: the pyramid indexes arrive range-coded in one segment a frame, and
    this channel's adaptive model is rebuilt here frame by frame from the decoded symbols,
    exactly as the writer built its own. With the bit clear the indexes are at their fixed
    widths and no model exists, which is what every older file has.
    """
    if pvq and not sr:
        raise ValueError("a pulse field needs the sample rate from the header")
    n_coef = n2 // 2
    # The taps a block of this length carries, derived from n2 and nothing else, so this side
    # expands exactly the filter the writer formed even when it used fewer taps than that.
    tns_order = st.tns_order(n2)
    if W is not None:
        nb = len(W)
        width = int(max(W))
    else:
        nb = st.band_grid(n_coef, width)
    r = st.Reader(payload)
    rank_model = st._RankModel() if rank else None
    reg = st.shape_reg(sr, n2, width, edges=edges) if shape else None
    X = np.zeros((nfr, n_coef))
    prev_E = np.zeros(nb, np.int64)
    prev_b = np.zeros(nb, np.int64)
    masks = [] if ms else None
    for f in range(nfr):
        if ms:
            masks.append(st.read_ms(r, nb))
        # Ahead of the frame it was used to code, the same slot the writer puts it in. An off frame
        # is one bit and nothing else, and its reconstruction is the frame before the filter.
        kf = None
        if tns:
            kf, _tns_bits = st.read_tns(r, tns_order)
        if fill or shape or pvq:
            got = st.read_frame(r, prev_E, prev_b, width, fill=fill, shape=shape, reg=reg,
                                pvq=pvq, sr=sr or 0, n2=n2, sblock=sblock,
                                pvq_compact=pvq_compact, W=W, rank=rank,
                                rank_model=rank_model)
            if pvq:
                E, b, mant, codes, words, pulses = got
            elif shape:
                E, b, mant, codes, words = got
                pulses = None
            else:
                E, b, mant, codes = got
                words = None
                pulses = None
            X[f] = _unstack(st.reconstruct_bands(E, b, mant, codes, f, width, shape=words,
                                                pulses=pulses, fold=fold, widths=W, tns=kf),
                            edges, W)
        else:
            E, b, mant = st.read_frame(r, prev_E, prev_b, width, W=W)
            X[f] = _unstack(st.reconstruct_bands(E, b, mant, fold=fold, widths=W, tns=kf),
                            edges, W)
        prev_E, prev_b = E, b
        if progress is not None:
            progress()
    if ms:
        return X, np.stack(masks)
    return X


def main():
    ap = argparse.ArgumentParser(description="RSC3 decoder")
    ap.add_argument("input", help="input .rsc3")
    ap.add_argument("-o", "--output", default="decoded.wav")
    args = ap.parse_args()

    with open(args.input, "rb") as f:
        blob = f.read()
    h = st.unpack_header(blob)
    n2 = h["n2"]
    hop = n2 // 2
    n_samp = h["n_samples"]
    nfr = st.frame_count(n_samp, n2)
    off = h["body_off"]
    chans = []
    for L in h["lens"]:
        chans.append(blob[off:off + L])
        off += L
    if len(chans) != h["nch"]:
        raise ValueError(f"header says {h['nch']} channels, found {len(chans)} payloads")
    ms = bool(h["flags"] & st.MS_FLAG)
    sblock = st.shape_block(h["flags"])
    # The compact pyramid field only means something with a pyramid under it, and a file that
    # says both is a file somebody packed by hand. Take the pair together rather than trusting
    # either bit alone.
    pvq = bool(h["flags"] & st.PVQ_FLAG)
    pvq_compact = pvq and bool(h["flags"] & st.PVQ_COMPACT_FLAG)
    if ms and h["nch"] != 2:
        raise ValueError(f"mid/side flag is set and the file has {h['nch']} channels")
    # The ERB grid is not a width, so the bit is not decoration: it decides the shape of every
    # field below. The edges come from sr and n2, both of which the header already carries, which
    # is what lets the geometry cost one bit instead of a table.
    erb = bool(h["flags"] & st.ERB_FLAG)
    fold = bool(h["flags"] & st.FOLD_FLAG)
    tns = bool(h["flags"] & st.TNS_FLAG)
    rank = pvq and bool(h["flags"] & st.RANK_FLAG)
    edges = W = None
    if erb:
        edges, W = r3.stream_edges(n2, h["sr"], h["width"], erb=True)
        # A pyramid on the ERB grid is read the same way as everything else on this grid: each
        # band buys its codebook in its own bin count, so the K table and the index width are
        # asked per band. Nothing in the field says so, which is why both sides have to derive
        # the geometry from sr and n2 and agree down to the pulse.

    print(f"RSC3 decode   {args.input}", flush=True)
    print(f"   {n_samp} samples  {nfr} frames  {h['sr']} Hz  {h['nch']}ch   "
          f"payload {sum(h['lens']):,} B   budget {h['budget']} b/f", flush=True)
    # One step per frame, plus one per channel for the overlap-add, so the line is still
    # short of 100% while the samples are being rendered.
    bar = prog.Bar(nfr * h["nch"] + h["nch"], "decode")
    try:
        frames = []
        mask = None
        for i, p in enumerate(chans):
            if h["nch"] > 1:
                bar.set_label(f"decode  ch {i + 1}/{h['nch']}")
            got = decode_channel(p, nfr, n2, h["width"],
                                 fill=bool(h["flags"] & st.FILL_FLAG),
                                 shape=bool(h["flags"] & st.SHAPE_FLAG), sr=h["sr"],
                                 pvq=pvq, progress=bar.step, ms=ms and i == 0, sblock=sblock,
                                 pvq_compact=pvq_compact, edges=edges, W=W, fold=fold, tns=tns,
                                 rank=rank)
            if ms and i == 0:
                X, mask = got
                frames.append(X)
            else:
                frames.append(got)
        if ms:
            frames[0], frames[1] = st.ms_unrotate(frames[0], frames[1], mask, h["width"],
                                                   edges=edges, widths=W)
        # amplitude() is X * 4/N, so the inverse is X * N/4. N/4, not N/2: getting this wrong is
        # a silent 6 dB and the round trip is what catches it. The header gain is on top of that,
        # and only when the synthesis itself went past the ceiling.
        g = h["gain"]
        bar.set_label("decode  rendering")
        sig = []
        for f in frames:
            sig.append(r3.synthesise(f * (n2 / 4.0), n2, n_samp) * g)
            bar.step()
        pcm = np.clip(np.round(np.stack(sig, axis=1) * 32767.0), -32768.0, 32767.0)
        bar.set_label("decode  writing")
        with wave.open(args.output, "wb") as wf:
            wf.setnchannels(h["nch"])
            wf.setsampwidth(2)
            wf.setframerate(h["sr"])
            wf.writeframes(pcm.astype("<i2").tobytes())
        bar.close()
    finally:
        bar.close()
    # the fill is a property of the file, not of the person decoding it, so say which one was
    # read. A stream that lied about this would decode to silence or to noise in the wrong bands.
    print(f"   dead-band fill "
          f"{'on, mask-safe levels' if h['flags'] & st.FILL_FLAG else 'off'}"
          + (f", signal-shaped {'levels' if fold else 'noise'} above "
             f"{st.SHAPE_F0 / 1e3:.0f} kHz" if h['flags'] & st.SHAPE_FLAG else "")
          + (", high dead bands folded up from live content"
             if h['flags'] & st.FOLD_FLAG else "")
          + (", pyramid vectors on every live band"
             if h['flags'] & st.PVQ_FLAG else "")
          + (", pulse counts and gain top bits derived from the depths"
             if pvq_compact else "")
          + (", pyramid shape indexes range-coded"
             if h['flags'] & st.RANK_FLAG else "")
          + (", mid/side on the marked bands"
             if h['flags'] & st.MS_FLAG else "")
          + (", frames filtered along frequency"
             if h['flags'] & st.TNS_FLAG else "")
          + (f", shape words span {sblock} band" + ("s" if sblock != 1 else "")
             if h['flags'] & st.SHAPE_FLAG else ""))
    if g < 1.0:
        print(f"   playback gain {20 * np.log10(g):+.2f} dB")
    print(f"   wrote {args.output}  ({os.path.getsize(args.output):,} B)")


if __name__ == "__main__":
    main()
