"""
test_roundtrip.py - the two CLIs must disagree with each other by nothing at all.

The ES an encoder prints is only worth quoting if the decoder's output is the same signal.
Every earlier failure in this format was invisible to a test that looked at ES alone: the
decode crash showed up as audio quality, and the wrong delta reading showed up as a bigger
number, not an error. So this asserts two things:

  1. the samples the decoder writes are the samples the encoder's own reconstruction produced
     (to float rounding, not to a tolerance - if this is not ~1e-15 the decoder is doing its
     own arithmetic and the format is a lie);
  2. the decoder's ES against the original matches the encoder's reported ES. That is the
     number that goes in the README, and it means nothing until the other side proves it;
  3. on material that opens in silence, that silence is still silent in the decode. The two
     above are checks on bits, and the one failure that hurt someone passed both: the level
     was the only thing wrong with the file, and it was wrong by 30 dB;
  4. the same stream, decoded again with `RSC3_NO_JIT=1`, writes the identical file. The compiled
     stepping and the Python it mirrors are two implementations of one format, and only the
     recursion they disagree on can hide that - which is why this arm exists now that the
     prediction filter's inverse is one of them.

Both a comfortable and a desperate bitrate run here, because the desperate one is where the
grammar is most stressed and where a wrong field width survives longest.

The fixtures are the lab's 15 s cuts, cut from the long files on demand. Every wav in this repository
is gitignored, so on a clone where the lab holds no audio this writes its own six-second stereo
fixture - tones, a swept HF band, level steps, an impulse, decorrelated noise - and says so in the
output and exits 1 anyway. A round trip on a substitute beats a traceback, but it does not get to
call itself the lab's.

Run:  python test_roundtrip.py
"""
import os
import re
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

import rsc3_bits

FAILS = []

# The two-path decode check below is only a claim when there are two paths to compare. With no
# numba on the box both arms run the same Python, so it would pass by doing nothing.
_JIT_OK = getattr(rsc3_bits, "rice_decode", None) is not None


def run(*a, env=None):
    e = None
    if env:
        e = dict(os.environ)
        e.update(env)
    p = subprocess.run([PY, "-u", "-B", *a], cwd=HERE, capture_output=True, text=True, env=e)
    if p.returncode != 0:
        raise RuntimeError((p.stdout + p.stderr)[-2000:])
    return p.stdout


def lab(src):
    """A fixture is either one of the lab's wavs or, when this checkout does not have them, the
    substitute file this script wrote for itself - which is an absolute path in here."""
    return src if os.path.isabs(src) else os.path.join(LAB, src)


def read_wav(p):
    w = wave.open(p, "rb")
    sr = w.getframerate()
    raw = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768
    w.close()
    return raw.reshape(-1, 2), sr


def es(y, x, n2, sr):
    """Signal-to-error, with the ORIGINAL as the denominator. The encoder's number is
    mean(original^2) / mean(error^2); if you use the decoded signal instead, the number drifts
    whenever the codec discards energy, which is exactly the low-bitrate regime being tested -
    that is how a correct round trip got reported as a 5 dB failure."""
    lo = 3 * n2
    m = min(len(x), len(y)) - n2
    a, b = x[lo:m], y[lo:m]
    return 10 * np.log10(float(np.mean(a ** 2)) / max(float(np.mean((a - b) ** 2)), 1e-300))


def quiet_lead(src, out, secs=1.5):
    """The same fixture with silence bolted in front of it, which is the shape a real clip has
    when it starts quiet - and the only input that puts an *empty* band in front of the allocator.
    Material that merely starts quiet is not enough to hit that: a band with any energy in it gets
    an exponent and a direction, and the failure needs a band with neither."""
    x, sr = read_wav(lab(src))
    lead = np.zeros((int(secs * sr), x.shape[1]), np.float64)
    w = wave.open(out, "wb")
    w.setnchannels(x.shape[1])
    w.setsampwidth(2)
    w.setframerate(sr)
    w.writeframes(np.round(np.vstack([lead, x]) * 32767.0).astype("<i2").tobytes())
    w.close()
    return out, sr, lead.shape[0]


def one(src, kbps, n2=4096, extra=(), mode="safe", tag="", name=None, quiet=0.0):
    # The fixture list's short name is what goes in a failure message; `src` is a path, and on a
    # clone with no lab it is a long absolute one.
    label = name if name is not None else src
    tmp = f"_rt_{kbps}{tag}.rsc3"
    wav = f"_rt_{kbps}{tag}.wav"
    out = run(os.path.join(".", "rsc3_encode.py"), lab(src), "-o", tmp,
              "--bitrate", str(kbps), *extra)
    # The encoder's own ES, matched as a number rather than carved out of the text. The old form
    # was out.split("ES ") and the first chunk that contained "dB", which worked right up until
    # the encoder started printing "output peak +4.11 dBFS   playback gain -4.11 dB" ABOVE the
    # ES line: that line is a chunk containing "dB", and it is the first one, so every case in
    # the battery died with `could not convert string to float: 'RSC3'` - a gate that fails by
    # parsing, which is the worst kind of red because it argues with itself instead of the codec.
    hit = re.search(r"ES\s+(-?[\d.]+)\s*dB", out)
    if hit is None:
        raise RuntimeError("encoder printed no 'ES n dB'; its output format moved")
    enc_es = float(hit.group(1))
    # The measured rate, from the line that STARTS with it. Matching on the phrase alone is what
    # broke: the encoder now also prints "budget N b/f  set for 10 kbit/s per channel" first, so
    # the phrase match returned that line and this parsed float("budget").
    rate = re.search(r"^\s*([\d.]+)\s+kbit/s per channel", out, re.M)
    enc_kbps = float(rate.group(1)) if rate else 0.0
    run(os.path.join(".", "rsc3_decode.py"), tmp, "-o", wav)
    x, sr = read_wav(lab(src))
    y, _ = read_wav(wav)
    n = min(len(x), len(y))
    dec_es = es(y[:n], x[:n], n2, sr)

    # The same file through the other stepping path. `RSC3_NO_JIT=1` takes the bit reader, the
    # pyramid walk and the prediction-filter inverse off numba and onto the Python they mirror,
    # which is what a box without numba runs and the only arm that can claim the compiled path is
    # a faster codec rather than a different one. Byte check, not tolerance: both sides write int16,
    # so anything other than zero is a format disagreement and not rounding. The TNS inverse is the
    # newest thing this could have caught and caught nothing, because it is the newest recursion.
    if _JIT_OK:
        nowav = f"_rt_{kbps}{tag}_nojit.wav"
        run(os.path.join(".", "rsc3_decode.py"), tmp, "-o", nowav, env={"RSC3_NO_JIT": "1"})
        y_n, _ = read_wav(nowav)
        if y_n.shape != y.shape:
            FAILS.append(f"{label}@{kbps}: RSC3_NO_JIT=1 decoded {y_n.shape[0]} samples, the "
                         f"compiled path {y.shape[0]}")
        elif float(np.abs(y_n[:n] - y[:n]).max()) != 0.0:
            FAILS.append(f"{label}@{kbps}: RSC3_NO_JIT=1 decoded something else, max diff "
                         f"{float(np.abs(y_n[:n] - y[:n]).max()):.3e}")
    else:
        print("  note: no compiled stepping on this box, so the two-path check has nothing to say")

    # The invariant that actually gates shipping: the payload must reconstruct to the encoder's
    # own coefficients, exactly, before any of the file's rounding is considered. If this is
    # not zero the two CLIs do not share a format, whatever either ES number says.
    import rsc3_encode as enc
    import rsc3_decode as dec
    import rsc3_stream as st
    got = re.search(r"budget\s+(\d+)\s+b/f", out)
    if got is None:
        raise RuntimeError("encoder printed no 'budget n b/f'; its output format moved")
    budget = int(got.group(1))
    # Whether this file carries the noise fill comes off the header, not off a guess. That is
    # the whole point of the flag: a decoder with no encoder beside it can tell, and a test
    # that assumed it would be testing a decoder that only works when someone tells it.
    with open(os.path.join(HERE, tmp), "rb") as f:
        # HEADER_SIZE alone is not enough: unpack_header also reads the per-payload length
        # table that follows it, and the playback gain when the file carries one.
        hdr = st.unpack_header(f.read(st.HEADER_SIZE + 64))
    flags = hdr["flags"]
    gain = hdr["gain"]
    fill = bool(flags & st.FILL_FLAG)
    shape = bool(flags & st.SHAPE_FLAG)
    fold = bool(flags & st.FOLD_FLAG)
    pvq = bool(flags & st.PVQ_FLAG)
    pvq_compact = bool(flags & st.PVQ_COMPACT_FLAG)
    rank = bool(flags & st.RANK_FLAG)
    # The shape width is a header field. Rebuilding the file at the function default
    # while the CLI wrote a different width makes a correct decoder look broken.
    sblock = st.shape_block(flags)
    cap = 0
    if "--pvq-cap" in extra:
        cap = int(extra[extra.index("--pvq-cap") + 1])
    # Refinement leaves no header bit, so the only way this gate can encode the file it is
    # about to read is to read the command line that wrote it. Passing a flag the CLI did not
    # use is what makes an encoder-only claim testable: same input, both shapes of the story.
    refine = "--pvq-refine" in extra
    # Like refinement, the mask model is an encoder-side decision with no header bit, so the
    # command line is the only place that knows it ran. Leaving psycho=True here would re-encode
    # the file with the shipping bin mask and call the comparison a round trip.
    psycho = "erb" if "--erb-mask" in extra else True
    # The loosening dials ride with the model, not the geometry: the CLI applies them through
    # module constants, so the in-process re-encode below has to apply them too, or this gate
    # compares a file written under one mask against a re-encode done under another and calls
    # the difference a round trip. Both reset after, because every case in this file runs in
    # one process and the last arm's loosening is the next arm's silent regression.
    r3.ERB_OPEN_DB = (float(extra[extra.index("--erb-open") + 1])
                      if "--erb-open" in extra else None)
    n_samp = x.shape[0]
    width = hdr["width"]
    # Both modules keep the band width in a module global that their `main()` sets, and importing
    # them does not run `main()`. So from the day the encoder started picking 32- and 64-bin bands
    # per file, this gate was round-tripping 16-bin bands against a file that said something else:
    # the mid/side mask came out (353, 32) where the encoder wanted (353, 128), and the no-ms case
    # walked off the end of a 32-band row. The header is the only honest source of the geometry, so
    # take it from there and hand it to the modules the same way the CLI does.
    enc.WIDTH = dec.WIDTH = width
    r3.BAND_WIDTH = width
    # And the same for the other half of the geometry: a file that sets ERB_FLAG is coded on bands
    # no width describes, so this gate has to derive the edges from sr and n2 exactly like main()
    # does, and hand them to the decoder. An ERB file round-tripped with the flat grid here would
    # still "pass" as a mismatch of two wrong answers only if the two sides guessed alike.
    erb = bool(flags & st.ERB_FLAG)
    edges = W = None
    if erb:
        edges, W = r3.stream_edges(n2, sr, width, erb=True)
        enc.geometry(n2, sr, width, erb=True)
    else:
        # The flat grid means the module's ragged state has to be *cleared*, not left alone. The
        # arms in this file run in one process, and an ERB case that came before a flat one would
        # otherwise leave a 38-band EDGES behind, which the flat encoder would keep using.
        enc.geometry(n2, sr, width, erb=False)
    # Likewise the shape word's span: header bits, not the module's default. A test that left it at
    # the default read a wide word with the narrow codebook, which is a desync, not a round trip.
    sblock = st.shape_block(flags)
    nch_x = x.shape[1]
    As = [r3.amplitude(r3.analyse(x[:, c], n2)[0], n2) for c in range(nch_x)]
    ms = bool(flags & st.MS_FLAG)
    mask = None
    ms_kw = {"edges": edges, "widths": W} if erb else {}
    if ms:
        if nch_x != 2:
            FAILS.append(f"{label}@{kbps}: mid/side flag on {nch_x} channels")
        else:
            # The mask is an encoder-side decision now (quiet rule or rate/distortion search), so
            # this gate cannot guess it back from `ms_mask`: it reads the one that was written from
            # the payload itself. That is also the only way the in-process re-encode stays a check
            # of the format instead of a check of whichever encoder heuristic ran.
            with open(os.path.join(HERE, tmp), "rb") as f:
                blob = f.read()
            hdr_all = st.unpack_header(blob)
            off0 = hdr_all["body_off"]
            p0 = blob[off0:off0 + hdr_all["lens"][0]]
            _, mask = dec.decode_channel(p0, As[0].shape[0], n2, width, fill=fill, shape=shape,
                                         sr=sr, pvq=pvq, ms=True, sblock=sblock,
                                         pvq_compact=pvq_compact, edges=edges, W=W, fold=fold,
                                         rank=rank,
                                         tns=bool(flags & st.TNS_FLAG))
            mask = np.asarray(mask, np.uint8)
            if not np.any(mask):
                FAILS.append(f"{label}@{kbps}: mid/side flag set with an empty mask")
                mask = None
            else:
                As[0], As[1] = st.ms_rotate(As[0], As[1], mask, width, **ms_kw)
    # The prediction filter is decided the same way `main()` decides it: on the spectra the file
    # actually stores (so after the mid/side rotation), per channel, and read once. The header flag
    # is what says whether to fit at all, which keeps this gate honest about the one case where the
    # encoder turns the feature back off itself - a file whose frames all fail their own gate -
    # because then there is no field to read and the old decode is what this file needs.
    tns = bool(flags & st.TNS_FLAG)
    tns_all = [None] * nch_x
    enc_thr = [None] * nch_x
    if tns:
        tns_order = min(st.tns_order(n2), r3.TNS_ORDER)
        for c in range(nch_x):
            Adb_c = 20.0 * np.log10(np.maximum(np.abs(As[c]), 1e-30))
            th_c = r3.threshold_dbfs(Adb_c, sr, As[c].shape[1], psycho=psycho)
            k_c, th_on, _hot = enc.tns_prepare(As[c], Adb_c, th_c, sr, order=tns_order)
            tns_all[c] = k_c
            if th_on is not None:
                enc_thr[c] = th_on
    # A reservoir's plane counts are not one number, and the header carries only their mean, so
    # re-encoding this reference at the mean writes a flat file and calls the difference a format
    # bug. That is precisely what this gate did the first time it met a spread file: the encoder's
    # ES and the decoder's agreed to 0.0003 dB, and the four failures were all against a reference
    # built from the average. Rebuilding the spread is what keeps the byte check, and it is a
    # reconstruction of the allocation and not a check of the rate control - same geometry, same
    # mask, same target, asked of the same function - so if it ever lands somewhere else the red
    # reads as "the search stopped being reproducible", which is worth knowing in its own right.
    spread = None
    if "--reservoir" in extra:
        floor = (int(extra[extra.index("--reservoir-floor") + 1])
                 if "--reservoir-floor" in extra else 1)
        prepared = []
        for a, th in zip(As, enc_thr):
            adb = 20.0 * np.log10(np.maximum(np.abs(a), 1e-30))
            prepared.append((adb, th if th is not None else
                             r3.threshold_dbfs(adb, sr, a.shape[1], psycho=psycho)))
        spread = enc.reservoir_budget_for(
            As, prepared, sr, kbps * 1000.0 / (sr / (n2 / 2)) * As[0].shape[0] * nch_x, floor,
            fill, shape, mode, psycho, ms_all=[mask, None] if ms else [None] * nch_x,
            sblock=sblock, pvq_compact=pvq_compact, tns_all=tns_all)
    budget_all = [spread[c] for c in range(nch_x)] if spread is not None else None
    recons, decs = [], []
    got_mask = None
    for c in range(nch_x):
        p, rc = enc.encode_channel(As[c], sr, (budget_all[c] if budget_all is not None else budget),
                                   psycho=psycho, want_cost=False, fill=fill,
                                   mode=mode, shape=shape, pvq=pvq, pvq_cap=cap, sblock=sblock,
                                   pvq_compact=pvq_compact, pvq_refine=refine, rank=rank, fold=fold,
                                   ms=(mask if ms and c == 0 else None),
                                   **({"A_db": 20.0 * np.log10(np.maximum(np.abs(As[c]), 1e-30)),
                                       "thr": enc_thr[c], "tns": tns_all[c]} if tns else {}))
        if ms and c == 0:
            X, got_mask = dec.decode_channel(p, As[c].shape[0], n2, width, fill=fill,
                                             shape=shape, sr=sr, pvq=pvq, ms=True, sblock=sblock,
                                             pvq_compact=pvq_compact, edges=edges, W=W, fold=fold,
                                             rank=rank,
                                             tns=tns)
        else:
            X = dec.decode_channel(p, As[c].shape[0], n2, width, fill=fill, shape=shape,
                                   sr=sr, pvq=pvq, sblock=sblock, pvq_compact=pvq_compact,
                                   edges=edges, W=W, fold=fold, tns=tns, rank=rank)
        recons.append(rc)
        decs.append(X)
    if mask is not None and got_mask is not None:
        if got_mask.shape != mask.shape or not np.array_equal(got_mask, mask):
            FAILS.append(f"{label}@{kbps}: mid/side mask did not survive the payload")
        recons[0], recons[1] = st.ms_unrotate(recons[0], recons[1], mask, width, **ms_kw)
        decs[0], decs[1] = st.ms_unrotate(decs[0], decs[1], got_mask, width, **ms_kw)
    enc_stack, q_stack = [], []
    for c in range(nch_x):
        y_enc = r3.synthesise(recons[c] * (n2 / 4.0), n2, n_samp)
        y_dec = r3.synthesise(decs[c] * (n2 / 4.0), n2, n_samp)
        if float(np.abs(y_enc - y_dec).max()) != 0.0:
            FAILS.append(f"{label}@{kbps} ch{c}: decoded coefficients differ by "
                         f"{float(np.abs(y_enc - y_dec).max()):.3e}")
        # The file is the reconstruction times the playback gain, then rounded. The gain is
        # 1 unless the synthesis crossed the ceiling, and the wav has to follow it or a hot
        # file looks like a broken decoder.
        q = np.clip(np.round(y_enc * gain * 32767.0), -32768.0, 32767.0) / 32768.0
        if not np.array_equal(np.round(y[:n_samp, c] * 32768.0), np.round(q * 32768.0)):
            FAILS.append(f"{label}@{kbps} ch{c}: wav is not the rounded reconstruction")
        enc_stack.append(y_enc)
        q_stack.append(q)
    # the rounding shift, measured the same pooled way the CLI reports ES. Per-channel numbers
    # are not a bound: two channels can move in opposite directions and pool larger.
    enc_es_mine = es(np.stack(enc_stack, axis=1), x, n2, sr)
    rounded_es = es(np.stack(q_stack, axis=1), x, n2, sr)
    shift = rounded_es - enc_es_mine
    print(f"  {label}  target {kbps} kbit/s{'  ' + tag if tag else ''}   budget {budget} b/f"
          f"   encoded {enc_kbps:6.2f} kbit/s"
          f"   encoder ES {enc_es:5.2f} dB   decoder ES {dec_es:5.2f} dB")
    print(f"     int16 quantisation alone costs {shift:+.3f} dB of that")
    # The decoded file and the rounded reconstruction must be the same sound, to the last bit.
    # This is what "the decoder works" means; ES is only a description of it.
    if abs(dec_es - rounded_es) > 1e-6:
        FAILS.append(f"{label}@{kbps}: decoder ES {dec_es:.4f} disagrees with the rounded "
                     f"reconstruction {rounded_es:.4f}")
    # The encoder's own printed number is displayed to 0.01 dB, so it can only be checked to
    # 0.01 dB. Asking a 2-decimal report to match a full-precision measurement exactly is how
    # a test ends up with a fudge factor instead of a claim.
    if abs(enc_es - enc_es_mine) > 0.011:
        FAILS.append(f"{label}@{kbps}: encoder printed ES {enc_es} but its own signal says "
                     f"{enc_es_mine:.4f}")
    if len(y) < len(x) - n2:
        FAILS.append(f"{label}@{kbps}: decoded {len(y)} < input {len(x)}")
    if float(np.sqrt(np.mean(y[-6 * n2:] ** 2))) < 1e-9:
        FAILS.append(f"{label}@{kbps}: decoded output is all zeros")
    # Silence must stay silent. This is the one check on this page that is about loudness rather
    # than bits, and it is here because a bug that only shows up as level passed every other check
    # on this page: on the erb-mask arm an empty band was priced at the log guard (1e-30 reads as
    # -300 dBFS), found legal by a mask allowed to fall below it, bought with planes, and rebuilt
    # by the placer's forced pulse at the gain of an exponent that had never been computed - a
    # half-scale comb across the opening, while the encoder's own ceiling logic stored a playback
    # gain and reported a file that was merely 21 dB too quiet everywhere else.
    if quiet > 0.0:
        # Everything the synthesis window cannot reach: a block is N2 samples long, and content
        # that begins at t is already in the reconstruction N2/sr before t, so the last block of a
        # quiet lead is the window and not the allocator. Measured on this codec - a tone starting
        # at 1.5 s first appears 2368 samples early, 49 ms, and before that the lead is exactly
        # zero (-240 dBFS) - so one whole block is the safe figure to exclude.
        n_q = max(int(quiet * sr) - n2, sr // 10)
        got = float(np.abs(y[:n_q]).max())
        src = float(np.abs(x[:n_q]).max())
        if src > 1e-9:
            FAILS.append(f"{label}@{kbps}: the fixture's quiet lead is not quiet, so this case "
                         f"checks nothing")
        elif got > 1e-4:
            FAILS.append(f"{label}@{kbps}: {n_q / sr:.2f} s of digital silence decoded to "
                         f"{20 * np.log10(max(got, 1e-12)):+.1f} dBFS peak - the allocator is "
                         f"paying for bands that contain nothing")
    return enc_es


print("rsc3 encode -> decode through the files on disk")
# The lab holds no audio in git - *.wav is ignored on purpose - so the 15 s fixtures this test
# runs on are cut from the long files on demand. A fresh clone gets the same test for free;
# without this it fails on a missing file that was never meant to be committed.
FIXTURES = []
for stem in ("cam", "ij"):
    src15 = os.path.join(LAB, stem + "15.wav")
    if os.path.exists(src15):
        FIXTURES.append((src15, stem + "15"))
        continue
    long = os.path.join(LAB, stem + ".wav")
    if not os.path.exists(long):
        continue
    w = wave.open(long, "rb")
    sr = w.getframerate()
    if w.getnchannels() != 2:
        raise RuntimeError(f"{stem}.wav is {w.getnchannels()}ch; this test is written for the "
                           f"stereo lab files")
    d = w.readframes(int(15 * sr))
    w.close()
    o = wave.open(src15, "wb")
    o.setnchannels(2)
    o.setsampwidth(2)
    o.setframerate(sr)
    o.writeframes(d)
    o.close()
    FIXTURES.append((src15, stem + "15"))

# ...and when the lab has no audio at all, which is what a fresh clone looks like, this file used to
# die on a FileNotFoundError before asserting a single thing. So it writes its own fixture instead:
# built from the things this codec's paths are actually sensitive to - a stepped level (the rate
# solve and the fill both track level), tonal lows and mids, a swept HF band (where the fill and the
# pyramid fight), an impulse (the transient path), uncorrelated noise in each ear (so mid/side has
# work to do), deterministic off a fixed seed. That is a fixture, not music, and it is not the lab's,
# so it is named in the output and the run still exits non-zero: coverage that admits what it is
# standing in for, rather than a red that argues with itself.
SUBSTITUTE = None
if not FIXTURES:
    SUBSTITUTE = os.path.join(HERE, "_rt_substitute.wav")
    sr = 48000
    t = np.arange(int(6.0 * sr)) / sr
    env = 0.5 + 0.5 * (np.floor(t * 2.0) % 2)          # a level step twice a second
    rng = np.random.default_rng(1)
    sweep = np.sin(2 * np.pi * (6000 * t + 4000 * t * t / 6.0))
    click = np.zeros_like(t)
    n = int(0.004 * sr)
    for onset in (1.0, 3.5):
        i = int(onset * sr)
        click[i:i + n] += np.exp(-np.arange(n) / (0.0008 * sr)) * np.sin(2 * np.pi * 3300
                                                                        * np.arange(n) / sr)
    x = np.column_stack([
        0.50 * np.sin(2 * np.pi * 196.0 * t) * env + 0.25 * np.sin(2 * np.pi * 1320.0 * t)
        + 0.10 * sweep + 0.02 * rng.standard_normal(t.size) + click,
        0.40 * np.sin(2 * np.pi * 247.0 * t) * env + 0.30 * np.sin(2 * np.pi * 990.0 * t)
        + 0.08 * sweep[::-1] + 0.02 * rng.standard_normal(t.size),
    ])
    x = x / np.max(np.abs(x)) * 0.95
    o = wave.open(SUBSTITUTE, "wb")
    o.setnchannels(2)
    o.setsampwidth(2)
    o.setframerate(sr)
    o.writeframes(np.round(x * 32767.0).astype("<i2").tobytes())
    o.close()
    FIXTURES.append((SUBSTITUTE, "synth"))
    print("  SUBSTITUTE FIXTURE: no cam/ij wav in rsc2_testing_lab, so this ran on a 6 s synthesized"
          " stereo file. The round trip is real; the coverage is not the lab's.")

# One fixture is built regardless of what the lab owns, because the geometry it stands in for is
# not in any collection: 22050 Hz on the ERB grid is 36 bands, which is nine mid/side groups, and
# nine groups is where the mask's gap field was one bit short of the largest value it can be
# handed. The encoder raised instead of writing the file, so no stored file could ever have shown
# it - the only way to keep that closed is to make the file here.
ERB22 = os.path.join(HERE, "_rt_erb22.wav")
_sr22 = 22050
_t22 = np.arange(int(6.0 * _sr22)) / _sr22
_rng22 = np.random.default_rng(11)
_env22 = 0.5 + 0.5 * (np.floor(_t22 * 2.0) % 2)
_x22 = np.column_stack([
    0.50 * np.sin(2 * np.pi * 196.0 * _t22) * _env22 + 0.25 * np.sin(2 * np.pi * 1320.0 * _t22)
    + 0.06 * np.sin(2 * np.pi * 5200.0 * _t22) + 0.03 * _rng22.standard_normal(_t22.size),
    0.40 * np.sin(2 * np.pi * 247.0 * _t22) * _env22 + 0.30 * np.sin(2 * np.pi * 990.0 * _t22)
    + 0.05 * np.sin(2 * np.pi * 7600.0 * _t22) + 0.03 * _rng22.standard_normal(_t22.size)])
_x22 = _x22 / np.max(np.abs(_x22)) * 0.95
o = wave.open(ERB22, "wb")
o.setnchannels(2)
o.setsampwidth(2)
o.setframerate(_sr22)
o.writeframes(np.round(_x22 * 32767.0).astype("<i2").tobytes())
o.close()
for src, name in FIXTURES:
    for br in (128, 10):
        try:
            one(src, br, name=name)
        except Exception as e:  # a crash is a failure, not a skip
            FAILS.append(f"{name}@{br}: {e}")
            print(f"  {name}  target {br}   *** {str(e)[:200]}")

# The nine-group geometry, written and read through both tools at a rate no other arm here uses.
# This is the file that used to raise out of write_ms instead of being written.
try:
    one(ERB22, 24, extra=("--erb-bands", "--pvq"), tag="-erb22", name="erb22")
except Exception as e:
    FAILS.append(f"erb22@24: {e}")
    print(f"  erb22  target 24   *** {str(e)[:200]}")
# The loud fill levels each run by its own energy and sends no slope, so it writes different
# words than the default and shares nothing but the field widths. It gets its own round trip for
# that reason: a bug in how the two modes get written would otherwise only show up as audio.
try:
    one(FIXTURES[0][0], 10, extra=("--fill-mode", "mean"), mode="mean",
        tag="-loudfill", name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@10 loudfill: {e}")
    print(f"  {FIXTURES[0][1]}  target 10 loudfill   *** {str(e)[:200]}")
# The shape field is a bit map with a header flag of its own, and its decode path runs through
# read_shape, which nothing else touches. It ships ON by default now, which is why the case that
# used to test it stopped being evidence: `--fill-shape` printed the same budget and the same ES as
# the plain case, because it was asking for what auto already does. One arm was being measured twice
# and the other was not being measured at all, so this asks for the flag CLEAR - the shape decode
# path a default file never walks, and the one an older file carries. Same for the fill itself: a
# file with FILL_FLAG clear writes no fill words, which is a different frame grammar, not a quieter
# version of the same one.
for src, name in FIXTURES:
    try:
        # --no-fold so the SHAPE_FLAG-clear geometry is actually exercised; fold forces the
        # shape field on because it is the per-band level field folding scales to.
        one(src, 10, extra=("--no-fill-shape", "--no-fold"), tag="-noshape", name=name)
    except Exception as e:
        FAILS.append(f"{name}@10 noshape: {e}")
        print(f"  {name}  target 10 noshape   *** {str(e)[:200]}")
try:
    one(FIXTURES[0][0], 24, extra=("--no-fill-shape",), tag="-noshape-fold",
        name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@24 noshape-fold: {e}")
    print(f"  {FIXTURES[0][1]}  target 24 noshape-fold   *** {str(e)[:200]}")
# Band folding is the shipped reconstruction when the flag is set, so the default arms above
# exercise FOLD_FLAG on. This asks for the flag CLEAR, which is the noise path every file written
# before FOLD_FLAG existed still has to take.
try:
    one(FIXTURES[0][0], 10, extra=("--no-fold",), tag="-nofold", name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@10 nofold: {e}")
    print(f"  {FIXTURES[0][1]}  target 10 nofold   *** {str(e)[:200]}")
# Fold with no noise fill: the level field stays for the fold's amplitude correction while no
# noise is drawn. This is the flag combination that used to be rejected.
try:
    one(FIXTURES[0][0], 10, extra=("--no-fill",), tag="-nofill-fold",
        name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@10 nofill-fold: {e}")
    print(f"  {FIXTURES[0][1]}  target 10 nofill-fold   *** {str(e)[:200]}")
try:
    one(FIXTURES[0][0], 10, extra=("--no-fill", "--no-fold"), tag="-nofill",
        name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@10 nofill: {e}")
    print(f"  {FIXTURES[0][1]}  target 10 nofill   *** {str(e)[:200]}")
# The flag-clear path has to keep reconstructing with no mask in the payload. Default
# stereo encodes set the flag, so this one asks for the old channels explicitly.
try:
    one(FIXTURES[0][0], 128, extra=("--no-ms",), tag="-noms", name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@128 noms: {e}")
    print(f"  {FIXTURES[0][1]}  target 128 noms   *** {str(e)[:200]}")
# Both the band width and the shape word's span became per-file geometry in the header, and every
# case above only ever exercises whatever auto() happened to pick for these two rates. A width
# read from the header with the wrong codebook desyncs the frame, so each of the documented A/B
# settings - the pre-64-bin 16-bin band and the pre-wide 2-band shape word - gets its own trip
# through the two CLIs, because those are the files someone will actually compare by ear.
for extra, tag in ((("--band-width", "16"), "-w16"), (("--shape-block", "2"), "-blk2")):
    try:
        one(FIXTURES[0][0], 10, extra=extra, tag=tag, name=FIXTURES[0][1])
    except Exception as e:
        FAILS.append(f"{FIXTURES[0][1]}@10 {tag}: {e}")
        print(f"  {FIXTURES[0][1]}  target 10 {tag}   *** {str(e)[:200]}")
# The bit reservoir spends one file's budget unevenly, so the plane count moves from frame to frame
# and every frame has to state its own. That is grammar the count field already allows, and the
# failure mode if something reads it from anywhere else is not a crash: the reader would carry on,
# read the wrong mantissa count, and hand back audio that sounds like audio. So this is a round trip
# and not a unit test, and it runs at the rate where the spread is widest.
for src, name in FIXTURES:
    try:
        one(src, 10, extra=("--reservoir",), tag="-reservoir", name=name)
    except Exception as e:
        FAILS.append(f"{name}@10 reservoir: {e}")
        print(f"  {name}  target 10 reservoir   *** {str(e)[:200]}")

# The ERB grid is the geometry with no width, so it cannot be checked by reading one off the
# header. This arm is the only place in the gate where the two CLIs have to agree about band
# boundaries that neither side is told: the encoder derives them for the write and the decoder
# derives them for the read, and a disagreement is a desync at the first counts field.
try:
    one(FIXTURES[0][0], 24, extra=("--erb-bands",), tag="-erb", name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@24 erb: {e}")
    print(f"  {FIXTURES[0][1]}  target 24 erb   *** {str(e)[:200]}")

# Mid/side on the ragged grid: 38 ERB bands make ten groups of four with a two-band tail. This
# arm is the end-to-end check that the encoder's mask, the stream's ceil group count, and the
# decoder's ragged unrotate all agree about the partial last group.
try:
    one(FIXTURES[0][0], 24, extra=("--erb-bands", "--ms"), tag="-erb-ms",
        name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@24 erb+ms: {e}")
    print(f"  {FIXTURES[0][1]}  target 24 erb+ms   *** {str(e)[:200]}")
# The old quiet-band mask stays reachable as an encoder-only choice, and the stream it writes is
# the same grammar as the RDO mask. This arm is where that flag gets its own decode trip.
try:
    one(FIXTURES[0][0], 24, extra=("--erb-bands", "--ms", "--ms-heuristic"),
        tag="-erb-ms-heur", name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@24 erb+ms-heur: {e}")
    print(f"  {FIXTURES[0][1]}  target 24 erb+ms-heur   *** {str(e)[:200]}")

# The pyramid on the ragged grid is the pair that was rejected last time, and it is the one
# place where both sides must agree on the bin count without being told. This arm is the only
# end-to-end check that the decoder's per-band K tables and the encoder's per-band placer
# derive the same pulses; a disagreement here desyncs inside the first pyramid field.
try:
    one(FIXTURES[0][0], 24, extra=("--erb-bands", "--pvq"), tag="-erb-pvq",
        name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@24 erb+pvq: {e}")
    print(f"  {FIXTURES[0][1]}  target 24 erb+pvq   *** {str(e)[:200]}")

# The closed-loop shape is an encoder-only claim, and this arm is where that claim is tested:
# the same decode run must read a refined file with a decoder that was never told. Equal ES
# numbers here mean the refined shapes land in the codebook the reader already knows.
try:
    one(FIXTURES[0][0], 24, extra=("--erb-bands", "--pvq", "--pvq-refine"),
        tag="-erb-pvq-refine", name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@24 erb+pvq+refine: {e}")
    print(f"  {FIXTURES[0][1]}  target 24 erb+pvq+refine   *** {str(e)[:200]}")

# The ERB-domain mask is encoder-only in exactly the way refinement is: it changes which bands
# the waterfill opens, and the file carries nothing that says which model opened them. This arm
# proves the same decoder reads those decisions, and the gate re-encodes with psycho="erb" so
# the claim is about the format and not about which mask happened to be configured.
try:
    one(FIXTURES[0][0], 24, extra=("--pvq", "--erb-mask"), tag="-pvq-mask",
        name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@24 pvq+mask: {e}")
    print(f"  {FIXTURES[0][1]}  target 24 pvq+mask   *** {str(e)[:200]}")

# The loosening dials are read by the encoder from module constants the CLI sets, so this arm
# is also the gate's own proof that they travel with the file: same dial values in, or the
# re-encode opens different bands than the bytes on disk and the coefficient check below
# fails for reasons that have nothing to do with the format.
try:
    one(FIXTURES[0][0], 24, extra=("--pvq", "--erb-mask", "--erb-open", "18"),
        tag="-pvq-mask-loose", name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@24 pvq+mask-loose: {e}")
    print(f"  {FIXTURES[0][1]}  target 24 pvq+mask-loose   *** {str(e)[:200]}")

# Material that starts in silence, on the arm the band-domain mask ships with. A fixture that only
# starts *quiet* would not hit this: it takes a band with nothing in it at all, and the first frames
# of a clip that opens on silence are the only place in real material that reliably has one.
try:
    lead_path = os.path.join(HERE, "_rt_lead.wav")
    quiet_lead(FIXTURES[0][0], lead_path)
    one(lead_path, 32, extra=("--erb-bands", "--pvq", "--erb-mask", "--pvq-refine",
                              "--no-fill", "--no-fill-shape"), tag="-lead", quiet=1.5,
        name=FIXTURES[0][1] + "+lead")
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@32 quiet lead: {e}")
    print(f"  {FIXTURES[0][1]}  target 32 lead   *** {str(e)[:200]}")

# The pyramid field is the shipped rate-and-quality path, and no case here asked for it: `--pvq`
# appeared in none of them, so the strongest gate in the directory was proving a grammar the encoder
# does not use by default while the one it does use was only ever covered by test_stream's own
# accounting. Both arms run now, because PVQ_COMPACT_FLAG turned "which field did I just read"
# into a per-file question - and the flag-clear arm is the file someone will compare the new one
# against.
for extra, tag in (((), "-pvq"), (("--no-pvq-compact",), "-pvqold")):
    for br in (128, 10):
        try:
            one(FIXTURES[0][0], br, extra=("--pvq", *extra), tag=tag, name=FIXTURES[0][1])
        except Exception as e:
            FAILS.append(f"{FIXTURES[0][1]}@{br} {tag}: {e}")
            print(f"  {FIXTURES[0][1]}  target {br} {tag}   *** {str(e)[:200]}")

# The range-coded segment is per-frame grammar with a model carried across the channel, so its
# failure mode is a model that desyncs mid-file and decodes the tail to the wrong shapes while
# the head stays clean. One arm on the compact field, where the segment is the common case.
try:
    one(FIXTURES[0][0], 24, extra=("--pvq", "--rank"), tag="-rank", name=FIXTURES[0][1])
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@24 rank: {e}")
    print(f"  {FIXTURES[0][1]}  target 24 rank   *** {str(e)[:200]}")

# The prediction filter is the only flag in this grammar that changes samples rather than fields, so
# it gets its own trip through the two CLIs, and both halves of the claim get read: with the flag on,
# the decoder still rebuilds what the encoder reconstructed, through the coefficient field and the
# inverse filter; with it off, the file must carry nothing the decoder has to guess about. `--tns`
# is off by default, which is why the default arms above prove nothing about it either way.
for br in (128, 24):
    try:
        one(FIXTURES[0][0], br, extra=("--tns",), tag="-tns", name=FIXTURES[0][1])
    except Exception as e:
        FAILS.append(f"{FIXTURES[0][1]}@{br} tns: {e}")
        print(f"  {FIXTURES[0][1]}  target {br} tns   *** {str(e)[:200]}")

# And the flag itself, off the file rather than off the console: what the header says about the
# prediction filter has to agree with what the encoder says it did. `--tns` is a request, not a
# command - a file where no frame can pay for its filter turns it back off - and the reader only
# gets the flag, so the two statements have to match. The repeat run is the byte-identity half: the
# same encoder with the feature off must produce the same file twice, which is what "old files decode
# as made" is resting on for a feature that has not shipped yet.
try:
    src = FIXTURES[0][0]
    out_off = run(os.path.join(".", "rsc3_encode.py"), lab(src), "-o", "_rt_tns_clear.rsc3",
                  "--bitrate", "24")
    out_on = run(os.path.join(".", "rsc3_encode.py"), lab(src), "-o", "_rt_tns_set.rsc3",
                 "--bitrate", "24", "--tns")
    run(os.path.join(".", "rsc3_encode.py"), lab(src), "-o", "_rt_tns_again.rsc3",
        "--bitrate", "24")
    h_on = st.unpack_header(open("_rt_tns_set.rsc3", "rb").read(64))
    h_off = st.unpack_header(open("_rt_tns_clear.rsc3", "rb").read(64))
    same_bytes = (open("_rt_tns_clear.rsc3", "rb").read() == open("_rt_tns_again.rsc3", "rb").read())
    says = "frequency-axis prediction on" in out_on
    flag_on = bool(h_on["flags"] & st.TNS_FLAG)
    if says == flag_on and not (h_off["flags"] & st.TNS_FLAG) and same_bytes:
        print(f"  {FIXTURES[0][1]}  prediction flag: encoder says {says}, header says {flag_on},"
              f" flag-clear run is flag-clear and byte-identical on repeat")
    else:
        FAILS.append(f"{FIXTURES[0][1]}@24 tns flag: encoder says {says}, header says {flag_on}, "
                     f"clear-flag={not (h_off['flags'] & st.TNS_FLAG)}, "
                     f"repeat identical={same_bytes}")
        print(f"  {FIXTURES[0][1]}  prediction flag   *** encoder={says} header={flag_on}")
except Exception as e:
    FAILS.append(f"{FIXTURES[0][1]}@24 tns flag: {e}")
    print(f"  {FIXTURES[0][1]}  prediction flag   *** {str(e)[:200]}")

for f in os.listdir(HERE):
    if f.startswith("_rt_"):
        os.remove(os.path.join(HERE, f))

print("\n" + (f"{len(FAILS)} FAILED\n" + "\n".join(FAILS) if FAILS else "round trip is clean"))
if SUBSTITUTE and not FAILS:
    print("  ...on a substitute fixture, not the lab's: this run is INCOMPLETE, not clean")
sys.exit(1 if (FAILS or SUBSTITUTE) else 0)
