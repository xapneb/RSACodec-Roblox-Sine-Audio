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
     number that goes in the README, and it means nothing until the other side proves it.

Both a comfortable and a desperate bitrate run here, because the desperate one is where the
grammar is most stressed and where a wrong field width survives longest.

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

FAILS = []


def run(*a):
    p = subprocess.run([PY, "-u", "-B", *a], cwd=HERE, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError((p.stdout + p.stderr)[-2000:])
    return p.stdout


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


def one(src, kbps, n2=4096, extra=(), mode="safe", tag=""):
    tmp = f"_rt_{kbps}{tag}.rsc3"
    wav = f"_rt_{kbps}{tag}.wav"
    out = run(os.path.join(".", "rsc3_encode.py"), os.path.join(LAB, src), "-o", tmp,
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
    x, sr = read_wav(os.path.join(LAB, src))
    y, _ = read_wav(wav)
    n = min(len(x), len(y))
    dec_es = es(y[:n], x[:n], n2, sr)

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
    pvq = bool(flags & st.PVQ_FLAG)
    # The shape width is a header field. Rebuilding the file at the function default
    # while the CLI wrote a different width makes a correct decoder look broken.
    sblock = st.shape_block(flags)
    cap = 0
    if "--pvq-cap" in extra:
        cap = int(extra[extra.index("--pvq-cap") + 1])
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
    # Likewise the shape word's span: header bits, not the module's default. A test that left it at
    # the default read a wide word with the narrow codebook, which is a desync, not a round trip.
    sblock = st.shape_block(flags)
    nch_x = x.shape[1]
    As = [r3.amplitude(r3.analyse(x[:, c], n2)[0], n2) for c in range(nch_x)]
    ms = bool(flags & st.MS_FLAG)
    mask = None
    if ms:
        if nch_x != 2:
            FAILS.append(f"{src}@{kbps}: mid/side flag on {nch_x} channels")
        else:
            mask = enc.ms_mask(As[0], As[1], width)
            if not np.any(mask):
                FAILS.append(f"{src}@{kbps}: mid/side flag set with an empty mask")
                mask = None
            else:
                As[0], As[1] = st.ms_rotate(As[0], As[1], mask, width)
    recons, decs = [], []
    got_mask = None
    for c in range(nch_x):
        p, rc = enc.encode_channel(As[c], sr, budget, psycho=True, fill=fill, mode=mode,
                                   shape=shape, pvq=pvq, pvq_cap=cap, sblock=sblock,
                                   ms=(mask if ms and c == 0 else None))
        if ms and c == 0:
            X, got_mask = dec.decode_channel(p, As[c].shape[0], n2, width, fill=fill,
                                             shape=shape, sr=sr, pvq=pvq, ms=True, sblock=sblock)
        else:
            X = dec.decode_channel(p, As[c].shape[0], n2, width, fill=fill, shape=shape,
                                   sr=sr, pvq=pvq, sblock=sblock)
        recons.append(rc)
        decs.append(X)
    if mask is not None and got_mask is not None:
        if got_mask.shape != mask.shape or not np.array_equal(got_mask, mask):
            FAILS.append(f"{src}@{kbps}: mid/side mask did not survive the payload")
        recons[0], recons[1] = st.ms_unrotate(recons[0], recons[1], mask, width)
        decs[0], decs[1] = st.ms_unrotate(decs[0], decs[1], got_mask, width)
    enc_stack, q_stack = [], []
    for c in range(nch_x):
        y_enc = r3.synthesise(recons[c] * (n2 / 4.0), n2, n_samp)
        y_dec = r3.synthesise(decs[c] * (n2 / 4.0), n2, n_samp)
        if float(np.abs(y_enc - y_dec).max()) != 0.0:
            FAILS.append(f"{src}@{kbps} ch{c}: decoded coefficients differ by "
                         f"{float(np.abs(y_enc - y_dec).max()):.3e}")
        # The file is the reconstruction times the playback gain, then rounded. The gain is
        # 1 unless the synthesis crossed the ceiling, and the wav has to follow it or a hot
        # file looks like a broken decoder.
        q = np.clip(np.round(y_enc * gain * 32767.0), -32768.0, 32767.0) / 32768.0
        if not np.array_equal(np.round(y[:n_samp, c] * 32768.0), np.round(q * 32768.0)):
            FAILS.append(f"{src}@{kbps} ch{c}: wav is not the rounded reconstruction")
        enc_stack.append(y_enc)
        q_stack.append(q)
    # the rounding shift, measured the same pooled way the CLI reports ES. Per-channel numbers
    # are not a bound: two channels can move in opposite directions and pool larger.
    enc_es_mine = es(np.stack(enc_stack, axis=1), x, n2, sr)
    rounded_es = es(np.stack(q_stack, axis=1), x, n2, sr)
    shift = rounded_es - enc_es_mine
    print(f"  {src}  target {kbps} kbit/s{'  ' + tag if tag else ''}   budget {budget} b/f"
          f"   encoded {enc_kbps:6.2f} kbit/s"
          f"   encoder ES {enc_es:5.2f} dB   decoder ES {dec_es:5.2f} dB")
    print(f"     int16 quantisation alone costs {shift:+.3f} dB of that")
    # The decoded file and the rounded reconstruction must be the same sound, to the last bit.
    # This is what "the decoder works" means; ES is only a description of it.
    if abs(dec_es - rounded_es) > 1e-6:
        FAILS.append(f"{src}@{kbps}: decoder ES {dec_es:.4f} disagrees with the rounded "
                     f"reconstruction {rounded_es:.4f}")
    # The encoder's own printed number is displayed to 0.01 dB, so it can only be checked to
    # 0.01 dB. Asking a 2-decimal report to match a full-precision measurement exactly is how
    # a test ends up with a fudge factor instead of a claim.
    if abs(enc_es - enc_es_mine) > 0.011:
        FAILS.append(f"{src}@{kbps}: encoder printed ES {enc_es} but its own signal says "
                     f"{enc_es_mine:.4f}")
    if len(y) < len(x) - n2:
        FAILS.append(f"{src}@{kbps}: decoded {len(y)} < input {len(x)}")
    if float(np.sqrt(np.mean(y[-6 * n2:] ** 2))) < 1e-9:
        FAILS.append(f"{src}@{kbps}: decoded output is all zeros")
    return enc_es


print("rsc3 encode -> decode through the files on disk")
# The lab holds no audio in git - *.wav is ignored on purpose - so the 15 s fixtures this test
# runs on are cut from the long files on demand. A fresh clone gets the same test for free;
# without this it fails on a missing file that was never meant to be committed.
for stem in ("cam", "ij"):
    src15 = os.path.join(LAB, stem + "15.wav")
    if os.path.exists(src15):
        continue
    long = os.path.join(LAB, stem + ".wav")
    if not os.path.exists(long):
        raise FileNotFoundError(f"neither {stem}15.wav nor {stem}.wav exists in {LAB}")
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
for src, br in (("cam15.wav", 128), ("cam15.wav", 10), ("ij15.wav", 128), ("ij15.wav", 10)):
    try:
        one(src, br)
    except Exception as e:  # a crash is a failure, not a skip
        FAILS.append(f"{src}@{br}: {e}")
        print(f"  {src}  target {br}   *** {str(e)[:200]}")
# The loud fill levels each run by its own energy and sends no slope, so it writes different
# words than the default and shares nothing but the field widths. It gets its own round trip for
# that reason: a bug in how the two modes get written would otherwise only show up as audio.
try:
    one("cam15.wav", 10, extra=("--fill-mode", "mean"), mode="mean", tag="-loudfill")
except Exception as e:
    FAILS.append(f"cam15.wav@10 loudfill: {e}")
    print(f"  cam15.wav  target 10 loudfill   *** {str(e)[:200]}")
# The shape field is a bit map with a header flag of its own, and its decode path runs through
# read_shape, which nothing else touches. It ships ON by default now, which is why the case that
# used to test it stopped being evidence: `--fill-shape` printed the same budget and the same ES as
# the plain case, because it was asking for what auto already does. One arm was being measured twice
# and the other was not being measured at all, so this asks for the flag CLEAR - the shape decode
# path a default file never walks, and the one an older file carries. Same for the fill itself: a
# file with FILL_FLAG clear writes no fill words, which is a different frame grammar, not a quieter
# version of the same one.
for src, br in (("cam15.wav", 10), ("ij15.wav", 10)):
    try:
        one(src, br, extra=("--no-fill-shape",), tag="-noshape")
    except Exception as e:
        FAILS.append(f"{src}@{br} noshape: {e}")
        print(f"  {src}  target {br} noshape   *** {str(e)[:200]}")
try:
    one("cam15.wav", 10, extra=("--no-fill",), tag="-nofill")
except Exception as e:
    FAILS.append(f"cam15.wav@10 nofill: {e}")
    print(f"  cam15.wav  target 10 nofill   *** {str(e)[:200]}")
# The flag-clear path has to keep reconstructing with no mask in the payload. Default
# stereo encodes set the flag, so this one asks for the old channels explicitly.
try:
    one("cam15.wav", 128, extra=("--no-ms",), tag="-noms")
except Exception as e:
    FAILS.append(f"cam15.wav@128 noms: {e}")
    print(f"  cam15.wav  target 128 noms   *** {str(e)[:200]}")
# Both the band width and the shape word's span became per-file geometry in the header, and every
# case above only ever exercises whatever auto() happened to pick for these two rates. A width
# read from the header with the wrong codebook desyncs the frame, so each of the documented A/B
# settings - the pre-64-bin 16-bin band and the pre-wide 2-band shape word - gets its own trip
# through the two CLIs, because those are the files someone will actually compare by ear.
for extra, tag in ((("--band-width", "16"), "-w16"), (("--shape-block", "2"), "-blk2")):
    try:
        one("cam15.wav", 10, extra=extra, tag=tag)
    except Exception as e:
        FAILS.append(f"cam15.wav@10 {tag}: {e}")
        print(f"  cam15.wav  target 10 {tag}   *** {str(e)[:200]}")

for f in os.listdir(HERE):
    if f.startswith("_rt_"):
        os.remove(os.path.join(HERE, f))

print("\n" + (f"{len(FAILS)} FAILED\n" + "\n".join(FAILS) if FAILS else "round trip is clean"))
sys.exit(1 if FAILS else 0)
