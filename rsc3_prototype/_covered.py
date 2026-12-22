"""Are the outbid bands actually covered?

The census says most dead signal bands lost the auction rather than being closed by the mask, and that
covering them is what the fill field buys. That is the whole answer only if the decoder really puts
something back: a band that is dead, unmasked, and unfilled is a hole, not a trade. So this takes the
same set of bands and measures the band power that comes out of the decoder, on three arms - fill and
shape, the flat fill alone, and nothing at all - so the claim is checked against the file.

It is a comparison of energy, not of content. A filled band is noise at the band's own level, so a
level that comes back right is the field doing its job and is not evidence that the source's content
survived.

Two things had to be pinned, and both are easy to get wrong in a way that silently measures something
else. The arms must be asked for one frame *budget*, not one kbit/s: a rate search spends what it must
to hit the rate, and fill is not free, so two arms at the same target rate land on different planes.
And the width must be pinned next to it, because `auto_width` reads the bits per frame it is handed and
a run given only a plane budget is handed a number small enough to choose 64-bin bands. Then the band
depths are read off the writer's own calls, encode side only, so this prices the allocation the census
diagnosed instead of re-solving it.

Usage:  python _covered.py SRC [--bitrate 24] [--above -80]
"""
import argparse
import contextlib
import io
import os
import re
import runpy
import sys
import tempfile
import wave

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import librosa

import rsc3_codec as r3
import rsc3_stream as st

N2 = 4096


def write_wav(path, x, sr=48000):
    with wave.open(path, "wb") as wv:
        wv.setnchannels(1)
        wv.setsampwidth(2)
        wv.setframerate(sr)
        wv.writeframes(np.clip(np.round(x * 32767.0), -32768, 32767).astype("<i2").tobytes())


def read_wav(path):
    with wave.open(path, "rb") as wf:
        x = np.frombuffer(wf.readframes(wf.getnframes()), np.int16).astype(np.float64) / 32768.0
        sr = wf.getframerate()
    return np.ascontiguousarray(x[:, 0] if x.ndim > 1 else x), sr


def encode_one(src, sr, extra, bit, budget=None, width=None):
    """One shipped encode, keeping the writer's depths, the geometry, and the decoded samples.

    A `--budget` is passed whenever the caller has one: the rate search spends what it must to hit a
    bitrate, and fill is not free, so two arms asked to hit the same kbit/s get different frame
    budgets. Asking them for the same budget is what makes their decoders comparable.

    The same goes for `--band-width`, and for a reason that is easy to miss: `auto_width` reads the
    bits per frame it is handed, which is the target rate when a run is asked for a bitrate and the
    plane budget when it is asked for a budget, and it goes 64-wide below 853 b/f. `--budget 228`
    alone therefore writes 64-bin bands where the same encode asked for 24 kbit/s wrote 32, so
    pinning the budget without pinning the width quietly moves the bands whose depths this file is
    comparing.
    """
    fd, wav = tempfile.mkstemp(prefix="cov_", suffix=".wav")
    os.close(fd)
    fd, stream = tempfile.mkstemp(prefix="cov_", suffix=".rsc3")
    os.close(fd)
    fd, dec = tempfile.mkstemp(prefix="cov_", suffix=".wav")
    os.close(fd)
    write_wav(wav, src, sr)
    wrote = {}
    geo = []
    stage = ["encode"]
    saved = st.reconstruct_bands

    def rec_band(E, b, mant, levels=None, frame=0, width=16, shape=None, pulses=None):
        # The writer's own depths, and only the writer's: the decoder runs this same function, and its
        # idea of a band's depth is not what the allocation decided.
        if stage[0] == "encode":
            wrote[int(frame)] = np.asarray(b, np.int64).ravel()
            geo.append(int(width))
        return saved(E, b, mant, levels, frame, width=width, shape=shape, pulses=pulses)

    st.reconstruct_bands = rec_band
    buf = io.StringIO()
    err = io.StringIO()
    try:
        sys.argv = ["rsc3_encode.py", wav, "-o", stream, "--no-ms"] + list(extra)
        sys.argv += (["--budget", str(int(budget))] if budget is not None
                     else ["--bitrate", str(bit)])
        if width is not None:
            sys.argv += ["--band-width", str(width)]
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(err):
            runpy.run_path(os.path.join(HERE, "rsc3_encode.py"), run_name="__main__")
        stage[0] = "decode"
        sys.argv = ["rsc3_decode.py", stream, "-o", dec]
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
            runpy.run_path(os.path.join(HERE, "rsc3_decode.py"), run_name="__main__")
        y, _ = read_wav(dec)
    except SystemExit as exited:
        # An argparse error inside the run exits with a code and nothing else, and this file's whole
        # job is running the shipped CLI, so the reason goes on the console rather than vanishing.
        raise SystemExit(f"the encoder or decoder exited with {exited.code} while asked for "
                         f"{extra or 'defaults'}: {err.getvalue().strip()[-260:] or 'no message'}")
    finally:
        st.reconstruct_bands = saved
        for tmp in (wav, stream, dec):
            os.unlink(tmp)
    got = re.search(r"budget (\d+(?:\.\d+)?) b/f", buf.getvalue())
    if got is None:
        raise SystemExit("the encoder printed no frame budget")
    nfr = max(k for k in wrote) + 1
    if len([k for k in wrote if isinstance(k, int)]) != nfr:
        raise SystemExit("band depths came back for fewer frames than the encoder wrote")
    # The width on the encode side is the geometry this probe prices, and it is read off the writer's
    # own call rather than assumed. What the decoder passes back is deliberately not compared: with
    # no fill, no shape and no pyramid, the decode path calls reconstruct_bands without it, because
    # read_frame already took the frame apart, so a 16 there is a default in a call that has no use
    # for the argument, not a disagreement about the file.
    enc_w = sorted(set(geo))
    if len(enc_w) != 1:
        raise SystemExit(f"the encoder wrote this arm on more than one band grid, {enc_w}, so there "
                         f"is no single geometry to price")
    return np.stack([wrote[k] for k in range(nfr)]), enc_w[0], float(got.group(1)), y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--bitrate", type=int, default=24)
    ap.add_argument("--above", type=float, default=-80.0)
    a = ap.parse_args()
    src = a.src if os.path.isabs(a.src) else os.path.join(HERE, a.src)
    ch, sr = librosa.load(src, sr=48000, mono=True)
    ch = np.ascontiguousarray(np.asarray(ch, np.float64))

    # One run at the requested rate to learn the frame budget and the width, then every arm pinned to
    # both. The rate search would otherwise spend a different number of planes per arm, because fill
    # is charged inside the budget it competes for, and two decoders on different allocations say
    # nothing about fill.
    _b, width, budget, _y = encode_one(ch, sr, [], a.bitrate)
    arms = [("the shipped fill and shape", []),
            ("the flat fill", ["--no-fill-shape"]),
            ("nothing in the dead bands", ["--no-fill"])]
    ys = {}
    bits = None
    for name, extra in arms:
        b, w, bud, y = encode_one(ch, sr, extra, None, budget, width)
        if bits is None:
            bits = b
        elif not np.array_equal(b, bits):
            n = int((b != bits).sum())
            f = int(np.nonzero((b != bits).any(axis=1))[0][0])
            k = np.nonzero(b[f] != bits[f])[0]
            raise SystemExit(f"the arm {name!r} allocated differently from the shipped arm at the "
                             f"same budget and width: {n} band-frames, first in frame {f}, bands "
                             f"{list(map(int, k[:6]))} gave {list(map(int, b[f][k[:6]]))} against "
                             f"{list(map(int, bits[f][k[:6]]))}")
        if w != width or bud != budget:
            raise SystemExit(f"the arm {name!r} was not written on {width}-bin bands at budget "
                             f"{budget}: it says {w}-bin and {bud}")
        ys[name] = y
    if len(ys) != len(arms):
        raise SystemExit("an arm was skipped")

    nfr, nc = r3.amplitude(r3.analyse(ch, N2)[0], N2).shape
    nb = bits.shape[1]
    if width * nb != nc:
        raise SystemExit("the recorded geometry does not tile the coefficients")
    A = r3.amplitude(r3.analyse(ch, N2)[0], N2)[:nfr]
    A_db = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
    thr = r3.threshold_dbfs(A_db, sr, nc, psycho=True)[:nfr].reshape(nfr, nb, width)
    A3 = A_db.reshape(nfr, nb, width)
    lvl = A3.max(axis=2)
    # The same population the census called "for sale, lost the auction".
    outbid = (bits <= 0) & (lvl > a.above) & (A3 > thr).any(axis=2)

    def power(x):
        return 10.0 * np.log10(np.maximum((r3.amplitude(r3.analyse(x, N2)[0], N2)
                                           [:nfr].reshape(nfr, nb, width) ** 2).sum(axis=2), 1e-30))

    p_src = power(ch)
    print(f"{os.path.basename(src)}  {budget:.0f} b/f pinned  {width}-bin bands  "
          f"{int(outbid.sum())} band-frames that were for sale and lost the auction  "
          f"one allocation, three fields")
    gaps = {}
    for name, _extra in arms:
        s = np.sort((p_src - power(ys[name]))[outbid])
        gaps[name] = s
        print(f"  {name:26s} quieter than the source by  median "
              f"{float(np.median(s)):6.1f} dB   p10 {float(np.percentile(s, 10)):6.1f}"
              f"   p90 {float(np.percentile(s, 90)):6.1f}   "
              f"more than 60 dB down {float((s > 60).mean()) * 100:5.1f}%")
    quiet = gaps["nothing in the dead bands"]
    shipped = gaps["the shipped fill and shape"]
    print(f"  the fields buy {float(np.median(quiet) - np.median(shipped)):.1f} dB on the median "
          f"outbid band, and pull {(float((quiet > 60).mean()) - float((shipped > 60).mean())) * 100:.0f}"
          f" points of them back above the 60 dB line")
    print("  this is band energy, not content: a filled band is noise at its own level, so coming "
          "back\n  at the right level is the field doing its job and not a claim that the source's "
          "content\n  survived. The listening test owns that question.")


if __name__ == "__main__":
    main()
