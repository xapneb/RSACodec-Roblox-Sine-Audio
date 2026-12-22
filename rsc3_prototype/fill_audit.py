"""fill_audit.py - what the dead-band filler does, priced in the file's own currency.

Three arms run against the same allocation, so the only difference between them is how the dead
bands are covered, and how much that coverage costs:

  off      silence, which is what a hole sounds like
  flat     one level word per run of dead bands, no per-band detail
  shape    the per-block words on top. This is the shipped arm: the level is the band's own
           energy and no mask caps it.
  mean     one level word per run, levelled by the run's own energy
  capped   the retired law, where a dead band may only be filled to what the quietest bin in it
           hides. The codec has no ceiling any more, so this arm puts one back inside the audit to
           keep the trade measurable instead of remembered fondly.

Four numbers, because they belong to four different arguments:

  cost   the fill field's bits as a share of the file, and the rate that gives up for it
  cover  how many of the dead bands get anything at all, and how far below the source's own
         band energy that floor sits
  law    filled bins against the source's masking threshold, and the worst overshoot. The shipped
         filler has no ceiling, so this is no longer pass/fail - it is the size of the bet.
  ear    the excitation score of the decoded file against the source, beside the gain-fitted ES
         that used to be the only number in this report. ES cannot tell a filled hole from a hole,
         because uncorrelated energy adds power either way, so on this table ES is the control and
         EAR is the verdict. See rsc3_ear.py.

The levels it measures are the ones the reconstruction call was handed, so they are what a
decoder plays, not the encoder's opinion of them.
"""
import sys, os, io, re, wave, contextlib, runpy, argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import librosa
import rsc3_codec as r3
import rsc3_stream as st
import rsc3_ear

N2 = 4096
HOP = N2 // 2
EPS = 0.5                      # dB, the tolerance the level word's own grid leaves
SILENT_BIN_DB = -80.0          # a bin this quiet is not carrying signal, whatever the word plays



def capture(src, rate, width, extra, sr=48000, stream="", decoded=""):
    """Encode for real, decode what it wrote, and keep what the reconstruction was handed.

    `capped` is the one arm the encoder cannot produce: the ceiling came out of the codec, so the
    level function is put back for the run and taken off again in the `finally`. A patch in an
    audit tool rather than a flag, which is the point - nothing in the shipped path can reach it.
    """
    rec = {"frames": [], "caps": None, "bits": None}
    saved = {}
    capped = "--capped-patch" in extra
    extra = [e for e in extra if e != "--capped-patch"]

    def level(A3, W=None):
        lvl = saved["level"](A3, W=W)
        if capped:
            A3 = np.asarray(A3, np.float64)
            nfr, nb, w = A3.shape
            A_db = 20.0 * np.log10(np.maximum(np.abs(A3.reshape(nfr, nb * w)), 1e-30))
            thr = r3.threshold_dbfs(A_db, sr, nb * w, psycho=True).reshape(nfr, nb, w)
            lvl = np.minimum(lvl, np.maximum(np.min(thr, axis=-1), st.FILL_FLOOR))
        return lvl

    def words_all(cap_all, b_all, mode="safe"):
        rec["caps"] = np.asarray(cap_all, np.float64)
        rec["bits"] = np.asarray(b_all, np.int64)
        return saved["words"](cap_all, b_all, mode)

    def rec_band(E, b, mant, levels=None, frame=0, width=16, shape=None, pulses=None):
        if np.ndim(E) == 1:
            rec["frames"].append((int(frame), np.asarray(b, np.int64), levels, int(width), shape))
        return saved["rec"](E, b, mant, levels, frame, width, shape=shape, pulses=pulses)

    saved["words"] = st.run_fill_words_all
    saved["rec"] = st.reconstruct_bands
    saved["level"] = st.band_fill_level
    st.run_fill_words_all = words_all
    st.reconstruct_bands = rec_band
    st.band_fill_level = level
    buf = io.StringIO()
    sys.argv = ["rsc3_encode.py", src, "-o", stream, "--bitrate", str(rate),
                "--band-width", str(width), "--pvq", "--ms"] + list(extra)
    try:
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            runpy.run_path(os.path.join(HERE, "rsc3_encode.py"), run_name="__main__")
    finally:
        st.run_fill_words_all = saved["words"]
        st.reconstruct_bands = saved["rec"]
        st.band_fill_level = saved["level"]
    # Decoded after the recorder comes off, or it catches the decoder's own frames too and every
    # count in measure() is double.
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        sys.argv = ["rsc3_decode.py", stream, "-o", decoded]
        runpy.run_path(os.path.join(HERE, "rsc3_decode.py"), run_name="__main__")
    text = buf.getvalue()

    def grab(pat, cast=float, default=0.0):
        m = re.search(pat, text)
        return cast(m.group(1)) if m else default

    return rec, dict(kbps=grab(r"([\d.]+) kbit/s per channel"), es=grab(r"ES ([\d.]+) dB"),
                     budget=grab(r"budget (\d+) b/f", int),
                     side=grab(r"side info is (\d+)%", int))


def nfr_total(rec):
    return max(len(rec["frames"]), 1)


def measure(rec, x, sr, width):
    """Fill coverage, the hole it leaves, and its legality, on the recorded frames."""
    nfr = len(rec["frames"])
    if nfr == 0:
        return None
    width = rec["frames"][0][3]
    nb = (N2 // 2) // width
    bits = np.array([f[1] for f in rec["frames"]], np.int64)
    # Amplitude domain, the way the encoder has it. `analyse` returns coefficients on the raw
    # transform scale and `amplitude` rescales them by 4/N, which is 60.2 dB, so leaving this on the
    # raw coefficients asks `threshold_dbfs` a dBFS question in a domain 60 dB hot: every threshold
    # comes out 60 dB above the one the allocator actually obeyed. That does not read as a wrong
    # number, it reads as a clean one - a fill word sits in the -120..0 dBFS range, so an overshoot
    # under 60 dB cannot register at all, and the arms this audit exists to clear come out at
    # "0 bins over, worst +0.0 dB" while the mean arm, whose overshoot runs past 80 dB, still shows.
    # The hole column was inflated by the same 60 dB: it subtracts a nominal level from this A.
    A = r3.amplitude(r3.analyse(x, N2)[0], N2)[:nfr]
    thr = r3.threshold_dbfs(20.0 * np.log10(np.maximum(np.abs(A), 1e-30)), sr, N2 // 2,
                            psycho=True)[:nfr]
    A3 = A.reshape(nfr, nb, width)
    out = dict(dead=0, runs=0, codes=0, lit_bands=0, filled=0, over=0, worst=0.0,
               over_silent=0, over_live=0, worst_silent=0.0, worst_live=0.0,
               hole=0.0, hole_n=0, shape_bands=0, fill_bits=0)
    for f in range(nfr):
        b = bits[f]
        runs = st.dead_runs(b)
        out["runs"] += len(runs)
        out["dead"] += int((b <= 0).sum())
        lit = sum(1 for c, _ in (rec["frames"][f][2] or []) if int(c))
        out["codes"] += lit
        if rec["frames"][f][4] is not None:
            sh = np.asarray(rec["frames"][f][4], np.int64)
            out["shape_bands"] += int((sh > 0).sum())
            out["fill_bits"] += st.FILL_BITS * int((sh > 0).sum()) + 1
        lv = np.full(nb, np.nan)
        if rec["frames"][f][2]:
            st._write_run_levels(lv, runs, rec["frames"][f][2])
        if rec["frames"][f][4] is not None:
            st._write_shape_levels(lv, rec["frames"][f][4])
        on = ~np.isnan(lv)
        if not on.any():
            continue
        out["lit_bands"] += int(on.sum())
        ob = np.repeat(on, width)
        lvl = np.repeat(np.where(on, lv, -200.0), width)
        out["filled"] += int(ob.sum())
        # Split the violation by whether the bin was carrying anything. An over on a bin whose own
        # level is silence is not "the fill beat the mask", it is the fill floor playing where the
        # source has nothing, which is the same defect as a tone in a quiet lead-in and is fixed by
        # refusing the word, not by capping it.
        sel = np.flatnonzero(ob)
        own = 10.0 * np.log10(np.maximum(A3[f].ravel()[sel] ** 2, 1e-300))
        bad = lvl[ob] > thr[f][ob] + EPS
        quiet = bad & (own <= SILENT_BIN_DB)
        out["over"] += int(bad.sum())
        out["over_silent"] += int(quiet.sum())
        out["over_live"] += int((bad & ~quiet).sum())
        if bad.any():
            out["worst"] = max(out["worst"], float((lvl[ob] - thr[f][ob]).max()))
            if quiet.any():
                out["worst_silent"] = max(out["worst_silent"],
                                          float((lvl[ob][quiet] - thr[f][ob][quiet]).max()))
            if (bad & ~quiet).any():
                w = lvl[ob][bad & ~quiet] - thr[f][ob][bad & ~quiet]
                out["worst_live"] = max(out["worst_live"], float(w.max()))
        # what sits in the band, and what the floor replaces it with
        src_db = 10.0 * np.log10(np.maximum((A3[f] ** 2).sum(axis=-1), 1e-12))
        play_db = 10.0 * np.log10(np.maximum(10.0 ** (np.nan_to_num(lv, neginf=-200.0) * 0.1)
                                             * width, 1e-12))
        m = (b <= 0) & (src_db > -80.0) & (lv > -100.0)
        out["hole"] += float((src_db[m] - play_db[m]).sum())
        out["hole_n"] += int(m.sum())
    return out


def one(path_mono, rate, arm, width, sr):
    x, _ = librosa.load(path_mono, sr=sr, mono=False)
    x = np.asarray(x, np.float64)
    if x.ndim == 1:
        x = x[None]
    ch = x[0]
    import tempfile
    fd, wav = tempfile.mkstemp(prefix="fill_audit_", suffix=".wav")
    os.close(fd)
    fd, stream = tempfile.mkstemp(prefix="fill_audit_", suffix=".rsc3")
    os.close(fd)
    fd, dec = tempfile.mkstemp(prefix="fill_audit_", suffix=".wav")
    os.close(fd)
    with wave.open(wav, "wb") as wv:
        wv.setnchannels(1)
        wv.setsampwidth(2)
        wv.setframerate(sr)
        wv.writeframes(np.clip(np.round(ch * 32767.0), -32768, 32767).astype("<i2").tobytes())
    extra = {"off": ["--no-fill"],
             "flat": ["--fill", "--fill-mode", "safe", "--no-fill-shape"],
             "mean": ["--fill", "--fill-mode", "mean", "--no-fill-shape"],
             "shape": ["--fill", "--fill-mode", "safe", "--fill-shape"],
             "capped": ["--fill", "--fill-mode", "safe", "--fill-shape",
                        "--capped-patch"]}[arm]
    rec, got = capture(wav, rate, width, extra, sr, stream, dec)
    m = measure(rec, ch, sr, width)
    y = rsc3_ear.read_wav(dec)[0]
    for gone in (wav, stream, dec):
        os.unlink(gone)
    if m is None:
        return None
    got["ear"] = rsc3_ear.score(ch, y, sr)["ear"]
    # The fill field's own share: the run words' bits are 1 + 8 per run whenever the run is lit.
    run_bits = 0
    for f, (fr, b, lvs, w, sh) in enumerate(rec["frames"]):
        runs = st.dead_runs(b)
        if not runs:
            run_bits += 1
        elif lvs and any(int(c) for c, _ in lvs):
            run_bits += 1 + 8 * len(runs)
    m["fill_bits"] += run_bits
    m["bits"] = got["kbps"] * 1000.0 * HOP * nfr_total(rec) / float(sr)
    m["cover_silent"] = 100.0 * m["over_silent"] / max(m["over"], 1)
    return dict(got, **m)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src")
    ap.add_argument("--sr", type=int, default=48000)
    ap.add_argument("--rates", default="12,24,64")
    ap.add_argument("--band-width", dest="width", type=int, default=32)
    ap.add_argument("--arms", default="off,flat,shape")
    a = ap.parse_args()
    print("src %s   band width %d   one channel" % (a.src, a.width))
    for rate in [int(v) for v in a.rates.split(",")]:
        for arm in a.arms.split(","):
            d = one(a.src, rate, arm, a.width, a.sr)
            if d is None:
                continue
            cover = 100.0 * d["lit_bands"] / max(d["dead"], 1)
            print("  %4dk %-6s %6.2f kbit/s  EAR %5.2f  ES %5.2f  dead %6d  lit %5.1f%%  "
                  "over %4.2f%%  worst %+5.1f dB  hole %+5.1f dB  fill %4.1f%%  "
                  "| worst: silence %+5.1f / signal %+5.1f  share-silent %3.0f%%"
                  % (rate, arm, d["kbps"], d["ear"], d["es"], d["dead"], cover,
                     100.0 * d["over"] / max(d["filled"], 1), d["worst"],
                     d["hole"] / max(d["hole_n"], 1), 100.0 * d["fill_bits"] / max(d["bits"], 1),
                     d["worst_silent"], d["worst_live"], d["cover_silent"]))
