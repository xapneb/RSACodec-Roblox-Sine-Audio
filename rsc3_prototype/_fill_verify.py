"""
Is the noise a listener hears, in the file that ships, below the mask?

Everything measured so far has been the encoder's own reconstruction, which is the right thing
to charge an ES number against and the wrong thing to trust about audibility. This goes through
the two CLIs: encode to a real .rsc3, read that file back the way a decoder would, and compare
what the decoder makes sound in against the ORIGINAL's masking threshold, bin by bin.

Three numbers, because this is a trade and each of them belongs to a different argument:

  rate     - kbit/s on disk, every field charged. The thing budgets never measured.
  ES       - gain-fitted error-signal on the decoded audio. Dips slightly, because noise in
             place of silence is still error power, and that dip is not the same as "worse".
  audibility - the share of filled bins that clear the mask, and the worst overshoot. The one
             that decides shipping: masked noise is free, unmasked noise is a wart.

It also catches the embarrassment case: a decoder filling bands the encoder left silent, or the
reverse, which would be a desync rather than a quality difference and would show up here as
noise where the audit expects none.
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

N2 = 4096
# 2 kHz is where the shape field's region starts now, so the groups that used to stop at 14 kHz were
# reporting on a region the shipped field barely touches and saying nothing about the one it paints
# most of its words in. The bottom group is kept because a filler that leaked below its own cutoff
# would have to be visible here.
GROUPS = ((0, 2e3), (2e3, 5e3), (5e3, 10e3), (10e3, 14e3), (14e3, 18e3), (18e3, 24e3))
# The arms are the four bit maps a file can actually carry, named for what the decoder hears. The
# shape field ships ON, so the flat word only exists in a file that asked for it by name: the
# "flat" arm has to say `--no-fill-shape`, and the arm called "shape" is the plain default encode.
# Written the other way round - `--fill-shape` as the special case - the two shape arms were the
# same file and this table was comparing an arm with itself.
ARMS = (("off", ["--no-fill"]), ("flat", ["--no-fill-shape"]),
        ("loud", ["--fill-mode", "mean"]), ("shape", []))


def read_wav(p):
    w = wave.open(p, "rb")
    sr = w.getframerate()
    raw = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64) / 32768.0
    w.close()
    return raw.reshape(-1, 2), sr


def decode_stream(path):
    """
    A decoder's eye view of the file: payloads, then b and the coefficients, frame by frame.
    Nothing here is allowed to know the allocation model, because that is the whole claim.

    Every channel is walked, not just the first. A stereo file with the mid/side flag stores the
    mask inside channel 0's payload and its coefficients are rotated, so reading one payload on its
    own desyncs the very first frame - it read the mask bits as mantissas and got an index past the
    end of a band - and even if it lined up, it would be grading the mid band against the left
    channel's mask, which is a different question from the one this file asks. Both payloads are
    read, the pair is unmixed with the mask out of the file, and channel 0 of that is the file's own
    left, which is what every quality number in this repo is measured on.
    """
    with open(path, "rb") as f:
        blob = f.read()
    h = st.unpack_header(blob)
    width = h["width"]
    if h["flags"] & st.PVQ_FLAG:
        raise SystemExit("this audit reads scalar mantissas; a pyramid file's bands come back "
                         "as pulses, which this loop does not unpack")
    nbands = st.band_grid(h["n2"] // 2, width)
    nfr = st.frame_count(h["n_samples"], h["n2"])
    blobs, off = [], h["body_off"]
    for L in h["lens"]:
        blobs.append(blob[off:off + L])
        off += L
    flags = h["flags"]
    fill = bool(flags & st.FILL_FLAG)
    shape = bool(flags & st.SHAPE_FLAG)
    fold = bool(flags & st.FOLD_FLAG)
    ms = bool(flags & st.MS_FLAG)
    # Every one of these comes off the header, the same way the shipping decoder takes it. Handing
    # read_frame the module's default shape span instead of the file's is a desync with no error
    # message: the words are still 6 bits, they just mean something else, and the audit would print
    # a noise floor no listener was ever handed.
    sblock = st.shape_block(flags)
    reg = st.shape_reg(h["sr"], h["n2"], width) if shape else None
    Xs, Bs, mask = [], [], None
    for ci, chan in enumerate(blobs):
        r = st.Reader(chan)
        this_ms = ms and ci == 0
        pe = np.zeros(nbands, np.int64)
        pb = np.zeros(nbands, np.int64)
        X, B, mk = [], [], []
        for f in range(nfr):
            if this_ms:
                mk.append(st.read_ms(r, nbands))
            if fill or shape:
                got = st.read_frame(r, pe, pb, width, fill=fill, shape=shape, reg=reg,
                                    sr=h["sr"], n2=h["n2"], sblock=sblock)
                if shape:
                    e, b, m, lv, wd = got
                else:
                    e, b, m, lv = got
                    wd = None
                X.append(st.reconstruct_bands(e, b, m, lv, f, width, shape=wd, fold=fold))
            else:
                e, b, m = st.read_frame(r, pe, pb, width)
                X.append(st.reconstruct_bands(e, b, m))
            B.append(b)
            pe, pb = e, b
        Xs.append(np.array(X))
        Bs.append(np.array(B))
        if this_ms:
            mask = np.array(mk, np.uint8)
    if ms:
        # Keep both views. Xs[0] after the unmix is the file's left, which is what a listener and
        # the density columns are about; Xmid is what the codec was actually asked to code, and the
        # only thing the dead-band map lines up with. The two are not interchangeable: a band can be
        # dead in mid and loud in left, and pairing one channel's map with the other's spectrum
        # reports real signal as noise out of a filler that never touched it.
        Xmid = Xs[0].copy()
        Xs[0], Xs[1] = st.ms_unrotate(Xs[0], Xs[1], mask, width)
    else:
        Xmid = Xs[0]
    return h, np.array(Xs[0]), np.array(Bs[0]), np.array(Xmid), mask


print(f"{'file':>10} {'target':>7} {'arm':>5} {'kbit/s':>8} {'ES':>7}   "
      f"{'bins over mask':>17} {'worst dB':>9}   "
      + "".join(f"{f'{a/1e3:.0f}-{b/1e3:.0f}k':>8}" for a, b in GROUPS))
for src in ("cam15.wav", "ij15.wav"):
    for target in (10.0, 128.0):
        for arm, extra in ARMS:
            tmp, wav = "_fv.rsc3", "_fv.wav"
            cmd = [PY, "-u", "-B", os.path.join(".", "rsc3_encode.py"),
                   os.path.join(LAB, src), "-o", tmp, "--bitrate", str(target), *extra]
            p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
            if p.returncode:
                print((p.stdout + p.stderr)[-1200:])
                sys.exit(1)
            subprocess.run([PY, "-u", "-B", os.path.join(".", "rsc3_decode.py"), tmp, "-o", wav],
                           cwd=HERE, capture_output=True, text=True, check=True)
            x, sr = read_wav(os.path.join(LAB, src))
            y, _ = read_wav(wav)
            size = os.path.getsize(tmp)
            h, Xleft, Ball, Xmid, mask = decode_stream(tmp)
            # The geometry comes from the file being audited, not from this script's idea of what
            # the codec's default is. Same lesson as the arms above, one layer down.
            W, n2 = h["width"], h["n2"]
            nfr = Xleft.shape[0]
            nc = n2 // 2
            nb = st.band_grid(nc, W)
            # The mask audit runs in the domain the file codes. With mid/side on, channel 0's payload
            # is the mid band and Ball is the mid band's map, so "this band is capped at what its own
            # quietest bin can hide" is a statement about mid. Rebuild the original's mid coefficients
            # the way the encoder had them - analyse both channels, go to amplitude, rotate with the
            # mask that is inside the file - and grade against that. Auditing the left spectrum
            # against mid's map is what made a file with the fill switched off report ten bands of
            # "noise" it never added: real side energy, sitting in bands mid had left empty.
            As = [r3.amplitude(r3.analyse(x[:, c], n2)[0], n2) for c in range(x.shape[1])]
            Am = st.ms_rotate(As[0], As[1], mask, W)[0] if mask is not None else As[0]
            # reconstruct_bands is already amplitude-domain, so the decoder's spectrum is just
            # these coefficients. No transform, so no chance of applying one twice, which is how
            # a 6 dB error hides in this part of the code. The band grid pads to a whole number
            # of bands, so the real coefficients are the first nc.
            A, Y = Am[:, :nc], Xmid[:, :nc]
            A3, Y3 = A.reshape(nfr, nb, W), Y.reshape(nfr, nb, W)
            thr = r3.threshold_dbfs(20 * np.log10(np.maximum(np.abs(A), 1e-30)), sr, nc,
                                    psycho=True).reshape(nfr, nb, W)
            dead = Ball == 0                      # bands the stream says decode to nothing
            lvl_y = 10 * np.log10(np.maximum((Y3 ** 2).mean(axis=2), 1e-300))
            exc = lvl_y[:, :, None] - thr
            made = dead & ((Y3 ** 2).mean(axis=2) > 1e-24)
            bad = made[:, :, None] & (exc > 0)
            lo, hi = 3 * n2, y.shape[0] - n2
            g = (float(np.dot(x[lo:hi, 0], y[lo:hi, 0]))
                 / max(float(np.dot(y[lo:hi, 0], y[lo:hi, 0])), 1e-300))
            es = 10 * np.log10(float(np.mean(x[lo:hi, 0] ** 2))
                               / max(float(np.mean((x[lo:hi, 0] - g * y[lo:hi, 0]) ** 2)), 1e-300))
            # The density columns are the listener's side of the house: what the unmixed left
            # plays in each region, mid/side having done its work.
            Yl3 = Xleft[:, :nc].reshape(nfr, nb, W)
            dens = [10 * np.log10(max(float((Yl3[:, ((np.arange(nc) * sr / n2 >= a)
                                                 & (np.arange(nc) * sr / n2 < b))
                                                .reshape(nb, W)] ** 2).mean()), 1e-300))
                    for a, b in GROUPS]
            # per channel, so it lines up with every other number in this repo. The file pays
            # for both channels; quoting the file rate here made a "10 kbit/s" run read 2x.
            # Bins, both sides, because that is what the header says the column is. A band the fill
            # touched has W bins sounding in it, and the ones over the mask are counted individually:
            # a band can be legal at its own cap and still have bins under it that the level clears.
            print(f"{src:>10} {target:7.1f} {arm:>5} "
                  f"{size * 8 / (x.shape[0] / sr) / 1000.0 / y.shape[1]:8.2f}"
                  f" {es:7.2f}   {int(bad.sum()):>8}/{int(made.sum()) * W:<8}"
                  f" {float(exc[bad].max()) if bad.any() else 0.0:9.1f}   "
                  + "".join(f"{d:8.1f}" for d in dens))
            for f in (tmp, wav):
                os.remove(f)
    print()
