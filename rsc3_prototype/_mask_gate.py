"""The two things that have to be true before any mask-shape number means anything.

The dials in `rsc3_codec.py` (`SLOPE_LEVEL_DB`, `SLOPE_CF_DB`, `PROBE_FLAT_DB`, `FORWARD_MASK_DB`
and its decay) are off by default, and every one of the numbers `_mask_shape.py` prints rests on
that. So this is the gate, and it asks two questions and refuses to report rather than guessing.

1. Does the encoder still write the same file? The answer comes from a second checkout and not from
   this one's opinion: `_trees.prev_tree` builds a before-tree at HEAD while the work is uncommitted
   and at HEAD~1 once it is in, and the payloads have to be equal byte for byte. Nothing is patched
   along the way, for the reason `_flagoff_gate.py` already states: a gate that rewrites the file
   under test in order to make itself pass is how byte identity stops meaning anything. The decode
   is run and not compared, which buys one thing only - that the tree shipping the file can read it.

2. Is the per-masker skirt pointed the right way? `mask_db_erb` writes its dial-on kernel as a
   tensor whose axes are (probe, masker), and a slope broadcast onto the wrong axis raises no
   exception: it moves the band threshold by 0.6 dB on `_soup15.wav` and 1.2 dB on `_cat15hf.wav` at
   the dial values this gate tries, which is small enough to be mistaken for tuning and exactly the
   amount a dial is supposed to be worth. So the check is a loop that has to name its axes to exist,
   and the gate reports how far the wrong broadcast would have moved, because a check that cannot
   disagree is not a check. It is invisible on the dial-off path, because with the dials at zero both
   orientations write the same constant.

Frames are chosen by loudness rather than by hand, and the reason is in the first run of this
instrument: `_soup15.wav` opens with two seconds of silence, on which both sides agree perfectly
that nothing is masked.

Usage:  python _mask_gate.py [SRC ...] [--ref REF] [--skip-bytes] [--loop-only]
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import librosa

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import rsc3_codec as r3
from _trees import prev_tree

N2 = 4096
SR = 48000
BUDGETS = (16, 64, 256, 1024, 4096)
DIALS = ("SLOPE_LEVEL_DB", "SLOPE_CF_DB", "PROBE_FLAT_DB", "FORWARD_MASK_DB", "FORWARD_DECAY_DB")
# One nonzero value for each dial, and both signs of the signed ones, so a wrong axis shows up as a
# wrong number somewhere even if a particular sign happens to cancel.
PROBES = (("level slope", "SLOPE_LEVEL_DB", (0.15, -0.15)),
          ("place slope", "SLOPE_CF_DB", (0.6, -0.6)),
          ("probe flatness", "PROBE_FLAT_DB", (2.0, -2.0)))
# How the shipped code spells each dial, so the loop's argument and the module's agree.
LOOP_KWARGS = {"SLOPE_LEVEL_DB": "s_level", "SLOPE_CF_DB": "s_cf", "PROBE_FLAT_DB": "s_flat"}


def set_all(dial):
    """Every dial, back to a known value. `set_all({})` is dial off."""
    for k in DIALS:
        setattr(r3, k, float(dial.get(k, 0.0)))


def payload(tree, wav, budget, extra=(), label="bin"):
    """One encode of `wav` in `tree` at a pinned budget, returned as the bytes it wrote."""
    tag = os.path.basename(os.path.dirname(tree)) or "cur"
    scratch = os.path.join(os.environ.get("TEMP", "/tmp"), "opencode")
    os.makedirs(scratch, exist_ok=True)
    stem = os.path.splitext(os.path.basename(wav))[0]
    out = os.path.join(scratch, f"_mg-{tag}-{stem}-{label}-{budget}.rsc3")
    dec = os.path.join(scratch, f"_mg-{tag}-{stem}-{label}-{budget}.wav")
    for cmd in ([sys.executable, "rsc3_encode.py", wav, "-o", out, "--budget", str(budget),
                 "--no-ms", *extra],
                [sys.executable, "rsc3_decode.py", out, "-o", dec]):
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=tree)
        if r.returncode:
            raise RuntimeError(f"{cmd[1]} in {tree}: {(r.stdout + r.stderr)[-300:]}")
    with open(out, "rb") as f:
        blob = f.read()
    for p in (out, dec):
        os.unlink(p)
    return blob


def skirt_by_hand(Xdb, sr, edges, zmid, s_level=0.0, s_cf=0.0, s_flat=0.0):
    """The band-domain mask as a definition: every band is a masker and a probe, and each dial
    belongs to whichever side of the pair its name says. There is no way to write this transposed by
    accident, which is why it is the reference and not the matrix. About a second for eight frames.

    The flatness dial is here for the same reason the slopes are. It is charged on the band being
    masked, and a masker-side version of it produces different numbers with no exception and no
    crash, so the loop has to index it with the probe's own subscript for the check to mean anything.

    The two slopes are taken from the masker by name rather than by position, and the kernel is the
    sum over maskers, so the arithmetic is the same four steps `mask_db_erb` documents. The 3 dB
    offsets are that function's own `tone_db` and `noise_db` defaults.
    """
    p = 10.0 ** (np.atleast_2d(Xdb) / 10.0)
    pw = np.add.reduceat(p, edges[:-1], axis=1)
    pwr_db = 10.0 * np.log10(np.maximum(pw, 1e-30))
    tau = np.zeros(pw.shape)
    for j in range(len(edges) - 1):
        win = p[:, edges[j]:edges[j + 1]]
        am = np.maximum(win.mean(axis=1), 1e-30)
        gm = np.log(np.maximum(win, (r3.MASK_TONE_FLOOR * am)[:, None])).mean(axis=1)
        tau[:, j] = 1.0 - np.exp(np.minimum(gm - np.log(am), 0.0))
    mk = pwr_db + 3.0 * tau - 3.0 * (1.0 - tau)
    exc = np.zeros_like(pw)
    for f in range(pw.shape[0]):
        for j in range(len(zmid)):                       # masker
            slope = 10.0 + s_level * (mk[f, j] - r3.SLOPE_LEVEL_REF_DB) / 10.0 \
                + s_cf * (zmid[j] - r3.SLOPE_CF_REF_ERB) / 10.0
            slope = max(slope, 0.0)                      # a negative skirt is a dial set backwards
            for i in range(len(zmid)):                   # probe
                if i == j:
                    continue                             # self is excluded
                att = 25.0 * (zmid[j] - zmid[i]) if zmid[j] > zmid[i] else slope * (zmid[i] - zmid[j])
                exc[f, i] += 10.0 ** (0.1 * mk[f, j] - 0.1 * att)
    exc_db = 10.0 * np.log10(np.maximum(exc, 1e-30)) + 10.0 * np.log10(0.15)
    exc_db = exc_db + s_flat * tau                       # the probe's own tonality, index i
    # The ladder that closes bands, mirrored rather than assumed. `ERB_OPEN_DB` is None today, so
    # this is a no-op; it is here so that if the cap is ever switched on, the gate fails on the cap
    # and not on what would otherwise look like a transposed axis.
    if r3.ERB_OPEN_DB is not None:
        exc_db = np.minimum(exc_db, pwr_db - r3.ERB_OPEN_DB)
    return exc_db


def bytes_identical(src):
    """The encoder-side claim, cell by cell, against a tree this run did not edit.

    Both mask domains are run. The shipping bin path is the one a file is made of and the one the
    temporal dial reaches, but three of the four dials can only be switched on the band-domain
    mask, so the off-state identity that matters for those lives in an `--erb-mask` file. The two
    arms are not interchangeable and this does not let them be: they write different files, and
    each is compared only against itself.
    """
    bad = 0
    cur = HERE
    prev = prev_tree(None)
    print(f"after-tree  {cur}\nbefore-tree {prev}")
    for name in src:
        wav = name if os.path.isabs(name) else os.path.join(HERE, name)
        if not os.path.exists(wav):
            print(f"  {name}: missing, so the byte gate cannot be settled here")
            bad += 1
            continue
        for extra, label, budgets in ((), "bin", BUDGETS), (("--erb-mask",), "erb", BUDGETS[-2:]):
            for b in budgets:
                now = payload(cur, wav, b, extra)
                was = payload(prev, wav, b, extra)
                same = now == was
                bad += (not same) * 1
                print(f"  {os.path.basename(name):<14} {label:<8} budget {b:>5}   "
                      f"{'identical' if same else f'DIFFERS  {len(was)} -> {len(now)} bytes'}",
                      flush=True)
    return bad


def loop_check(src):
    """The skirt, against a loop that cannot be transposed because it has to name its axes."""
    bad = 0
    print("\nthe per-masker skirt, against a loop that names its axes:")
    for name in src:
        path = name if os.path.isabs(name) else os.path.join(HERE, name)
        if not os.path.exists(path):
            print(f"  {name}: missing")
            bad += 1
            continue
        x, sr = librosa.load(path, sr=SR, mono=True)
        A = r3.amplitude(r3.analyse(np.ascontiguousarray(x, np.float64), N2)[0], N2)
        adb = 20.0 * np.log10(np.maximum(np.abs(A), 1e-30))
        nc = adb.shape[1]
        edges = r3._mask_band_edges(nc, sr)
        zmid = r3._erb_rate(nc, sr)[(edges[:-1] + edges[1:]) // 2]
        # The band-domain threshold is one value broadcast across the band, so reading a single
        # representative bin out of the bin array is not an approximation.
        rep = np.minimum(edges[:-1] + np.diff(edges) // 2, nc - 1)
        fr = sorted(int(i) for i in np.argsort(-adb.sum(axis=1))[:8])
        peak = float(np.max(adb[fr]))
        if peak < -60.0:
            print(f"  {os.path.basename(name):<14} REFUSED: the loudest frame peaks at "
                  f"{peak:.1f} dBFS, which is not signal")
            bad += 1
            continue
        print(f"  {os.path.basename(name):<14} frames {fr[0]}-{fr[-1]}   peak {peak:6.1f} dBFS   "
              f"{len(fr)} frames x {zmid.size} mask bands")
        for tag, key, vals in PROBES:
            for v in vals:
                set_all({key: v})
                # The shipping erb path also blends in the bin mask (MASK_HYBRID_BIN_DB); disable
                # that here so this compares the band kernel itself against the hand loop.
                fast = np.take(np.atleast_2d(
                    r3.threshold_dbfs(adb, sr, nc, psycho="erb", blend_bin_db=None))[fr],
                    rep, axis=1)
                slow = skirt_by_hand(adb[fr], sr, edges, zmid, **{LOOP_KWARGS[key]: v})
                set_all({})
                d = float(np.max(np.abs(fast - slow)))
                bad += (d > 1e-9) * 1
                # The slopes are what this is for: two axes, an antisymmetric distance, and a
                # broadcast that can only be right one way. The flatness dial agrees too, but it has
                # one axis, so what is verified here is that the shipped arithmetic is this
                # definition, not that a second axis was pointed correctly.
                print(f"      {tag:<15} {v:+.2f}   vectorized and loop agree to {d:.2e} dB   "
                      f"{'ok' if d <= 1e-9 else 'MISMATCH'}", flush=True)
        # The shipping erb threshold is the higher of the band mask and the shifted bin mask.
        # Check that composition directly, on every bin of these frames rather than one per band.
        set_all({})
        fast_hybrid = np.atleast_2d(r3.threshold_dbfs(adb[fr], sr, nc, psycho="erb"))
        band_only = np.atleast_2d(r3.mask_db_erb(adb[fr], sr, nc, blend_bin_db=None))
        bin_shift = np.atleast_2d(r3.mask_db(adb[fr], sr, nc)) + r3.MASK_HYBRID_BIN_DB
        d_hybrid = float(np.max(np.abs(fast_hybrid - np.maximum(band_only, bin_shift))))
        bad += (d_hybrid > 1e-9) * 1
        print(f"      hybrid max(band, bin+{r3.MASK_HYBRID_BIN_DB:.0f} dB) agrees to "
              f"{d_hybrid:.2e} dB   {'ok' if d_hybrid <= 1e-9 else 'MISMATCH'}", flush=True)
        # And the check has teeth: the wrong broadcast has to be distinguishable here or agreeing
        # with the loop is worth nothing, so a zero gap fails the gate rather than passing quietly.
        gap = orientation_gap(adb[fr], edges, zmid, s_level=0.15, s_cf=0.6)
        bad += (gap < 0.01) * 1
        print(f"      the wrong broadcast would have moved the threshold by {gap:.2f} dB on these "
              f"frames   {'the check bites' if gap >= 0.01 else 'THE CHECK IS VACUOUS'}", flush=True)
    return bad


def forward_holds_forward():
    """A causal check on the temporal hold, on a signal built to have a direction.

    The shipped `_forward_hold` is already a loop, so there is no axis here to transpose and an
    arithmetic twin would prove nothing. What could be silently wrong is the direction: a hold that
    reads backward lifts the frames *before* a loud one. So this builds what the shape says - one
    loud frame, silence around it, then silence after it - and asks where the lift landed. Silence
    before and lift after is what forward masking is; the answer flips for free if someone reads
    the frame axis the other way.
    """
    m = np.full((6, 8), -80.0)
    m[1] = -10.0                       # one loud frame, with history and an after
    lift = r3._forward_hold(m, 3.0, 1.0)
    before = float(lift[0].max())
    after = float(lift[2:].max())
    ok = before <= 1e-12 and after > 0.0
    # Note what this does *not* say: with the cap at 3 dB and the decay at 1 dB per hop, a loud
    # frame followed by material 70 dB quieter keeps the lift pinned at the cap for tens of hops,
    # because the decay is measured against the mask and not against the frame's own level. That is
    # why `FORWARD_MASK_DB` is a cap and not a shape, and it is the first thing a run with this dial
    # on has to answer for.
    return ok, before, after


def orientation_gap(Xdb, edges, zmid, s_level=0.0, s_cf=0.0):
    """How far apart the two broadcasts are on this signal, which is what gives the check teeth.

    Without this number the loop check is unfalsifiable: if the two orientations came out the same,
    agreeing with the loop would be worth nothing. This is the same kernel the codec writes, built
    twice, once with the slope on the masker axis and once on the probe axis, so it is the size of
    the mistake and not a restatement of the code.
    """
    p = 10.0 ** (np.atleast_2d(Xdb) / 10.0)
    pw = np.add.reduceat(p, edges[:-1], axis=1)
    pwr_db = 10.0 * np.log10(np.maximum(pw, 1e-30))
    tau = np.zeros(pw.shape)
    for j in range(len(edges) - 1):
        win = p[:, edges[j]:edges[j + 1]]
        am = np.maximum(win.mean(axis=1), 1e-30)
        gm = np.log(np.maximum(win, (r3.MASK_TONE_FLOOR * am)[:, None])).mean(axis=1)
        tau[:, j] = 1.0 - np.exp(np.minimum(gm - np.log(am), 0.0))
    mk = pwr_db + 3.0 * tau - 3.0 * (1.0 - tau)
    d = zmid[None, :] - zmid[:, None]
    s = np.maximum(10.0 + s_level * (mk - r3.SLOPE_LEVEL_REF_DB) / 10.0
                   + s_cf * (zmid - r3.SLOPE_CF_REF_ERB) / 10.0, 0.0)
    out = {}
    for axis, sl in (("masker", s[:, None, :]), ("probe", s[:, :, None])):
        att = np.where(d >= 0.0, 25.0 * d, (-d) * sl)
        W = 10.0 ** (-0.1 * att)
        W[:, np.arange(zmid.size), np.arange(zmid.size)] = 0.0
        exc = np.einsum("fm,fpm->fp", 10.0 ** (mk / 10.0), W)
        out[axis] = 10.0 * np.log10(np.maximum(exc, 1e-30)) + 10.0 * np.log10(0.15)
    return float(np.abs(out["masker"] - out["probe"]).max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="*", default=["_cat15hf.wav", "_soup15.wav"])
    ap.add_argument("--ref", default=None, help="which commit the before-tree is")
    ap.add_argument("--skip-bytes", action="store_true", help="the loop checks only")
    ap.add_argument("--loop-only", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    src = [s for s in a.src]
    if not src:
        src = [s for s in ("_cat15hf.wav", "_soup15.wav")
               if os.path.exists(os.path.join(HERE, s))]
        if not src:
            sys.exit("no fixture to measure: both default wavs are missing, and the byte gate "
                     "and the skirt check both need a file with signal in it")
    bad = 0 if (a.skip_bytes or a.loop_only) else bytes_identical(src)
    bad += loop_check(src)
    # The temporal dial gets a direction check and not an arithmetic twin: it is already a loop, so
    # the mistake it could hide is reading the frames backward, which no second loop would notice.
    ok, before, after = forward_holds_forward()
    bad += (not ok) * 1
    print(f"\nforward masking runs the right way through time:   "
          f"{'ok' if ok else 'WRONG DIRECTION'}   lift before the loud frame {before:.3f} dB,   "
          f"lift in the frames after it {after:.3f} dB")
    set_all({})
    print(f"\n{bad} cell(s) wrong")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
