"""
_pack_old.py - the six reference files from before PVQ_COMPACT_FLAG, pinned, still reproducible.

`perf_manifest.json` tracks whatever the default bit map is now, so it cannot be the proof that the
*older* pyramid field still works: after the compact field became the default the manifest moved
with it, and a probe that reads the manifest would have compared the old field against the new
one's numbers and called the difference a failure.

So the hashes are pinned here instead, taken from the committed `perf_manifest.json` of the tree
immediately before the compact field existed - `git log -p -- perf_manifest.json` will show them
again. Run this and the question it answers is the one that matters for a format change: does a
bit the decoder is now told how to derive still let a file that never had it decode exactly as it
was made?

Every config is asked for with `--no-pvq-compact`, which is the flag that means "write the field I
wrote yesterday". Four of the six use the pyramid; the other two are there so a change to the
container or the scalar path shows up here too.

  python _pack_old.py
"""
import hashlib
import os
import runpy
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# tag: (source, args, payload sha16, payload bytes, sample sha16, frames)
PRE_COMPACT = {
    "b08pvq": (".perf_cache/bench20.wav", ("--bitrate", "8", "--pvq", "--fill", "--ms"),
               "efe6efea328f6ee6", 37718, "225eaeb69c29df4c", 960000),
    "b24pvq": (".perf_cache/bench20.wav", ("--bitrate", "24", "--pvq", "--fill", "--ms"),
               "d2a64eb96d5d6cf7", 117876, "0022a317db0b25c9", 960000),
    "b24sc": (".perf_cache/bench20.wav", ("--bitrate", "24", "--fill",),
              "c544fa4c3d3e43e2", 120365, "052b6d1d72f5f64b", 960000),
    "b64pvq": (".perf_cache/bench20.wav", ("--bitrate", "64", "--pvq", "--fill", "--ms"),
               "dbc17684084ae238", 317470, "8f85336f0ff93e50", 960000),
    "s24pvq": ("sine.wav", ("--bitrate", "24", "--pvq", "--fill", "--ms"),
               "bc164fe61a7da69c", 58809, "f1094349f8bfab55", 882000),
    "s10fine": ("sine.wav", ("--bitrate", "10", "--fill", "--shape-block", "2"),
                "8d5d56ee1ec6a647", 21661, "73fb003e96a0905b", 882000),
}


def cli(script, argv):
    import contextlib
    import io
    old = sys.argv
    sys.argv = [script, *argv]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            runpy.run_path(os.path.join(HERE, script), run_name="__main__")
    finally:
        sys.argv = old


def _sha(path, nbytes=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(nbytes), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _samples(path):
    w = wave.open(path, "rb")
    try:
        return hashlib.sha256(w.readframes(w.getnframes())).hexdigest()[:16], w.getnframes()
    finally:
        w.close()


def main():
    os.makedirs(os.path.join(HERE, ".perf_cache"), exist_ok=True)
    bad = []
    for tag in sorted(PRE_COMPACT):
        src, args, pay, size, samp, frames = PRE_COMPACT[tag]
        src = os.path.join(HERE, src)
        if not os.path.exists(src):
            print(f"  SKIP  {tag}: {os.path.relpath(src, HERE)} is not in this checkout")
            continue
        out = os.path.join(HERE, ".perf_cache", f"old_{tag}.rsc3")
        wav = os.path.join(HERE, ".perf_cache", f"old_{tag}.wav")
        cli("rsc3_encode.py", [src, *args, "--no-pvq-compact", "-o", out])
        cli("rsc3_decode.py", [out, "-o", wav])
        got = (_sha(out), os.path.getsize(out))
        got += _samples(wav)
        want = (pay, size, samp, frames)
        differ = [n for n, a, b in zip(("payload", "bytes", "samples", "frames"), got, want)
                  if a != b]
        if differ:
            bad.append(tag)
        print(f"  {'*** ' + ' '.join(differ) + ' DIFFER ***' if differ else 'identical'}"
              f"   {tag:9s} {got[1]:>9,} B   payload {got[0]}   samples {got[2]}")
    print("\n  the pyramid field without the compact flag is still the field that shipped, and"
          " files written before the flag still decode as they were made" if not bad
          else f"\n  FAILED: {bad}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
