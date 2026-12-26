"""Measure the pyramid combinadic index distribution against its fixed-width charge.

The pyramid writes each band's shape index with a fixed width, `_index_bits(n, k)`,
which is `ceil(log2 count(n, k))` bits even though the indexes the encoder
actually produces may live in a much smaller set. This probe captures the real
indexes by spying on `write_pvq_bands` (the records it is handed are the
encoder's own pulse vectors), dedupes the index set per (n, k) cell, and
reports the index space size against the distinct indexes observed.

Run: python _rank_index_probe.py [_cat15.wav] [--bitrate 24] [--pvq]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402
import rsc3_stream as st  # noqa: E402
import rsc3_encode as enc  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", nargs="?", default="_cat15.wav")
    ap.add_argument("--bitrate", type=float, default=24.0)
    ap.add_argument("--pvq", action="store_true")
    ap.add_argument("-o", "--output", default="_rankprobe.rsc3")
    args = ap.parse_args()

    samples = []
    orig = st.write_pvq_bands

    def spy(w, recs, b, compact=False):
        for rec in recs:
            if rec is not None:
                q, y = rec
                samples.append((int(q), np.asarray(y, dtype=np.int64)))
        return orig(w, recs, b, compact=compact)

    st.write_pvq_bands = spy
    argv = [os.path.abspath(enc.__file__), args.input, "-o", args.output,
            "--bitrate", str(args.bitrate)]
    if args.pvq:
        argv.append("--pvq")
    sys.argv = argv
    enc.main()

    cells = {}
    for q, y in samples:
        n = int(y.size)
        if n > st._PVQ_N or int(np.abs(y).sum()) > st.PVQ_K_MAX:
            continue
        idx, count = st.pvq_index(y)
        k = int(np.abs(y).sum())
        cells.setdefault((n, k), set()).add(int(idx))
    print(f"{'n':>4} {'k':>4} {'space':>12} {'distinct':>9}   fixed b")
    for (n, k) in sorted(cells):
        idxs = cells[(n, k)]
        count = st.pvq_count(n, int(k))
        fixed = (count - 1).bit_length() if count > 1 else 0
        print(f"{n:>4} {k:>4} {count:>12} {len(idxs):>9}   {fixed}")


if __name__ == "__main__":
    main()
