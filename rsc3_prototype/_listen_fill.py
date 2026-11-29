"""
The listening A/B for the fill, cut from the files the tables measure.

Two of the three rulers rank the shaped fill below silence and the third ranks it several dB above,
so this is not a decision a script gets to make. What a script can do is hand over the two files
that the numbers were taken from, so the ears are comparing the same audio the table scored and not
a third thing built in a harness.

Every arm here is `rsc3_encode.py` -> `rsc3_decode.py` -> wav, with no re-implementation anywhere:
the wav a listener plays is the wav the audit read.

    off     --no-fill            dead bands stay silence, the floor to compare against
    flat    --no-fill-shape      one level and one slope per run of dead bands
    shape   (default)            what ships: per-band words over the flat ones, under the mask
    loud    --fill-mode mean     levelled at the band's own energy, which is the arm the mask
                                 audit put three bins in five above the threshold

Run:  python _listen_fill.py [SRC ...]     default: cam15.wav ij15.wav at 10 kbit/s
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(os.path.dirname(HERE), "rsc2_testing_lab")
OUT = os.path.join(os.path.dirname(HERE), "listening")
PY = sys.executable
os.makedirs(OUT, exist_ok=True)

ARMS = (("off", ["--no-fill"]), ("flat", ["--no-fill-shape"]),
        ("shape", []), ("loud", ["--fill-mode", "mean"]))
srcs = sys.argv[1:] or ["cam15.wav", "ij15.wav"]
for src in srcs:
    stem = os.path.splitext(os.path.basename(src))[0]
    for arm, extra in ARMS:
        tmp = f"_lf_{stem}_{arm}.rsc3"
        wav = os.path.join(OUT, f"{stem}_fill_{arm}.wav")
        cmd = [PY, "-u", "-B", os.path.join(".", "rsc3_encode.py"),
               os.path.join(LAB, src), "-o", tmp, "--bitrate", "10", *extra]
        p = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True)
        if p.returncode:
            print((p.stdout + p.stderr)[-800:])
            sys.exit(1)
        subprocess.run([PY, "-u", "-B", os.path.join(".", "rsc3_decode.py"), tmp, "-o", wav],
                       cwd=HERE, capture_output=True, text=True, check=True)
        os.remove(tmp)
        print(f"  {stem}  {arm:5s}  {os.path.getsize(wav):,} B   {wav}")
    print()
print(f"files are in {OUT}: play them in the order off, flat, shape, loud and say which one is")
print("wrong. off and shape are the two ends of the argument; loud is the arm the mask says no to.")
