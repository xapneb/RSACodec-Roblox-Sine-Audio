"""Rate-match of the ERB-domain mask against the shipping bin mask, on both geometries.

The arm that decided every earlier ship used to be four arms; it is six here, and every arm
carries --no-ms because a comparison of two masks under mid/side is a comparison of two
allocators as well. The ruler is audible dB, not ES, and the rate is what the file costs, not
what the search was told to want - both inherited from _erb_ship_measure so the harness is the
one the README's tables were written with.

Nothing about this model reaches the stream, so there is no geometry claim to check through
the decoder here; that part lives in test_roundtrip's -pvq-mask arm. What is being measured is
only whether the band-domain mask buys anything for the same rate.
"""
import _erb_ship_measure as ship

# The shipping pyramid arms first, then each with the band-domain mask. --erb-mask on the flat
# grid and --erb-mask under the ERB grid: the model and the geometry are independent choices,
# and a model that only wins in one combination is not a model, it is a coincidence.
ship.ARMS = {"uniform scalar": [],
             "uniform scalar+mask": ["--erb-mask"],
             "erb scalar": ["--erb-bands"],
             "erb scalar+mask": ["--erb-bands", "--erb-mask"],
             "uniform+pvq": ["--pvq"],
             "uniform+pvq+mask": ["--pvq", "--erb-mask"],
             "erb+pvq": ["--erb-bands", "--pvq"],
             "erb+pvq+mask": ["--erb-bands", "--pvq", "--erb-mask"]}
ship.BASE_FLAGS = ["--no-ms"]

if __name__ == "__main__":
    import sys
    if not any(a.startswith("--flags") for a in sys.argv[1:]):
        # `--flags=--no-ms`, not `--flags --no-ms`: argparse refuses a value that looks like an
        # option, and the flag list would otherwise arrive as "expected one argument".
        sys.argv += ["--flags=--no-ms"]
    ship.main()
