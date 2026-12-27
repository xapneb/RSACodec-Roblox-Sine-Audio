# RSC3 prototype

Block-transform codec: fast MDCT, uniform scalefactor bands, reverse-waterfill bit
allocation against a psychoacoustic threshold model. It is the successor to the RSC2
additive-synthesis line. It now has a container, an encoder and a decoder, and every number
below is measured through the files those programs write. What it does not have is a decoder
that runs *on Roblox*: the Luau port is the remaining work, and until it exists RSC2 is what
ships.

```
rsc3_stream.py          container, bit grammar, and the frame the decoder reads
rsc3_encode.py          encoder CLI: --bitrate searches a budget, --budget spends one,
                        --reservoir spends that budget across frames instead of in them
rsc3_decode.py          decoder CLI, which needs nothing but the file
rsc3_codec.py           model core - transform, thresholds, allocation, quantiser
test_stream.py          grammar and sound-identity regressions against _ref_stream.py
test_roundtrip.py       encode -> file -> decode: the two CLIs must not disagree by anything
rate_curve.py           measured kbit/s against quality, every field charged
transform_check.py      the transform's own proof: kernel match + full-signal OLA
ab_codec.py             A/B generator, the protocol that produces every listening file
gainfit_es.py           re-scores any file under a fitted gain (see "Rulers")
rsc3_ear.py             excitation score (EAR). ES cannot hear a quiet band
audible_sweep.py        quality vs budget, scored in audible-error units
hf_audit.py             bits / signal / error / audible-error per frequency band
fill_experiment.py      noise-fill, priced per run of dead bands, at equal bitrate
vector_hits.py          sparse high-frequency layer, priced combinatorially, at equal bitrate
fill_audit.py           what does the fill cost, what does it cover, and can the mask see it
_pack_probe.py          what a pyramid band's bits are actually made of: count, gain, index
_pack_ab.py             two bit maps through both CLIs, scored off the decoded samples
_pack_old.py            the pre-PVQ_COMPACT_FLAG files, pinned, still reproducible byte for byte
_decode_speed.py        per-frame decode cost, split into grammar / reconstruct / synthesise
hf_birds.py             isolated decoded bins per frame, decoded against source
psy_audit.py            what the mask model says, against what a blind one says
transient_audit.py      the failure mode a stationary mask cannot see
_cap_local.py           which of the two fill fields put a bin over its own ceiling, and why
_fill_verify.py         four fill arms through both CLIs: rate, ES, legality, energy per region
_shape_aud.py           the same four arms scored by every ruler, with a loudness control
_shape_rate.py          what the shape field costs, counted by walking the shipped reader
_listen_fill.py         cuts the A/B clips the listening decision still needs
_tns_probe.py           rate-matched sweep of prediction-filter arms, scored by EAR
_tns_gate.py            which frame gate the filter ships with, measured per fixture
_tns_ab.py              the listening pairs for the shipped prediction configuration
_rank_index_probe.py    index space vs distinct combinadic indexes for pyramid bands
_reservoir_model.py     the reservoir's ceiling, priced without a buffer model
_reservoir_real.py      the same arms written to files, rate matched on bytes and not on targets
_reservoir_floor.py     per-frame score for those arms, with the plane floor as a dial
_reservoir_cli.py       flag off / flag on through both CLIs at one landed rate
_reservoir_ms.py        reservoir against mid/side, to see which axis the bits move along
_zero_plane_check.py    what a frame that bought nothing actually decodes to
```

Two of these auditors shipped with the same 60 dB unit error and both are marked where they are
discussed below: an auditor that computes a masking threshold from raw `analyse()` coefficients is
asking a dBFS question in a domain `4/N` too hot, which makes illegal arms look clean rather than the
other way round. `amplitude()` is now called in both. If you add an auditor, take `A` from
`r3.amplitude(r3.analyse(...)[0], N2)` or your thresholds mean nothing.

Run anything from this folder: `python ab_codec.py ..\\rsc2_testing_lab\\ij.wav`
(paths resolve relative to the repo, so the scripts work wherever they're checked out).

## How far along it is

Every number in this section is a file on disk: `rate_curve.py` encodes a fixture, reads the
bytes back, and scores the decoded audio. The RSC2 column is `_rsc2_curve.py` doing the same
thing through `rsc_encoder.py` and `rsc_decoder.py`, with the `mp` knob as the only dial.
Both columns therefore pay for side info, container overhead and all, which is the only form of
comparison this repo is allowed to publish.

| | |
|---|---|
| Transform | analysis and synthesis exact to ~1e-15 (`transform_check.py`), fold-validated against the ISO kernel, one complex FFT per block, so it is portable to Luau |
| Scalefactor grid | uniform bands spanning 0-24 kHz with nothing cut off, or an ERB-rate grid behind `--erb-bands`. The width is per file and lives in the header: `--band-width auto` picks **64 bins** up to 853 b/f and **32 bins** above it, so at the 4096-sample block these fixtures encode at, a 10 kbit/s file gets 32 bands and a 128 kbit/s file gets 64. A 10 kbit/s file and a 128 kbit/s file of the same clip do not share a grid |
| Rate, low end | down to 1.2 kbit/s/ch, and there the container is the rate: at 16 b/f (5.5 kbit/s) 37% of the file is scale, counts and fill, and only 63% is mantissas |
| Rate, working region | 10.4 kbit/s/ch at 40 b/f, 15.0 at 64, 25.1 at 128 |
| Field cost | b/f at budgets 1 / 16 / 40 / 192: scale 6 / 14 / 21 / 59, counts 13 / 52 / 86 / 159, mantissas 21 / 149 / 304 / 1174, fill 12 / 22 / 32 / 60 |
| Field cost, pyramid | b/f at 8 / 24 / 64 kbit/s on `bench20` (`--pvq --ms`, the solve's own plane count), counted by `_pack_probe.py`: scale 9.7 / 25.7 / 64.2, counts 7.1 / 39.8 / 88.6, fill 6.1 / 11.8 / 29.0, shape 41.7 / 53.4 / 16.3, and the pyramid field 256 / 871 / 2502 - which is 227 / 737 / 2117 bits of shape index, 4 / 27 / 82 of gain, and **0 of pulse count** (`PVQ_COMPACT_FLAG`). At 24 kbit/s that field is 87% of the file and every live band is a pyramid |
| Quality | 4.9-10.3 dB gain-fitted ES across that range, measured on the decoded file |

The shape field is **in** the default bit map now (`--fill` turns it on: `args.fill_shape` defaults to
`args.fill`), so every table in this section is the shaped arm, not the flat one - which is the
opposite of what this paragraph used to promise. What the field costs is measured in its own section
under "What is settled": **42.4 b/f on `cam15` and 44.3 b/f on `ij15` at 10 kbit/s, which is 9.6% and
10.3% of the bits channel 0 spends in a frame**, and 3.7 / 18.0 b/f (0.1% / 0.3%) at 128 kbit/s.

⚠️ **Which of these numbers are still true is a live question, and it is written down rather than
buried.** The grid row above and the shape prices above are measured against the code in this
checkout. The rate/quality rows and the RSC2 comparison below it are not: `git blame -L` on those lines
shows the grid row untouched since `0aa74c6` and the RSC2 delta last moving in `99ed71f`, and both
predate `86343ec` (the 64-bin band), mid/side, and shape-on-by-default. Treat "+1.70 / +2.94 dB" and
"4.9-10.3 dB" as *last measured before the bit map changed*, and re-run `rate_curve.py` plus
`_rsc2_curve.py` before repeating them anywhere.

Measured against shipping RSC2 (gain-fitted ES, both from files, `mp` = RSC2's partial cap):

| track | rate (kbit/s/ch) | RSC2 | RSC3 | gain |
|-------|------------------|-----:|-----:|-----:|
| `cam15` | 9.7 vs 10.4 | 3.21 | 4.91 | **+1.70 dB** |
| `cam15` | 13.5 vs 13.5 | 3.72 | 5.48 | **+1.76 dB** |
| `cam15` | 17.2 vs 15.0 | 4.10 | 5.75 | **+1.65 dB** |
| `ij15` | 9.7 vs 11.3 | 6.18 | 9.12 | **+2.94 dB** |
| `ij15` | 13.5 vs 14.7 | 6.91 | 9.94 | **+3.03 dB** |
| `ij15` | 17.2 vs 16.3 | 7.36 | 10.32 | **+2.96 dB** |

So the honest pitch is **1.7 dB better than RSC2 on `cam15` and 3.0 dB on `ij15`, at a matched
rate**, and RSC3 gets there with fewer bits on three of the six rows. This replaces the "+5.2 dB
at 1.4x lower rate" line, which was not a measurement: it compared an RSC2 *file* rate against
an RSC3 *budget*, and budgets here run roughly 7x light, because the container charges
(1 + b) bits for every nonzero bin of every live band and the budget only counts bit planes.

## Rulers

The codec's quality is decided by three numbers and one window:

1. **Gain-fitted ES.** Fit the least-squares gain, then measure what's left. Without the
   fit, a coherent level offset is charged as error and caps ES at whatever that offset
   allows - a pure 6 dB level loss caps ES at 6 dB even for perfect coding. On the current
   fixtures the two agree to 0.01-0.05 dB, which is worth saying plainly because the old
   claim here was that naive ES ran "about 3 dB low". It no longer does: with the ceiling
   re-encode in place the decoder gives back about the level it was given, so the fit is
   protection against a regression, not a correction that always applies.
   `gainfit_es.py` prints both, and `rate_curve.py` now prints both columns separately -
   it used to print the fitted number in both, which made the plain column decorative.
2. **Audible error.** `sum max(0, E_bin - THR_bin)` where THR is the masking threshold of
   the *original* signal, shared by both arms so neither is graded against its own curve.
   It agrees with listening better than raw ES does, and it is the number that retired
   `--fill-mode mean`. It is still a sum of linear power, so a band 40 dB down cannot move it,
   and because it charges a filled bin the way it charges a loud one it inherits ES's preference
   for a hole over the noise that covers it. Where the two ratio metrics disagree about the
   filler, neither is the tiebreak - see the fill table. It is now a column in `rate_curve.py` too, next to both ES columns, so a curve cannot be quoted without it.
3. **EAR.** `rsc3_ear.py ref.wav test.wav`. Lower is better, and 0 means the excitation
   patterns match past 1 dB. Each live Glasberg-Moore cam counts once, on short frames,
   with skirts of 10 dB/cam toward higher cams and 25 dB/cam toward lower ones, on the
   0.00437 scale. The codec's masker list is not an input. Flatness is its own column,
   so a tone replaced by noise shows up there and is not charged as a hole.

   `ear` is bounded on purpose - a miss is charged at most `CAP_DB`, 40 dB, so the worst-cam
   column below stops at 39.0 on every row, and any hole deeper than that is the same number.
   The score now also prints `depth` and `maxdepth`, measured on each cam's *own* power with no
   cap and no skirt. The skirt is what actually flattened depth, not the cap alone: a cam's
   excitation cannot fall below what its neighbours leak into it, so deleting a band and
   attenuating it 90 dB print one excitation. Read depth as an ordering and a delta, not as
   dBFS - the ratio is scale-free, the absolute figure claims nothing. On the 6 / 24 / 60 dB
   high cuts the self-test runs, `ear` says 1.5 / 6.9 / 10.7 while `maxdepth` says
   3.4 / 22.5 / 59.0 against a true 6 / 24 / 60. The bounded columns are unchanged, so no
   published EAR figure has to be re-read.

   `rsc3_ear.py --self-test` builds the two cases ES gets backwards:

   | probe | ES | EAR | worst cam |
   |---|---:|---:|---:|
   | partial 40 dB down, deleted | 40.0 | 6.0 | 39.0 |
   | 2-8 kHz band, silenced | 0.0 | 37.1 | 39.0 |
   | that band, same spectrum, new waveform | -3.0 | 0.8 | 1.6 |
   | 3 kHz sine replaced by noise in its cam | -3.0 | 1.7 | 5.8 |
   | that sine deleted | 0.0 | 36.5 | 39.0 |

   ES calls the quiet deletion clean, and it prefers the hole to the fill. EAR does
   the opposite. A 1-sample delay of the 3 kHz sine leaves EAR at 0 and ES at 8.3, so
   alignment stays on ES. Noise 20 dB under the same bands scores 0.01. A -12 dB copy
   of a burst, placed one analysis window early, scores EAR 10.8 with p95 38.9. On the
   first 8 s of `beep.wav` channel 0, zeroing everything above 4 kHz leaves ES at 12.7
   and EAR at 9.6, worst cam 37.4.

   It is not a MOS. There is no forward masking, so an early smear is charged even when
   a loud attack would have hidden a short one. The gain fit is the same least-squares
   correction as ES, refused when the correlation is under 0.5 so an uncorrelated fill
   is not scaled down into a hole.

   **And it cannot arbitrate the noise fill, which the self-test above makes it look like it
   can.** The self-test's winning case is a fill that *restores* a spectrum the reference has. The fill
   decisions this codec actually makes put energy where the reference has none, so the arms were run
   through the CLIs with the loudness control added (`_shape_aud.py`, 10 kbit/s, stereo; the
   `filled bins over their own mask` column is graded in the mid domain, which is what the file
   actually codes):

   | arm | EAR | miss | over | fitted ES | filled bins over their own mask |
   |-----|----:|-----:|-----:|----------:|--------------------------------:|
   | `cam15` no fill | 16.25 | 16.00 | 0.25 | 4.86 | nothing is filled |
   | `cam15` flat word | 14.74 | 14.49 | 0.25 | 4.78 | 0 / 384,576 |
   | `cam15` shaped - ships | 9.26 | 9.04 | 0.22 | 4.21 | **72,473 / 420,928** |
   | `cam15` mean - rejected | **5.42** | 4.77 | 0.65 | 3.88 | **382,788 / 612,288** |
   | `ij15` no fill | 14.83 | 14.63 | 0.20 | 8.92 | nothing is filled |
   | `ij15` flat word | 13.85 | 13.65 | 0.20 | 8.73 | 0 / 318,336 |
   | `ij15` shaped - ships | 7.82 | 7.57 | 0.24 | 7.85 | **60,203 / 403,392** |
   | `ij15` mean - rejected | **5.36** | 4.64 | 0.72 | 7.65 | **355,984 / 651,840** |

   Same denominator in every row: the bins the file's fill fields actually play, against the threshold
   of the bin they land in, graded in the mid domain the payload codes. The per-field split - which of
   the two fields put a bin there - is the table in the next section.

   EAR's order is `mean < shaped < flat < none` on both tracks, which is the ranking by *how much
   energy arrives in the empty bands*, and it is the same order fitted ES gives. The arm EAR likes
   best is the one the mask audit finds above the ceiling on eight of ten bins it touches, and EAR
   beats the shipped arm by 3.8 dB on a codec that pays 42 b/f for the arm EAR ranks third. Its
   `over` column, the one column that could have told these apart, moves 0.25 → 0.65 across a 60 dB
   change in legality. So "the ears decide the fill" is not available from this ruler, and the number
   that does decide it is the mask audit - which is not an auditory model at all, and which the next
   section says the shipped arm does not pass.
4. **The spectrogram, and your ears.** Both have beaten the metrics four separate times,
   which makes them a required stage, not a formality.

Two rules fall out of this and they are non-negotiable in this directory: a result that
looks *flat* against budget is treated as a broken harness until proven otherwise, and any
trick that costs side info is charged **inside** the budget or the comparison doesn't count.

## What is settled

- **The quantiser step is `2^-b`, not `2^(1-b)`.** Worth +0.45 to +0.66 dB, confirmed by
  A/B and by falsification (`audio` 12.95/12.77/10.97 at 512/256/128 b/f, `tone` 14.52,
  `clicks` 19.06, un-coded transform 306.97 as the sanity bound).
- **Bins below their threshold get zero bits.** Quantising a masked bin with the coarse
  step its bits can buy adds more noise than it hides: this is why the quiet neighbours of
  a pure tone used to eat 96% of its residual.
- **Psychoacoustic gating is a win**, on every track tried, by the audible ledger, even
  where raw ES says the blind allocation wins. Level-match before trusting any listen.
- **Band folding replaces the noise fill in files that ask for it (`FOLD_FLAG`, header bit 10).**
  The decoder takes the longest contiguous run of live bands below the crossover, whitens it per
  source band (so the low band's envelope is not replayed), mirrors its contiguous MDCT magnitudes
  upward as one reflected sequence, and gives each target bin a deterministic sign from the fill
  hash of `(frame, target band, bin)`. Target gain comes from the same fill/shape level words the
  noise arm uses, interpolated in dB between valid band centres so the gain is continuous across
  band edges; dead bands below the crossover stay silent rather than being noise-filled.
  Two failures of the earlier verbatim bin copy are fixed by that structure: copying the signed bins
  replayed the low band's pitch/formant waveform into the high band, which was heard as an
  aliasing-like "ahh" ghost, and scaling each target band independently put a step in the gain at
  every band edge (measured mean 1.7-2.6 dB and 90th percentile 5-6.7 dB between adjacent target
  bands), heard as crunch. The whitened magnitude texture keeps the HF spectral shape without the
  coherent low-band waveform, and the continuous envelope removes the seams. Fold forces the shape
  level field on even when `--no-fill-shape` is passed: with it off the only level is one safe run
  word pinned by the quietest band in the run, which folds the dead high bands to silence. That
  field draws no noise in fold mode. It reuses the fill and shape words and adds no field, so the
  payload is byte-for-byte the noise arm (`_cat15hf`, `_soup15`, `hold`, `bike` at budget 256 all
  payload-identical, header flags differing only in `FOLD_FLAG`); only reconstruction changes, which
  is why old files with the bit clear still decode as noise. A/B listening pairs for the old and
  new fold and the noise arm on `_cat15hf`, `_soup15` and `sneeze12` are in `listening/fold_fix/`
  (same payload bytes across all three arms); the ear verdict on this version is still pending.
  ES is not the HF arbiter and does not decide this. `--no-fold` writes the flag-clear stream; fold
  is the encoder default independent of fill, so `--no-fill` still folds and keeps the level field
  for the fold's amplitude correction while drawing no noise (`--no-fill --no-fold` is the old
  silent stream). `test_roundtrip.py` covers the default fold-on arm, `--no-fold`, `--no-fill`
  (fold on), `--no-fill --no-fold` (old silence), and `--no-fill-shape` with fold on, plus ERB and
  PVQ combinations, byte for byte through both CLIs.
- **Run-based noise fill is in the format, and it is levelled by the mask.** Where a band
  is fully zeroed the decoder knows it (`b == 0`), so the only thing left to transmit is how
  loud the replacement is. One level word and one slope per contiguous run of dead bands costs
  8 bits, and at 10 kbit/s it turns a band that decoded to *literal silence* into a floor under
  the noise. Measured off the decoded file, left channel, band energies in dBFS (`_fill_verify.py`,
  10 kbit/s): `cam15` 14-18 kHz goes from nothing measurable at all to -88.9 dBFS and 18-24 kHz to
  -99.4, against the original's own -49.5 and -55.5 in those regions. That is a floor, not a
  reconstruction, and the next two bullets are about how far short of the original "legal" leaves you.

  **The noise is a pure function of `(frame, band)`** - mulberry32 over two integers, normalised
  per band by a value both sides compute. No generator state, no sequence, no dependence on the
  order bands get visited, which is what a Luau port needs and what the old `fill_experiment.py`
  never had, and is the only reason that experiment could not ship.

  **The level is the part that was wrong before.** An earlier version filled each run at its own
  mean energy, and ES said it cost 1.2 dB - which told us nothing, because error power always
  prefers silence to matched noise, so that metric is structurally against the fill and cannot
  answer whether the noise is audible. The ruler that can is the original's own masking
  threshold per bin, and against it the mean comes out far worse than this file ever reported:
  **382,788 of the 612,288 bins the mean arm fills sit above the threshold of the bin they land in,
  the worst by +83.8 dB** (`_fill_verify.py`, `cam15` at 10 kbit/s, graded in the mid domain the
  payload codes). The figure this file used to carry was 24% and +45 dB, measured on an earlier
  geometry at a different rate; the direction was right and the size was not.
  That is not a tuning miss, it is geometry: a run's mean is set by its loudest member, and a band
  quiet enough to need zero bits is exactly the kind of band that hides nothing.

  The rule that came out of it is a max-min: the largest level that stays under the mask at *every*
  bin of the run, plus a 2-bit slope so a run can follow its mask's own fall instead of being pinned
  by its highest bin. Levels round down, never to nearest, so quantisation cannot make the decoder's
  floor illegal. That is what shipped while the mask drove the level, and it is what the bullet below
  takes apart; the table is kept because the *cost* side of it still holds. Measured through the real
  files, on the decoder's own samples, gain-fitted ES:

  | arm | ES @10 kbit/s, cam15 / ij15 | filled bins over mask, cam15 | worst dB over |
  |-----|----------------------------:|--------------------------------:|--------------:|
  | no fill | 4.86 / 8.92 | nothing is filled | 0.0 |
  | mask-safe, shipped then | 4.78 / 8.73 | 0 of 384,576 | 0.0 |
  | mean level | 3.88 / 7.65 | 382,788 of 612,288 | +83.8 |

  Read the middle row's zeros as history, not as a result: they were measured against a mask 60.2 dB
  too high, and the same audit with the domain fixed puts the shaped arm 20 dB over on `cam15` and
  `ij15` anyway. The row that stands is `mean`, whose overshoot runs past 60 dB and so survived the
  bug - and the bug inflated nothing about it.

  The price of the safe arm, measured at a matched rate where the bits have to come out of
  the mantissas: the fill field takes **3.8% of `cam15`'s and 4.0% of `ij15`'s frame at 10 kbit/s**
  (`fill_audit.py`, one channel, which is the only place this is a rate at all - at a fixed
  `--bitrate` both arms print 10.00 kbit/s because the search re-spends the difference), and it costs
  **0.08 dB on `cam15` and 0.19 dB on `ij15`** of gain-fitted ES (`fill_experiment`'s successor
  numbers above). `--no-fill` reproduces the previous bit map byte for byte, and the header carries a
  flag so a decoder is *told* which format it is reading rather than inferring it. The mean-level arm
  survives as `--fill-mode mean`: it is louder and airier, it is what the old experiments sounded
  like, and it is measurably audible, so it is an option and not the format.

  **What this does not prove:** the audit uses a stationary spectral mask, and it says nothing about
  what happens across a transient, where a noise floor
  can be exposed by temporal masking the model does not have. If the fill ever sounds wrong,
  that is the failure mode to look for, not the mean.

- **The filler fills a dead band at that band's own energy. The mask ceiling is out of the
  codec.** `band_fill_level` returns the band's energy in dB and nothing else decides it, so the run
  law and the shape word are painted from one array and the mask is not an input to either. The
  geometry that came out of the mask era survives - a max-min per run plus the 2-bit slope and the
  per-block shape words - it just ranges over energy now.

  Measured off files the shipped encoder writes, one channel, 32-bin bands, `--pvq --ms`, with
  `fill_audit.py` after the 60.2 dB mask-domain fix. EAR is lower-better and ES is higher-better,
  and they rank the same four arms in opposite orders on every file at every rate:

  | file | rate | arm | EAR ↓ | ES ↑ | dead bands filled | filled bins over mask | worst over | level gap vs source | fill field |
  |------|-----:|-----|------:|-----:|------------------:|----------------------:|-----------:|--------------------:|-----------:|
  | `moz` 20 s | 8 k | off | 7.02 | 8.29 | 0% | 0% | 0 dB | - | 0.0% |
  | | | flat | 5.76 | 8.18 | 37.4% | 42.4% | +45.1 | +17.2 | 1.7% |
  | | | capped | 4.45 | 6.88 | 16.8% | 28.3% | +18.0 | +6.6 | 18.6% |
  | | | **shape** | **2.08** | 6.50 | 66.4% | 69.3% | +57.1 | -0.2 | 53.9% |
  | `moz` 20 s | 24 k | off | 1.75 | 15.71 | 0% | 0% | 0 dB | - | 0.0% |
  | | | flat | 1.56 | 15.62 | 14.3% | 52.8% | +47.9 | +9.8 | 1.1% |
  | | | capped | 1.74 | 15.28 | 6.3% | 27.5% | +13.1 | +9.3 | 3.0% |
  | | | **shape** | **0.46** | 14.88 | 48.8% | 87.3% | +57.1 | +0.8 | 14.4% |
  | `phone` | 8 k | off | 11.39 | 7.20 | 0% | 0% | 0 dB | - | 0.0% |
  | | | capped | 7.41 | 5.50 | 42.6% | 19.0% | +18.1 | +7.3 | 40.3% |
  | | | **shape** | **3.85** | 4.89 | 70.5% | 58.7% | +81.9 | -0.4 | 60.7% |
  | `final` 206 s | 24 k | off | 5.45 | 8.90 | 0% | 0% | 0 dB | - | 0.0% |
  | | | capped | 5.55 | 8.34 | 50.3% | 15.0% | +20.6 | +19.7 | 12.3% |
  | | | **shape** | **1.00** | 7.73 | 94.9% | 89.2% | +78.1 | +0.4 | 24.7% |

  The level-gap column is what the uncapped law is: a filled band lands within a fraction of a dB of
  the source band's own energy, which is what "cover the hole" means, and the capped law sits 6 to
  20 dB under it while spending a fifth to a half of the file on the field. On this score sheet the
  ceiling was not a smaller version of the right thing. On `moz` at 24 kbit/s it scores 1.74 against
  1.75 for filling nothing at all, and on `final.wav` it scores 5.55 against 5.45 - worse than
  silence, having spent 12.3% of the file on the field. It does buy coverage at 8 kbit/s (7.02 to
  4.45, and 11.39 to 7.41 on `phone`), which is why the law looked reasonable while coverage was the
  number being quoted and ES was the only ruler.

  **What the ceiling was buying, and what it now costs, stated without spin.** The flat run word used
  to be the provably safe arm: 0 bins over mask, both fixtures, every rate - because its level came
  from the mask. It no longer is (`flat` above: 42% of its bins over, worst +45 dB), so the field has
  lost its one guarantee, and the `over` column for the shipped arm is 59% to 99% of filled bins
  above the threshold that was supposed to hide them, the worst by 44 to 82 dB. That is not a rounding
  argument; it is the shape of the thing `--fill-mode mean` was retired for, chosen deliberately
  because the other ruler says it is closer to the original.

  **The evidence for this call is weaker than the table looks, and one of the two arguments against
  it is this repo's own.** EAR's preference for filling runs entirely through `miss`: on `cam15` and
  `ij15`, with `--fill-mode mean` as the control, the score ranked the mask-illegal arm best on both
  tracks (5.42 / 5.36 against 9.26 / 7.82 shaped) while its `over` term moved 0.25 to 0.65 dB - a
  score that will not charge for what the mask charges for will always prefer a filled hole. ES
  prefers the hole for the mirror-image reason, and has been wrong about this before: it cannot tell
  a filled band from a hole because uncorrelated energy adds power either way. So the two ratio
  metrics disagree by construction, and neither is a listening test. What is left is the ordering -
  the capped law failing to beat silence twice on EAR while the uncapped field moves it by a factor
  of 3 to 5 - and that is an argument to go listen, not a verdict. The arms are all still one flag
  apart: `--no-fill`, `--fill --no-fill-shape`, `--fill --fill-shape`, `--fill-mode mean`, and
  `fill_audit.py --arms off,flat,shape,capped` prints all of them against each other, with `capped`
  putting the retired law back inside the audit - an audit-only patch with no path from any flag.

  What the grammar costs did move, and it is charged inside the budget: the fill and shape fields
  together are 53.9% of an 8 kbit/s `moz` file and 60.7% of an 8 kbit/s `phone` file, against 18.6%
  and 40.3% capped, because a band filled at its own energy needs a bigger and noisier word.
  `perf_manifest.json` is re-blessed; 8 kbit/s `b08pvq` goes 33,295 to 37,718 bytes and the plane
  count pays for it, which is the same trade as ES falling 8.29 to 6.50. No new field, no new width,
  no header bit, so files encoded with the ceiling still decode as they were made.

  **Two findings from the mask era survive this change, and both are still checkable.** The audit was
  grading against a mask 60.2 dB too high - `analyse()` returns raw transform-scale coefficients and
  `amplitude()` is `4/N` - so every "0 bins over, worst +0.0 dB" published before that fix was a
  handicap rather than a result, including the row that read as proof the ceiling worked. And the
  ceiling never held for the shape field anyway: `_cap_local.py` attributes each filled bin to the
  field that wrote it, and on `cam15` / `ij15` at 10 kbit/s 26.4% / 20.4% of the bins the shape word
  touched sat 20 dB over their own ceiling, with `excess - (within-block ceiling spread + half a
  word)` leaving nothing over - meaning `block_shape`'s power mean over a 4-band word, not the cap,
  was what put them there. That is why the capped arm in the table above still shows +13 to +21 dB:
  the block leaks, and grouping is the open question, not the ceiling.
   The ceiling was last argued on `moz` / `phone` / `final`, and none of those are in this checkout,
   so the call was re-run on what is here: `_cat15hf.wav`, which carries HF, and `_soup15.wav`.
   32-bin bands, one channel, `--pvq`, rate-matched against the same `--bitrate` target, with
   `fill_audit.py --arms off,flat,capped,shape`. EAR lower is better:

   | file | rate | off | flat | capped | shape | capped fill field |
   |------|-----:|----:|-----:|-------:|------:|------------------:|
   | `_cat15hf` | 12k | 9.84 | 9.44 | 6.34 | **2.13** | 40.2% |
   | `_cat15hf` | 24k | 4.40 | 4.36 | 4.46 | **1.39** | 17.3% |
   | `_soup15` | 12k | 7.45 | 5.64 | 7.27 | **3.69** | 18.6% |
   | `_soup15` | 24k | 3.89 | 3.04 | **4.03** | **2.55** | 5.7% |

   Capped loses to the shipped law on every arm at every rate, and on `_soup15` at 24 k it scores
   worse than filling nothing at all. So the ceiling stays out, and "put it back, it costs nothing"
   is wrong twice: it costs 17% of the file at 24 k and 40% at 8-12 k, and buys a worse score.

   What was read out of that table as a mask violation is mostly not one. `_worst_bin.py` prints the
   bins behind the worst number, and for the shipped arm at 24 kbit/s every one of them sits at
   `thr = -120.0`, which is `QUIET_FLOOR_DBFS`, while the bin's *own* level is -46 to -59 dBFS. On a
   dead band the mask has nothing to say about, "level above threshold" is therefore the source's own
   audibility: the source is itself about 65 dB over its own floor, and so is the fill. That is why
   +64.8 dB appears unchanged across arms and files. The `over` and `worst` columns above are quoted
   correctly, but they read correctly only as distance from the mask, and on an unmasked band that is
   not a statement about the codec's error. What it does point at sits upstream of the filler: those
   bands carry -46 to -59 dBFS of real signal and were given 0 bits, which is an allocation question,
   not a fill question. Nothing here changes `band_fill_level`.

   **That sentence was a guess, and the census retires it.** `_dead_signal.py` runs the encoder, keeps
   the writer's own per-frame band depths, and sorts every dead band that was still carrying signal by
   which door shut on it: the mask, or the auction. The guard is the shipped `band_bits` re-solved on
   the recorded geometry, so probe and codec cannot silently part ways; on this material it differs
   in 3 of 22,592 band-frames by one plane, which the probe prints rather than hides. Verified on four
   runs, `--no-ms`, one channel, rate-matched to the printed `--bitrate` target:

   | file | rate | floor dB | dead and above -80 dBFS | mask closed it | for sale, lost | median short of floor |
   |------|-----:|---------:|------------------------:|---------------:|---------------:|----------------------:|
   | `_cat15hf` | 24k | -25.5 | 14,750 of 22,592 | 1,476 | **13,274** | 28.6 dB |
   | `_cat15hf` | 12k | -21.9 | 7,880 of 11,296 | 278 | **7,602** | 27.8 dB |
   | `_soup15` | 24k | -34.3 | 7,443 of 22,592 | 401 | **7,042** | 34.2 dB |
   | `_soup15` | 12k | -28.4 | 4,385 of 11,296 | 111 | **4,274** | 33.5 dB |

   So the mask is not what turns these bands off: it closes 2 to 10 percent of them. The rest were for
   sale and were outbid, by a median of 28 to 34 dB, which is five of the band's own bit-steps and not
   a rounding error. And on `_cat15hf` it is an HF problem: 5,296 of those 13,274 sit above 14 kHz, the
   largest single region, which is the same starved HF that the high-frequency policy question asks
   about, seen from the allocator's side instead of the decoder's.

   **"Outbid" is not "absent", and that used to rest on a score rather than on the file.** `_covered.py`
   takes exactly these bands and measures how much band power the decoder actually puts back, on three
   arms that have to write the same allocation: fill and shape, the flat fill alone, and nothing. Both
   the budget and the band width have to be pinned, because `auto_width` reads the bits per frame it is
   handed, and a run asked only for a plane budget is handed a number small enough to pick 64-bin bands
   where the same file at 24 kbit/s wrote 32, which quietly moves every band under discussion. Median
   drop in band energy against the source, and what is left of it:

   | file | rate | outbid band-frames | nothing there | flat fill | fill and shape | its spread p10 to p90 | its share over 60 dB down |
   |------|-----:|-------------------:|--------------:|----------:|---------------:|----------------------:|--------------------------:|
   | `_cat15hf` | 24k | 13,275 | 68.8 dB | 38.5 dB | **-0.1 dB** | -4.4 to +3.9 | 0.4% |
   | `_cat15hf` | 12k | 7,602 | 69.7 dB | 39.9 dB | **0.0 dB** | -3.9 to +3.7 | 0.9% |
   | `_soup15` | 24k | 7,037 | 63.0 dB | 29.2 dB | **3.9 dB** | -0.4 to +9.4 | 0.6% |
   | `_soup15` | 12k | 4,271 | 64.7 dB | 31.5 dB | **6.1 dB** | +0.1 to +27.8 | 2.4% |

   So the trade is measured and not inferred: the field returns these bands at their own level, within a
   fraction of a dB, and what it does not return is their content, which is a different complaint and
   the one the listening test owns. The shape field carries most of that, not the flat word, and it is
   worth 29 to 40 dB of it. A fraction of a percent at 24 kbit/s, and two at 12, still come back more
   than 60 dB down, and this probe does not say why. The counts are one band-frame apart from the table
   above, which is the tie those runs print about; the arms agree with each other, and the guard is what
   says so.

   **Above roughly 12 kHz the mask is not deciding anything, because most of it is not there.** Two
   readings, both taken on every frame rather than one. `_mask_slope.py` measures the threshold's step
   between adjacent bands on the coding grid and asks which axis that step lives in, since a slope
   measured in one axis and applied in the other is 15% off and is the failure `_erb_rate` was written
   to stop:

   | file | masked adjacent band pairs | step dB/ERB, p10 / median / p90 | sitting at -10 +/- 0.5 | the same step per octave |
   |------|-------------------------:|--------------------------------:|-----------------------:|-------------------------:|
   | `_cat15hf` | 15,884 of 22,239 | -10.01 / -9.03 / +5.02 | 48.6% | -63.9 / -56.8 / +31.2 |
   | `_soup15` | 9,752 of 22,239 | -10.01 / -9.39 / +4.87 | 49.7% | -63.8 / -57.9 / +29.8 |

   Half the steps land exactly on `spread_up`'s 10 dB/ERB, and nothing in the octave column comes
   anywhere near it, so the model is using the axis it says it is and the axis error is not present.
   The honest shape is that it is not the whole curve: the median is -9.0 rather than -10.0 and the mean
   is -4.6, because where two maskers overlap, or a masker sits in the upper band, the step flattens or
   turns positive.

   Then what it covers, which is the half that decides. `_dead_signal.py` prints this on the same runs:
   band-frames where every bin's threshold is `QUIET_FLOOR_DBFS`, which by that constant's own meaning
   is "no masker reached here".

   | file | rate | band-frames on the floor | 2-4k | 4-8k | 8-14k | 14-24k |
   |------|-----:|-------------------------:|-----:|-----:|------:|-------:|
   | `_cat15hf` | 24k | 6,354 of 22,592 (28%) | 0% | 1% | 16% | **57%** |
   | `_soup15` | 24k | 12,470 of 22,592 (55%) | 17% | 17% | 59% | **82%** |
   | `_cat15hf` | 12k | 3,108 of 11,296 (28%) | 0% | 1% | 17% | **57%** |

   So above 14 kHz most of these frames carry a threshold that is a constant and not a measurement, and
   a bin is for sale there because it clears -120 dBFS rather than because anything masked it out of the
   way. Which is the reason the high-frequency question cannot be answered by retuning: in that region
   the model's silence *is* the decision, so a proposal there has to say what takes the floor's place,
   and not by how many dB.

   The number to watch is `short by`, not whether the mask is broken. It says how far below the frame's
   cheapest plane a band's price sat, so if fill ever stops covering these bands, that is what a fix
   has to close.

- **A shaped fill rides on top of the flat word, and it is on whenever `--fill` is on.** The flat word
  has a geometric problem, not a tuning one. A dead run on this material is routinely dozens of bands
  wide, and one level plus one *straight* slope has to follow a mask curve that is not straight.
  `_ceiling_probe.py` measures what that costs, on the geometry the encoder picks at this rate
  (64-bin bands, 32 bands over 0-24 kHz), frames 20-70, only bands the flat word actually fills:

  | region | bands | median dB under its own ceiling | share >10 dB under |
  |--------|------:|--------------------------------:|-------------------:|
  | `cam15` 2-5 kHz | 20 | -1.6 | 25% |
  | `cam15` 5-10 kHz | 18 | -18.5 | 83% |
  | `cam15` 10-14 kHz | 18 | -6.5 | 39% |
  | `cam15` 14-18 kHz | 15 | -4.8 | 20% |
  | `cam15` 18-24 kHz | 24 | -26.3 | 88% |
  | `ij15` 2-5 kHz | 35 | -30.4 | 77% |
  | `ij15` 5-10 kHz | 42 | -23.3 | 86% |
  | `ij15` 10-14 kHz | 42 | -33.3 | 93% |
  | `ij15` 14-18 kHz | 35 | -20.9 | 66% |
  | `ij15` 18-24 kHz | 56 | -9.1 | 46% |

  The shape of that table is the whole argument: the deficits are not a constant the slope can carry,
  they are 2 to 33 dB depending on where in the spectrum you are, and the two tracks are worst in
  opposite ends of it. One straight line, pinned wherever it can be legal, is wrong on both sides of
  the curve. (This probe walks one channel and does not do the mid/side rotate, so read it as a close
  reading of one channel rather than of the file.)

  The shape field is that staircase: each block of dead treble in the region gets its own level word,
  so a run follows a curve instead of a line. The default word spans `SHAPE_BLOCK_WIDE` = **4 bands**
  (`--shape-block 2/4/8`, carried as header bits 5/6, because a file whose words span 16 bands and a
  file whose words span 4 are not the same bit map); the region is every band whose centre is at or
  above `SHAPE_F0` = **2 kHz**, derived from `sr`, `n2` and `width` rather than transmitted. One flag
  bit per touched run, then the first block's 6-bit code and Rice-coded differences, and a code of 0
  means the flat word stands, so every word the old format wrote is still writable and still charged.
  Header flag bit 1 (`SHAPE_FLAG`) declares the field's existence.

  Measured through the two CLIs at 10 kbit/s, stereo, mid/side on, shape on by default. Rates come
  from the file; the columns after ES are how much energy the decoded channel plays in each region,
  **relative to what the original plays in that same region**, so 0.0 dB means "as loud as the source
  there" and `-3000` means the decoder outputs literally nothing (`_fill_verify.py`, which decodes the
  file, un-mid/sides it, and reads the bands straight out of `reconstruct_bands`):

  | track | arm | kbit/s | fitted ES | 2-5 k | 5-10 k | 10-14 k | 14-18 k | 18-24 k |
  |-------|-----|-------:|----------:|------:|-------:|--------:|--------:|--------:|
  | `cam15` | no fill | 10.26 | 4.86 | -5.3 | -12.9 | -25.9 | nothing | nothing |
  | `cam15` | flat word | 10.32 | 4.78 | -5.1 | -12.2 | -29.2 | -39.4 | -43.9 |
  | `cam15` | **shaped (ships)** | 10.32 | 4.21 | -4.2 | -5.5 | **-7.3** | **-14.5** | **-18.5** |
  | `cam15` | mean (rejected) | 10.37 | 3.88 | -3.9 | -5.1 | -5.7 | -4.0 | +4.6 |
  | `ij15` | no fill | 10.22 | 8.92 | -3.5 | -7.4 | -19.6 | nothing | nothing |
  | `ij15` | flat word | 10.22 | 8.73 | -3.5 | -6.3 | -13.8 | -39.1 | -50.4 |
  | `ij15` | **shaped (ships)** | 10.11 | 7.85 | -2.8 | -2.4 | **-2.2** | **-3.9** | **-9.7** |
  | `ij15` | mean (rejected) | 10.07 | 7.65 | -2.6 | -2.2 | -2.0 | -2.6 | +4.3 |

  Read the last three columns as the thing the field exists to do: the flat word leaves `cam15`
  29-44 dB of hole above 10 kHz and `ij15` 14-50 dB, and the shaped word closes that to 7-19 dB and
  2-10 dB respectively, in the same file size. Read the ES column as the warning: the same move *lowers*
  the fitted score by 0.57 and 0.88 dB, because putting anything where the original had near-nothing
  costs error under a ruler that scores power difference and structurally prefers silence.

  **Filling to the source's own level is not the target, and the `mean` arm is why.** That arm lands
  within 2-6 dB of the source everywhere and even comes out +4.6 dB hot in 18-24 kHz - and it is the
  arm the mask audit throws out: 382,788 of the 612,288 bins it fills sit above their own threshold, the
  worst by +83.8 dB, on `cam15`. The reason "match the source's energy" is not the law is that the
  source's energy in those bands is *under its own masking threshold* in the original, where the
  original's own tonal content hides it. A synthesised noise floor in the same place has nothing
  hiding it. That is the entire difference between `shape` and `mean`, and it is a legality difference,
  not a loudness one.

  What it costs, counted by walking the shipped reader over the shipped file (`_shape_rate.py`, which
  reads the geometry out of the header because the geometry is per file and an earlier version of this
  probe that assumed one priced a file nobody encodes with):

  | track | rate | band width | shape field | share of ch0's frame | p50 | p90 | max | cheapest frame |
  |-------|-----:|-----------|------------:|---------------------:|----:|----:|----:|---------------:|
  | `cam15` | 10.32 kbit/s/ch | 64 bins, 32 bands | **42.4 b/f** | **9.6%** of 440 b/f | 48 | 55 | 62 | 1 bit |
  | `ij15` | 10.11 kbit/s/ch | 64 bins, 32 bands | **44.3 b/f** | **10.3%** of 428 b/f | 48 | 54 | 64 | 1 bit |
  | `cam15` | 132.38 kbit/s/ch | 32 bins, 64 bands | 3.7 b/f | 0.1% of 5713 b/f | 1 | 8 | 44 | 1 bit |
  | `ij15` | 127.53 kbit/s/ch | 32 bins, 64 bands | 18.0 b/f | 0.3% of 5521 b/f | 8 | 57 | 135 | 1 bit |

  No frame pays nothing, on either track or rate: the flag bit is spent as soon as a run in the region
  is touched, and `cam15` has 12.1 lit bands per frame at 10 kbit/s. At that rate this is not a
  rounding error, it is a tenth of the channel's bits. The number this file used to carry - 21.8 b/f on
  `cam15`, 27.5 on `ij15` - was measured under a different geometry in both directions at once: the
  region was the bands above 14 kHz, which at the 16-bin width of the time is 53 bands, and one word
  covered 16 of them; the shipped region is the bands above 2 kHz, which at 64 bins is 29 bands, and one
  word covers 4. Fewer bands to talk about, 7.2 words across a full run instead of 3.3, and a mask
  ceiling between the two that did not exist when the old number was taken. What each of those
  contributes has not been separated, so the honest statement is that the field costs about twice what
  this file said it cost, measured on files the current encoder writes, and the old figure is retired
  rather than corrected.

  **What the three rulers vote.** Fitted ES votes against it: -0.57 dB on `cam15` and -0.88 dB on
  `ij15`, in the direction that rewards silence. The audible ledger barely moves and cannot see the
  region it is being asked about:
  -44.2 dB with the flat word against -43.5 dB shaped on `cam15`, -59.1 against -57.8 on `ij15`, with
  the share of error power clearing the mask going 61.4% → 63.9% and 44.8% → 48.4%, and the ledger
  sitting at -44 / -59 dB overall because it is dominated by 0-10 kHz. EAR votes for it, by 5.5 and 6.0
  dB - and the control arm in the "Rulers" section puts EAR's ranking on the same axis as loudness, so
  that vote is not evidence either. Which leaves the mask audit, the only one of the four that gives a
  qualified answer: it fills a hole nothing else reaches, and it does so 20-26% of the time over the
  ceiling the flat word never crosses.

  So this is a shipped default with a measured price and a measured violation, and the ear-decision is
  still open. `listening/cam15_shape_{flat,blk16,bins}.wav` describes the retired geometry - a 14 kHz
  region with 16-band words - and `_listen_shape.py` is marked RETIRED for that reason.
  `_listen_fill.py` cuts the same A/B through the two CLIs on the geometry that ships, four arms
  (`off`, `flat`, `shape`, `loud`), and the wav a listener plays is the wav the tables above read. It
  has been run; nobody has listened yet. Until someone does, "on by default" is a decision this repo
  made on the strength of the level table above and not of listening.

  Shape and the sparse hits layer buy different currencies and do not rank against each other. The
  hits arm bought the *positions* of sines that really are above the mask, and on `cam15` that was
  cheap for what it is: 14.6 b/f for 25 dB of treble content. It is also per-frame material - `ij15`
  barely offers any hits at all, because there is nothing there to place - and its `m=1` row decodes
  3 dB hot of the source because every hit is given the same magnitude. Shape needs no content to
  exist, so it works on both tracks. Neither is a substitute: a floor is not a position, and positions
  are not a floor.

- **Band width is an ES preference, not a quality one, and EAR disagrees with it.** At a matched
  24.5 kbit/s per channel, real encodes and real decodes, 15 s of two tracks:

  | track | width | ES (fit) | EAR | worst cam | exposed |
  |---|--:|--:|--:|--:|--:|
  | `cat15` | 16 | 28.5 | 0.02 | 0.93 | 1.3% |
  | `cat15` | 32 | 34.6 | 0.01 | 3.96 | 1.8% |
  | `cat15` | 64 | 38.6 | 0.01 | 4.86 | 3.0% |
  | `soup15` | 16 | 13.7 | 1.94 | 19.44 | 15.3% |
  | `soup15` | 32 | 15.5 | 1.88 | 18.02 | 15.2% |
  | `soup15` | 64 | 16.6 | 2.06 | 17.44 | 16.8% |

  ES rises 10 dB on `cat15` for the same rate. EAR's mean does not move at all, and the two
  columns that could show a cost go the other way: `cat15`'s worst cam opens from 0.93 to
  4.86 dB past the JND, and its exposed share more than doubles. Wide bands buy ES by making
  every bin in the band pay for its loudest bin, which lands the extra resolution in bins that
  were already hidden. That is the same artifact the fill table shows from the other direction.

  The default is in this trade-off on purpose, and the name is easy to read backwards.
  `auto_width` returns `BAND_NARROW` = 64 *bins* below 853 b/f and `BAND_AUTO` = 32 above it, so
  `--bitrate 16` writes 64-bin bands (32 of them) and `--bitrate 24` writes 32-bin bands (64 of
  them) - narrow means fewer bands, not smaller bins. It is there because the count field is what
  the flat grid cannot amortise: the same 15 s of `cat` bills 205.1 b/f of counts at 16 bins, 97.3
  at 32, 49.3 at 64, and 27.5 at 128, all at budget 1024, so a wide grid at 16 kbit/s is not an
  aesthetic preference, it is how the side info stays affordable. Under the audible ruler that
  economy is not free, either: at 16 kbit/s `cat` scores 35.3 dB with 32-bin bands and 34.4 with 64,
  and `soup` 17.2 against 17.0. So the low-rate default spends about 0.2 to 0.9 dB of audible
  quality to buy those bits back, which is a fair trade and not a bug, and the 64-bin rows above are
  what `--bitrate 16` actually writes.
- **The ES column is flat against rate, which is the same finding as the row above and why the
  probes now print two rulers.** On `cat`, `uniform16` reports 28.22 dB at 33 kbit/s and 28.22 dB
  at 129 kbit/s, and `rate_curve.py` shows the shipped file holding 27.91 dB from 28 to 85 kbit/s,
  while the audible column gains 18 dB across the same span. A ratio metric that cannot tell
  33 kbit/s from 129 kbit/s is not measuring the file. `_erb_ceiling_probe.py` prints the residual
  split behind it: above some point a layout's ES is set by the bins it zeroes, not by the bits it
  spends, so extra budget moves the number zero times and all the motion is in bins under the mask.
- **ERB-spaced bands ship behind `--erb-bands`, opt-in, worth about 1-2 dB at 24-32 kbit/s and a
  wash above.** The edges come from `sr` and `n2` alone (38 bands, 6 to 64 bins, `dz=3` ERB-rate
  steps at 48 kHz / n2=4096, floors `minw=2`, cap `maxw=64`), so the whole layout is one header
  bit: bit 9, `ERB_FLAG = 512`, because 32 and 64 were already spent on `SHAPE_BLOCK_SHIFT`.
  Per-band widths are re-derived by both tools and never sent, the ragged stack is a no-op to the
  flat grid, and a header with the bit clear is byte-identical to the pre-flag encoder on every
  config tried (mono and stereo, budget and bitrate, fixed and auto width, fill modes). That is
  what `perf_check.py` would normally bless; this checkout lacks `bench20.wav` so it cannot run,
  and the check that ran instead is the worktree diff.

  What the geometry buys was re-measured end to end through both CLIs, rate-matched by file bytes,
  on raw bins with no fill, no shape and no mid/side. That table is a band-only comparison; the
  ragged mid/side path was added later and is described below.
  Audible-error dB, higher better, the shipping 32-bin grid against ERB:

  | clip | rate | uniform32 | ERB | delta |
  |---|--:|--:|--:|--:|
  | `cat15` | 24 kbit/s | 45.7 | **47.9** | +2.2 |
  | `cat15` | 32 kbit/s | 54.0 | **55.2** | +1.2 |
  | `cat15` | 64 kbit/s | **63.8** | 63.4 | -0.4 |
  | `soup15` | 24 kbit/s | 13.6 | **13.8** | +0.2 |
  | `soup15` | 32 kbit/s | **17.1** | 15.9 | -1.2 |
  | `soup15` | 64 kbit/s | 19.8 | **20.5** | +0.7 |

  The probe's +3.1/+2.9 dB on `cat` was a one-channel in-process measurement against its own rate
  model; through the shipping container it is +2.2 and +1.2. Plain ES moves by under a dB across
  these rows and ranks nothing, which is the flatness the ruler entry above describes.
  `_erb_ship_measure.py` re-runs exactly these numbers.

  **The ragged grid now carries mid/side.** `ms_mask`, `ms_rotate`, and `ms_unrotate` take the
  file's `edges`/`widths` instead of assuming one width; `ms_mask` pools each band's own bins and
  the stream encodes `ceil(nbands / MS_GROUP)` groups, so the final group may be short (38 ERB
  bands -> ten groups, tail two bands, 12 mask bits). `_ms_fold`/`read_ms` accept that partial tail,
  the decoder derives the same geometry from `ERB_FLAG`, and `test_stream.py` covers the ragged
  mask, the partial group, and rotate/unrotate; `test_roundtrip.py` adds an `--erb-bands --ms`
  end-to-end arm through both CLIs. The geometry is still opt-in: the earlier table was measured
  without mid/side, and it has not been listened to against flat+MS on the same material, so
  flat+MS stays the default and the ERB grid is available with or without `--ms` while ears
  decide. Nothing here has been listened to by a human yet.

   One thing worth knowing before anyone reaches for the geometry's own dial. The bands stop growing
   at `ERB_MAXW = 64` bins, which is `BAND_MAX = st._PVQ_N`, so the layout is ERB-shaped to about
   3.3 kHz and a uniform 64-bin grid above that - 750 Hz bands at 15 kHz, where one ERB is closer to
   1.9 kHz, so one band spans 0.45 of it. Probing the cap anyway, at 128 and 192 bins, moved nothing
   that holds: `cat15` 24k gained 0.1 dB, `cat15` 32k lost 1.0 dB, `soup15` moved about a dB in each
   direction at the same rate, non-monotonic in the cap. The truncation is not where the geometry earns
   its keep, and raising it costs more than it looks: ERB geometry is derived from `sr` and `n2` alone
   today, which is what makes it one bit, and a different cap is not derivable - a file written under
   128 would decode against 64 without the header saying so.

- **Mid/side is a decision, not a rule.** Which four-band groups rotate is picked by a
  rate/distortion search over the encoder's own reconstruction and field bits, seeded from the old
  quiet-band rule and improved by coordinate descent over groups (two sweeps, converging in one on
  everything tried). The grammar is untouched, which is the point: a group is still one bit, still
  written by `write_ms`, still priced by `_mask_bits`, and the decoder cannot tell whether the
  choice was made by a rule or by a search. The objective is `D_MDCT + λ·bits` with
  `lam_factor = 2.0`; under `--bitrate` the heuristic mask is priced once first, because the search
  needs a budget to spend, and then the final mask is re-solved against that budget.

  Through both CLIs on 15 s stereo files, gain-fitted ES, RDO first and the quiet-band rule second:

  | file | 24 kbit/s | 64 kbit/s |
  |---|--:|--:|
  | `_soup15` | **16.71** / 16.26 | **17.58** / 17.01 |
  | `_cat15` | **34.93** / 34.65 | **35.24** / 34.66 |
  | `_cat15hf` | **13.66** / 13.11 | **20.67** / 20.22 |

  Every cell moved in the right direction, +0.28 to +0.59 dB, and no cell had to be defended as
  "within noise". What it costs is encoder wall time: 40 to 54 s per 15 s stereo file against 9 to
  11 s, because each candidate mask reconstructs the frame to be scored. The decoder pays nothing,
  which is the trade this codec takes - decoding is the side that ships. `--ms-heuristic` writes the
  old rule, `--no-ms` writes the previous stereo bitstream, and `test_roundtrip.py` runs all three
  through both CLIs; `test_stream.py` checks the group helpers against the stream's own grouping on
  both grids, ragged tail included. Nobody has listened to RDO against the heuristic yet.

- **Cross-frame bit allocation ships behind `--reservoir`, off, and it is worth about +4 dB at
  12 kbit/s and nothing at all at 64.** Two separate claims, both measured. First the format
  question, because it decides the design: the
  header's plane count is not read during reconstruction. Patching a real file's budget word from
  343 to 3767, payload left byte-identical, decodes to identical samples - `read_frame` recovers
  each band's depth from the frame's own counts, so per-frame plane counts are already legal and a
  reservoir is an encoder change and not a header flag. Then the size of the prize, by
  `_reservoir_model.py`, which runs the same auction `allocate` runs for depth, `frame_costs`'
  mantissa law for bits (including the writer's rule that a zero-depth band is free) and the
  quantiser's own error law, and compares one budget for the file against a budget per frame chosen
  as the convex hull of each frame's (bits, error) points, spent by marginal utility:

  | file | 24 kbit/s | 64 kbit/s | spread at 24 kbit/s (p95 / p5) |
  |---|--:|--:|--:|
  | `_cat15` | **+2.54 dB** | +0.02 dB | 1596 / 0 b/f |
  | `_soup15` | **+2.40 dB** | +0.23 dB | 2147 / 0 b/f |
  | `_cat15hf` | +0.99 dB | **+1.48 dB** | 1506 / 110 b/f |

  Read those as ceilings and not as wins, for two reasons that cut the same way: the per-frame arm is
  the convexified optimum with a perfect reservoir and no buffer model, and the rate it spends is
  mantissas only, so the operating point sits about 15% deep of the shipping file. A Lagrange
  multiplier is the wrong tool for that curve for the same reason it is wrong here: the points are
  quantised, so a frame jumps from spend everything to spend nothing inside one value of it and the
  target is never landed.

  **The ugliest cell in that table is not the prize, and that is measured.** The per-frame arm hands
  *zero* planes to the fifth percentile of frames on `_cat15` and `_soup15`, which reads like the
  whole gain is just refusing to pay for silence. So the model was run with a floor: every frame must
  be bought at least that fraction of the mean frame's bits, and the hull is cut to start above it.
  Same total, same arithmetic, rate matched to the bit, and the gain is nowhere near the free frames:

  | floor: every frame gets ≥ | 0, nothing guaranteed | 0.25 × mean | 0.5 × mean |
  |---|--:|--:|--:|
  | `_cat15` | +2.54 | +2.54 | +2.50 |
  | `_soup15` | +2.40 | +2.15 | +1.79 |
  | `_cat15hf` | +0.99 | +0.91 | +0.76 |

  At a quarter of the mean the gain is unchanged; at half it gives back 0.05 to 0.6 dB. So a
  reservoir does not need the right to starve frames to earn its keep, which is the difference between
  an arithmetic curiosity and something buildable. Two things the floor did expose, both worth knowing
  before anyone writes code. Guaranteeing the mean to every frame does not fit the budget: the 1.0
  floor buys 10 to 22% more bits than the file has, so its numbers (+1.20 / +1.10 / -0.01 dB at 1021 /
  1123 / 946 b/f against a 871 / 917 / 863 budget) are an overspend and not a rate-matched result. And
  23 of `_cat15`'s 353 frames, and 26 of `_soup15`'s, have a hull with exactly one point: every band
  closed, so there is no purchasable option to guarantee and no amount of budget changes their error.
  Those frames are not cheap, they are unreachable, and a reservoir helps them in neither arm.

  **The first version of this table read +0.96/+1.22/+0.17 and it was understating the prize, by the
  same geometry bug two other probes are described for in this file.** It called `geometry` with a
  width and then read `enc.WIDTH` back, got the module's 16, and priced 128 bands where the encoder
  writes 64. Pinning the width back to 16 reproduces those three numbers exactly, so nothing else was
  different. But the obvious explanation is false, and the control run says so: a reservoir spends
  spread, and the spread is *the same* either way - `_cat15` reaches 1595 b/f at p95 with 32-bin bands
  against 1613 with 16, and both give a free frame at p5. So the frames were no more uneven in bits
  than they had been, which means the win is not in how unevenly the file divides up.

  What moved is the error side of the ledger. At a fixed plane count the same frame lands 3.2 dB
  higher with wide bands (uniform arm 34.87 against 31.66), while the per-frame arm rises 5.6 dB on
  the same clip (37.41 against 31.84). A band's depth is a `max` over the bins in it, so a wider band makes the
  error a frame gets at a given budget depend much more sharply on whether that budget crossed the
  bin that dominates it - for the frames that need more it costs a whole band, for the ones that need
  less it is free. The uniform arm pays that step on every frame; the hull does not, because it chose
  the frame and the budget together. That is the reason the prize doubled, and it is worth writing
  down that it was measured and not derived, because the shape of the argument says the opposite.

  The fix also takes away a conclusion that was doing work elsewhere. `_cat15hf` at 64 kbit/s gains
  1.48 dB, so "there is nothing to win at high rate" was a 16-bin artifact and not a flat
  rate-distortion curve; `_cat15` at 64 kbit/s still gains nothing, so the shape is fixture-dependent
  and not a rate story.

  **It is built now, as `--reservoir`.** The dial is one price charged to the whole file, bisected
  against the same `_price_bpf` the flat search prices against, and a frame buys planes for as long as
  its own prices clear it; `r3.plane_counts` turns that price into one plane count per frame, which is
  grammar the count field already has, so `read_frame` and the header do not change. The rate control
  has to price the file and not a count, because spreading the counts changes what the count field
  costs. `--reservoir-floor`, default 1 plane, is not decoration: a frame that can buy nothing and has
  nothing live to fold decodes to silence, which `_zero_plane_check.py` measured by writing an entire
  file at zero planes and getting -240 dBFS back rather than hiss. What it costs, landed through the
  CLI on the shipping flags (fill, shape, fold, mid/side by rate/distortion, all three fixtures are
  15 s stereo, ES from the encoder's own convention):

  | file | kbit/s | flat | reservoir | Δ ES | bytes | rate error |
  |---|--:|--:|--:|--:|--:|--:|
  | `_cat15` | 12 | 32.876 | 36.811 | **+3.94** | 45,053 → 45,317 | +0.58% |
  | `_cat15` | 24 | 34.927 | 34.936 | +0.01 | 90,340 → 90,519 | +0.21% |
  | `_cat15` | 64 | 35.243 | 35.243 | +0.00 | 240,973 → 241,226 | +0.11% |
  | `_soup15` | 12 | 12.588 | 16.142 | **+3.55** | 45,105 → 45,431 | +0.67% |
  | `_soup15` | 24 | 16.705 | 17.344 | +0.64 | 90,281 → 90,779 | +0.58% |
  | `_soup15` | 64 | 17.575 | 17.578 | +0.00 | 240,953 → 241,523 | +0.23% |

  Three things that table says which the model did not. The gain is led by rate and modulated by
  fixture: about 4 dB at 12 kbit/s on both clips measured there, +1.72 dB on `_cat15hf` at 24 (the
  mid/side arm, below), +0.64 dB on `_soup15` at 24, +0.01 on `_cat15` at 24, and exactly nothing in
  any 64 kbit/s cell, where every frame can already buy what it needs and a price with no floor has
  nothing to refuse. The spread files run 0.1 to 0.7% bigger at the same stated rate, because
  per-frame counts are wider to state than one constant, and the bisection prices that and lands it,
  so it is a tax and not an overspend. And the model's own headline cell is wrong: `_cat15hf` at
  64 kbit/s promised +1.48 and the file delivers +0.00, so the +2.5 dB above is a ceiling on paper,
  and it is the one number here that should not be quoted from `_reservoir_model.py` again.

  **The flat cell on `cat15` is not a small gain, it is a substitution.** Measured on a mono downmix
  that cell gained +1.11 dB; measured as a real stereo file it gains +0.01, and the control run says
  what happened to the difference:

  | file | kbit/s | mid/side | flat | reservoir | Δ ES |
  |---|--:|:--|--:|--:|--:|
  | `_cat15` | 24 | on | 34.927 | 34.936 | +0.01 |
  | `_cat15` | 24 | off | 33.373 | 34.408 | +1.04 |
  | `_cat15` | 64 | on | 35.243 | 35.243 | +0.00 |
  | `_cat15` | 64 | off | 34.536 | 34.539 | +0.00 |
  | `_cat15hf` | 24 | on | 13.659 | 15.384 | **+1.72** |
  | `_cat15hf` | 24 | off | 10.635 | 11.707 | +1.07 |

  Turn mid/side off and the reservoir earns +1.04 dB on `_cat15`, while mid/side alone earns +1.55 dB
  in that cell. So on that file they are one economy seen from two axes, and quoting +3.94 dB at
  12 kbit/s together with +1.04 at 24 would double-count it. On `_cat15hf` they compose instead: +1.72
  on top of mid/side, more than the +1.07 without it. That mid/side's channel axis is the *reason* the
  frame axis is redundant on `cat15` is inference; what is measured is only that they substitute in
  one cell and stack in another.

  Flag off writes the same bytes as before the change - the same `_cat15.wav` at 24 kbit/s hashes to
  `AB64C67E…42FE` on both trees, 90,340 B - and a spread file decodes identically under
  `RSC3_NO_JIT=1`. `test_roundtrip.py` runs one reservoir arm so a count field that moves frame to
  frame is exercised through both CLIs, and the header's budget word on a spread file is the mean of
  the counts, so a file still states its own worth to anything that reads only the header. What is
  still open is the part the numbers cannot see: nobody has listened to it, and the per-frame error
  distribution has not been measured in the coefficient domain, so how many frames a spread costs
  more than the file mean reports is not known.

- **ERB now combines with `--pvq`, and the pyramid is where the ragged grid pays most.** A pyramid
  is bought in codebooks sized by the bins a pulse can sit in, so the flat grid's fixed width was
  the shape field's ceiling: a 6-bin band ranked in a 32-bin codebook pays index bits for 26 bins
  that cannot carry energy. The tables were already indexed per band; what moved was the placer
  (grouped by bin count), the derived-count tables, the index widths in the reader and the rate
  model. Same headers, no new bits. Audible-error dB, raw bins, no MS, rate-matched:

  | arm | `cat15` 24k | 32k | 64k | `soup15` 24k | 64k |
  |---|--:|--:|--:|--:|--:|
  | uniform scalar | 45.7 | 54.0 | **63.8** | 13.6 | 19.8 |
  | ERB scalar | **47.9** | **55.2** | 63.4 | **13.8** | **20.5** |
  | uniform + pyramid | 32.5 | 32.6 | 32.7 | 16.2 | 21.9 |
  | ERB + pyramid | 41.3 | 43.5 | 45.7 | 12.5 | 20.5 |
  | uniform + pyramid + refine | 33.2 | 33.3 | 33.3 | 15.6 | **22.2** |
  | ERB + pyramid + refine | 42.2 | 44.5 | 46.6 | 13.1 | 21.7 |

  The ragged grid lifts the pyramid by 9 to 13 dB on tonal material, which is the claim: the
  geometry is worth most exactly where the old codebook geometry was lying. It loses to scalar on
  `cat15` because per-bin mantissas simply beat shapes on tones, and to flat+pyramid on `soup15`
  by about 1 dB, which is the shape of a wash. Both grammars - derived counts and gamma counts -
  round-trip through both CLIs; `test_stream.py` checks the model against the writer to the bit,
  and the flat pyramid streams are byte-identical to the pre-pair encoder on 12 configs.

- **`--pvq-refine` closes the loop on placement, and the loop is free to the format.** The placer
  climbs `(x·y)²/(y·y)` one greedy pulse at a time, and with the gain fixed that score is not a
  heuristic: it is the exact band MSE. A greedy argmax step is optimal for the step, not for the
  vector it leaves behind - two mid bins beating one high bin is exactly what a one-step climb
  misses. Refinement moves whole pulses (never cancelling a pair, so `sum(abs(y))` stays the K
  the depth names, so the derived counts stay honest) until the score stops improving, on both
  grids. The field grammar is untouched: the same widths, so the same bytes for a given set of
  claims, and a decoder that has never seen the word refine reads the file unchanged. Rate-
  matched, raw bins: +0.9 to +1.0 dB on `cat15` for both grids, +1.2 dB on `soup15` at 64k;
  two cells (flat `soup15` 24k, ERB `soup15` 32k) came out 0.3-0.6 dB down, which is the honest
  shape of a local search whose error reshuffles across the mask on noise-like material. The
  encoder gets slower; the decoder never learns it happened.

- **ERB-domain masking ships behind `--erb-mask`, opt-in, and the hybrid now wins on most
  material instead of losing on tones.** The band model has no absolute floor: per mask band
  (1 ERB wide, `dz=1`, separate from the coding grid) it computes excitation, spreads it
  asymmetrically (10 dB/ERB upward, 25 down, Glasberg-Moore), and offsets tonal bands +3 dB and
  noisy bands -3 dB by spectral flatness of the band itself. The pure band threshold lost on
  tonal material because every band is a masker and closes its neighbours; the shipping
  `--erb-mask` now takes the higher of that model and the bin mask shifted by
  `MASK_HYBRID_BIN_DB = 6.0` (`max(mask_db_erb, mask_db + 6 dB)`, in `rsc3_codec.py`), so flat
  noise keeps the band model while local peaks keep the bin model's maskers. The +6 dB is the
  measured calibration of the bin threshold under that comparison, not a volume control: the
  pure band model is still available as `mask_db_erb(..., blend_bin_db=None)` and `_mask_gate.py`
  checks its kernel against a hand loop and checks the hybrid composition on every bin. Nothing
  reaches the decoder: decisions land in `b`, no header bit, and with the flag off every one of
  12 configs (both fixtures, budget and bitrate, flat and ERB, with and without pyramids) is
  byte-identical to `1937fcb` - the accepted substitute for the `bench20.wav` this checkout
  lacks, same as the `--erb-bands` entry. `test_roundtrip.py` carries a new `-pvq-mask` arm: a
  stream encoded under the model, read by a decoder that was never told about it, decodes
  bit-identically.

  Rate-matched scalar 24 kbit/s (1024 b/f), mono, ERB geometry, no fill/shape, EAR diagnostic
  (lower better; the ear is the arbiter, not EAR):

  | mask | `cat15` | `soup15` | `cat15hf` |
  |---|--:|--:|--:|
  | bin | 0.366 | 6.950 | 8.249 |
  | pure band | 0.409 | 7.196 | 8.117 |
  | hybrid `max(band, bin+6 dB)` | **0.128** | **6.036** | **8.025** |

  On ten 15 s excerpts at the same rate the hybrid improves 8 of 10 against bin (for example
  `cat15` x0.35, `soup15` x0.87, `cat` x0.95, `no` x0.93, `soup` x0.87); `pix` (x1.03) and
  `sneeze` (x1.01) are the two small regressions to listen for. Listening A/B files are in the
  gitignored `listening/mask_*` (bin vs hybrid on `_cat15`, `_soup15`, `_cat15hf`); they have not
  been listened to by a human yet. Why the pure band model loses on tones is measured rather than
  guessed (`_probe_thr.py`, `_probe_floor.py`): it lifts the median threshold +57.6 dB over the
  bin model and closes 84% of bands against 24%; every band masking every other band closes quiet
  neighbours the bin model would still buy, which is why the hybrid keeps the local bin maskers.

  Not default, on purpose: the flag-off byte check proves the old bin files are the old files,
  and the two small regressions above ask for ears before this moves the default. Under shipping
  defaults (flat + MS) nothing has moved.

  One dial loosens this model, read from a module constant like `--temporal-mask` and off by
  default: `--erb-open DB` caps any band's threshold at `band_power − DB`, so a band with signal
  in it keeps a ladder step no masker may close. The second dial was `--erb-spl SPL`, and it went
  out with the floor it moved; the rows below that used it stand as the measurements they were and
  are no longer reproducible. The probe said the tonal loss was half skirt and half floor, so this
  is what each half was worth,
  `cat15`/`soup15` erb scalar at 24 kbit/s, `--no-ms`, audible dB higher better, rates as written:

  | arm | `cat15` | `soup15` |
  |---|--:|--:|
  | ERB, bin mask (the reference) | 46.8 @ 49.6 | 12.2 @ 47.1 |
  | ERB mask, shipped params | 36.1 @ 50.4 | 12.3 @ 45.4 |
  | + `--erb-open 18` | 36.7 @ 51.8 | 12.3 @ 45.7 |
  | + a floor 20 dB higher (then `--erb-spl 116`; the arm is retired with the floor) | 39.1 @ 49.8 | 12.2 @ 47.5 |
  | + both (retired) | **40.1** @ 50.8 | 11.7 @ 47.9 |

  The floor is where the money was, +3 dB on its own, and the ladder cap buys about half a dB. The
  shape of the deal is the last row, and it is worth reading even though the floor that produced it
  is gone: on tonal material loosening recovers four dB and still sits six behind the bin model,
  while on noise-like material it costs about two thirds of a dB, which is the price of not
  over-hiding. Nothing about the dial reaches the file: `test_roundtrip`'s `-pvq-mask-loose` arm
  re-encodes under it and the same decoder that knows neither reads the stream, ES equal to
  0.01 dB. `test_stream` stays green, and with the dial unset the tree is byte-identical to
  `0b83593` across 12 configs including the mask arms.

- **The absolute threshold is gone, including the last form of it, and the argument for removing
  it is a measurement and not a preference.** `ath_dbfs` used to be the floor under the band mask:
  first the ISO-226-shaped table `_ref_codec.py` still carries, then the curve that table was
  approximating, `ATH(f) = 3.64 x^-0.8 - 6.5 exp(-0.6 (x - 3.3)^2) + 1e-3 x^4` dB SPL in x kHz,
  measured on listeners in their twenties with no age correction. It never did anything else - only
  the erb branch of `threshold_dbfs` ever read it, so the bin mask and the blind arm were never
  touched and the whole argument lived inside one flag. It is deleted now, along with
  `ATH_FIT_CEIL`, `ATH_FIT_KNEE`, `ERB_SPL_REF` and `--erb-spl`, which had nothing left to move.
  `threshold_dbfs(..., psycho="erb")` is `mask_db_erb` and nothing else: a band closes because a
  louder band sits near it, never because of a loudness scale.

  The reason is the last term. `1e-3 x^4` overtakes `3.64 x^-0.8` at 5.52 kHz and runs away without
  limit past about 11 kHz, so the curve's authority over the top octaves came from an extrapolation
  that measured nothing. Against ISO 389-7's reference thresholds - read out of a calibration
  paper's reproduction rather than the ISO document, from the binaural-free-field column and not
  its lowest column, so "at or below hearing" is the least severe reading available and that whole
  paragraph is inferred and labelled - the fit crosses above audibility near 10.65 kHz and ends
  26 dB high by 16 kHz. Two commits tried to bound it: holding the frequency *argument* flat above
  16 kHz (`ATH_FIT_HI`), then capping the *value* at 12 dB SPL above the knee. 12 was chosen on the
  standard and not the ruler, because it is the highest flat level that sits at or below hearing at
  every point from 8 to 18 kHz, where the standard runs 12.3 to 73.2 dB SPL; 32 dB costs 1.1% of
  rate for 0.01 dB and is still above hearing at five of the eleven points, so 32 was never free,
  only cheap.

  Both caps measured neutral, and the mechanism is the finding, because it travels: the threshold
  is a **legality** test, `legal = (thr < level) & (A > thr)`, and the waterfill spends by **rank**.
  Taking a floor out turns bins from illegal into legal and buys them nothing unless their price -
  the band's own level, one step up - also clears the frame's cutoff. `_price_probe.py` reads this
  in the encoder's own arithmetic: on `cat15hf`, 40.3% of the bins past 10 kHz go newly legal under
  the capped floor, and at 16, 64 and 256 b/f the number actually bought is **0.00%**. That is also
  why moving the cap from 12 to 32 dB, and why six ceilings including one that puts 20-24 kHz at
  +138 dBFS, write the same file. A threshold is a list of which bins are allowed to exist, and in
  a rate-limited frame the rank cut does the spending. The same shape is why sweeping the mask's own
  strength came out flat.

  Taking the floor out is not the same as capping it, and that is where the numbers changed hands.
  `_ab_tree.py` walks the same fixtures through two checkouts.

  | fixture | equal budget: this tree / capped floor, at 16 / 64 / 256 / 1024 b/f | at the other arm's bitrate |
  |--:|--:|--:|
  | `cat15hf` | 5.5 / 5.8, 11.1 / 11.8, 39.1 / 41.7, 205 / 201 kbit/s | 25.09 vs 23.27 dB (**+1.8**) |
  | `soup15` | 5.1 / 5.5, 13.0 / 13.2, 45.4 / 43.1, 165 / 134 kbit/s | 20.27 vs 19.53 dB (**+0.7**) |
  | `cat15` | 5.6 / 5.6, 14.5 / 14.6, 73.2 / 62.8, 171.8 / 64.3 kbit/s | 41.48 vs 37.37 dB (**+4.1**) |

  At matched bitrate the floor was costing quality: +1.8 dB on HF material, +0.7 on noise, +4.1 on
  the tonal fixture, all at 99.9-100.0% of the bits. That is a different result from the cap's
  ±0.2 dB, and the difference is what the floor was doing below the plateau, closing bins the rank
  cut would have bought anyway.

  Two things follow, and neither is flattering. The first is that **the budget curve is no longer
  flat where it used to be**: `cat15` at 1024 b/f writes 171.8 kbit/s where the capped floor wrote
  64.3. Legality was bounding spending, and with the floor gone the budget is the only brake, so
  past what used to be the plateau the rate runs away on content that has nothing in it. The rate
  search still converges - the last column is how it is measured - but any `--budget` claim on
  HF-dead material is now budget-sensitive further out than this file's tables assume. The second is
  that the gain is scored by `audible_db`, which weighs the residual against the *bin* mask of the
  original. That instrument is untouched, and that is now a checked claim rather than a hope: the
  same input through both trees returns bit-identical thresholds on the bin and blind paths and
  differs only on erb (`_ruler_check.py`). A gain measured under a ruler that cannot see
  sub-threshold bits is a real gain, but it also means the extra bits it cost are invisible to the
  score, which is why the matched-bitrate column is the only honest one here.

  The fixture lesson survives unchanged, and is still the reason to distrust old HF numbers:
  `_cat15.wav` is `cat.wav`'s first 15 s and that window is dead above about 12 kHz - loudest bin
  in 16-18 kHz is −97 dBFS - so an eleven-decibel threshold move there is a null by construction,
  and so is every other HF move measured the same way in this file. The other 225 s are not dead:
  16-18 kHz peaks at −47 dBFS and sits near −62 dBFS per second. `cat15hf` is that, cut to 15 s
  (starts at 210 s, gitignored, `_make_bright.py` rebuilds it byte-identically), and it is still
  the fixture an HF claim has to be run against.

  Gates, and what they cost. `--erb-mask` is off by default and the floor was only ever read under
  it, so 15 cells of mask-off encode - three fixtures, five budgets - come back byte-identical
  against the previous tree, which is what `_flagoff_gate.py` proves instead of asserting; the last
  run came back 0 of 15. The two probes that used to patch `ATH_FIT_CEIL` were rewritten rather
  than deleted, because both measured the mechanism and not the curve. `test_stream` is green,
  `test_roundtrip` is clean but INCOMPLETE on the substitute fixture, which is the accepted form and
  not a pass, and its `-pvq-mask-loose` arm now runs `--erb-open` only. `perf_check.py` still cannot
   run: this checkout lacks `bench20.wav`. Nobody had listened to any of this when the +4.1
   dB was quoted, and the first listening on that arm was the 240 s `cat.wav` run below, which
   found a level bug rather than a quality claim. That is why the same table is now quoted
   with a level column beside it.

- **The absolute threshold's removal turned up a bug older than the mask, and the bug is what
  listening found.** The first listening on any mask arm was the shipping arm on 240 s of `cat.wav`
  at 32 kbit/s, and it came back as "a weird tone at the start that made me go deaf". That was a
  bug report and not a preference. The file's own line said `output peak +21.67 dBFS playback gain
  -21.67 dB`; the decode peaks at +0.00 dBFS at sample 3071 (64 ms) where the source is digital
  zero, and the first half-second of it measures −16 dBFS RMS against a source at −240. Everything
  real in the file sits about 21 dB below the artifact, which is what the stored gain did to it.

  The mechanism is a comparison between two numerical guards, and no signal in it. `band_bits`
  prices a pyramid band at `20 log10` of its L2 and guards that L2 with `1e-30`, so **an empty band
  reads as −300 dBFS**. A mask with no floor under it answers its own `1e-30` power clamp, and
  lands near −308 where there is nothing at all. The legality test is
  `legal = (thr < level) & (A > thr)`, so the band is legal: −300 > −308. In a frame with nothing
  better on offer the rank cut spends its planes on bands that contain nothing, and `_choose_bands`
  then finds `energy == 0`, marks the row not live, leaves the exponent at **0**, and pays the
  band `q = 2**(b-1)` anyway; the placer's fallback `y[sum(y)==0, 0] = 1` puts one pulse there, and
  `q * 2**(E-b)` comes out at exactly 1/2.

  `_silence_probe.py` runs this as a gate, this tree against the tree that shipped the bug
  (`RSC_PREV=a444d35`), on `_cat15.wav`, and the two columns disagree about everything:

  | arm, 32 kbit/s | this tree | `a444d35` |
  |---|---|---|
  | erb mask, shipping flags | 65.61 kbit/s total, 41.49 dB, peak −6.1 dBFS, gain +0.0, head −240 dBFS | 64.84 kbit/s, **0.48 dB**, peak **+24.1 dBFS**, gain −24.1 dB, head **+0.0 dBFS** |
  | erb mask, `--erb-open 18` | 64.80 k, 42.55 dB, head −240 | 65.86 k, 0.48 dB, head +0.0 |
  | bin mask (no `--erb-mask`) | 64.80 k, 44.47 dB, head −240 | 64.80 k, 44.47 dB, head −240 |

  Read the middle column as *garbage*, not as loud: the artifact ate every bit of the frame, so the
  arm's own quality number is 0.48 dB, and the rate is only 1% lower. The bin arm is identical in
  both trees, which is the control: it never had this for one reason,
  `max(QUIET_FLOOR_DBFS, mask)` puts −120 in that comparison, and −300 > −120 is false. **The floor
  was not doing loudness work in those frames; it was keeping the encoder's own silence marker below
  the legality test.** That is the honest form of the "no floor" argument now, and it is why the fix
  is a price and not a threshold: `band_bits` puts an empty band at `NO_LEVEL_DB` (-1.0e9), where no
  bit in it can ever win a frame, and the ear-filter share sees a clamped level so an empty band
  cannot drag its filter's rank down. No header change, no bitstream change, and every mask-off path
  is untouched - 15 cells of the flag-off encode against `bd32826` still come back identical,
  0 of 15 differing.

  Then the same command, both trees, on the file that hurt. `_cat15.wav` is the same material and
  shows the same split on a 15 s cut, so this is not about the length of the run - but the run is
  what somebody actually listened to, so it is measured on samples and not on the encoder's word.
  Both trees ran `cat.wav` at 32 kbit/s with the shipping flags, and the check is the decoder's own
  samples: the region that matters is 0.83 s long, and every sample of it is more than one block
  away from anything the source had, which is what separates the allocator from the overlap window.

  | `cat.wav`, 240 s, 32 kbit/s | before-tree `a444d35` | this tree |
  |---|---|---|
  | what the encoder says about level | peak **+21.67 dBFS**, stored gain **−21.67 dB** | peak −0.27 dBFS, stored gain +0.00 (under the ceiling, left alone) |
  | decode peak, and where | +0.0 dBFS at **0.064 s** | −0.3 dBFS at 236.963 s (real content) |
  | the 0.83 s of unreachable silence | +0.0 dBFS | **−240 dBFS** |
  | rate | 67.32 kbit/s total | 69.46 kbit/s total |

  So the artifact was never in the loud material and never in a file that "starts quiet": it is in
  the part of a real clip where the source is digital zero, and it is at the top of the file. After
  the fix the decode's own level matches its source region by region - auditing the 240 s decode
  against the source (1959 silent regions longer than 5 ms, 1.04 s total) finds no region where the
  decoder put sound where the source had none, and the whole-file loudness agrees to 0.3 dB
  (−17.1 dBFS RMS against −16.9). What is left inside those regions is the overlap window ramping
  material in over one block, a property of the transform that is present in every arm, fixed and
  broken alike.

  What this does *not* take back is the matched-bitrate table, which is now measured with a level
  column next to it. `_ab_tree.py` prints the decoded peak and the opening against the source on
  every row, and after the fix the three headline columns are `cat15hf` 25.09 vs 23.27 dB (**+1.82**,
  100.0% of bits), `soup15` 20.27 vs 19.53 (**+0.74**, 100.0%), `cat15` 41.48 vs 37.37 (**+4.11**,
  99.9%), all with the opening at −240 dBFS - true silence, not a quiet tone. So the removal's claim
  survived its own worst bug. It survived it once, on a ruler that was blind to that bug.

  The blindness is worth its own paragraph, because it is how a 30 dB level error read as quality.
  `audible_db` pools: `signal_power / audible_error`, summed over frames. An artifact that lives
  where the source had nothing adds its error to the numerator's denominator while the *loud*
  material elsewhere supplies all the signal power, so a file that is mostly artifact can score
  several dB better than a file that is correct. `cat15`'s +4.1 dB was quoted from exactly such a
  file, whose own ES in that state was −15.67 dB. Two instruments changed so the next one cannot
  hide: every dB column in `_ab_tree.py` now carries a level column, and `_silence_probe.py` walks
  material that starts in silence through both trees and three arms and **exits nonzero** when a
  decode puts sound where the source had none.

- **`budget` is a plane count, not a rate, and that was worth two numbers to write down.** The
  column that a rate search picks is how many bit-planes deep the ranks are allowed to go, and the
  file's bits live mostly in the shape field those planes select - so `budget 38 b/f` next to
  `pvq 1389 b/f` is not a contradiction, it is two different quantities printed side by side, and
  only the second one is money. Measured on `_cat15.wav` (all arms ERB+pyramid+mask, per channel):
  30 planes → 16.55 kbit/s, 34 → 19.46, 36 → 21.01, 38 → 22.71, 40 → 24.21. The field columns do
  add up to the file to the bit (1474 b/f of model against 1475 written on a 20 s stereo clip), so
  the model is not lying about the grammar; it is only a dial, and the cap in
  `plane_budget_for` is `bins * MAX_BITS` = 2048 x 16, which is why a 128 kbit/s run can print
  `budget 32768 b/f`: a target above what planes can buy returns the cap and is corrected afterwards
  against the real payload.

- **The dial was reading the wrong part of the file, and the rate is honest now.** The search fits a
  plane count against a model priced on five runs of 48 frames. The model itself agrees with the
  writer on every frame - the drift check is flush padding only, 4 bits across 240 s - so the error
  was not in the model, it was in the sample: on 240 s of `cat.wav` those 240 frames of 5629
  under-read the mean by **9.6%** (1340 against 1482 b/f/ch), and that is exactly how far
  `--bitrate 32` landed over target. The per-frame distribution is not the culprit either: at 38
  planes the file's own chunks run 908 to 1609 b/f, so the runs were simply sitting in quieter
  neighborhoods. The fix is to price what you are sizing, since pricing is cheap: pricing every frame
  of that file costs 0.5 s per channel, and so `_price_bpf` walks the whole file under a ceiling of
  24576 frames (17 minutes of this geometry) and spreads evenly spaced 1024-frame runs past it. The
  second half of the bug was in the correction that re-solves the target by the ratio of measured
  payload to model: that ratio is now taken on the *same frames* in both halves, because payload off
  a few samples against a model over the whole file measures where the samples happened to fall, not
  what the model thinks, and it put the overshoot right back.

  Landing at a 32 kbit/s target, before and after, on cuts of the same file:

  | `cat.wav` cut | before | after | planes before | planes after |
  |---|---|---|---|---|
  | 15 s | +2.5% | **−0.3%** | 50 | 49 |
  | 60 s | +3.0% | **−0.2%** | 40 | 39 |
  | 240 s | **+8.5%** | **−1.8%** | 38 | 35 |

  It lands under target now by construction: the answer is the largest plane count that stays under
  the target, so one plane of granularity is the residual, and it is bigger at the same target for a
  cheaper file. This is not a neutral change and should not be sold as one: anything quoted at
  `--bitrate N` on long material was carrying the extra bits. The 240 s ES above falls from 12.61 to
  12.02 dB with them, which is the honest form of the same number. The tables in this file were built
  by pricing a plane count directly, so they stand; `_flagoff_gate.py` prices with `--budget` and is
  untouched by all of this. What is left to like is a smarter curve fit, so that one plane of
  granularity is not what a rate target is decided by.


- **A prediction filter made that same dial read the wrong spectrum, and it surfaced as a rate problem
  rather than an error.** `encode_channel` with a filter on quantises the residual
  (`A = st.tns_predict(A, tns)`, and `A_db` recomputed from it) while keeping the level words on the
  audio - which is what the decoder does back. `_field_bits` had no equivalent step: it derived the
  exponents and mantissas from `band_stack(A)` of the audio and added the filter's own field on top.
  So the model charged the filter for its side info and took no credit for the mantissas it deletes,
  billing a file that is never written. Priced at 435 b/f on `_soup15` (15 s stereo, `WIDTH 32`, the
  geometry the CLI derives for this target):

  | arm | model / payload |
  |---|--:|
  | filter off, both channels | **1.000** |
  | filter on, mid | 1.028 |
  | filter on, side | **1.139** |

  The control being exact is the finding: this is not model drift, it is the filter. +47 b/f per frame
  per channel on the mean, spent before the solver even starts, so a run that asked for 24 kbit/s
  wrote this:

  | `_soup15` at `--bitrate 24` | before | after |
  |---|--:|--:|
  | flag-off default | 90,281 B / 24.07 | **90,281 B / 24.07** |
  | `--no-ms` | 90,130 B / 24.02 | **90,130 B / 24.02** |
  | `--tns` | 83,148 B / 22.17 | **90,374 B / 24.10** |
  | `_cat15hf --tns` | 85,646 B / 22.84 | **90,294 B / 24.08** |

  The two flag-off rows are byte-identical, which is the property this change had to have: it is gated
  on a filter being present, so a file with no filter is not re-sized, not re-decided, not re-coded.
  The fix is the residual step and nothing else - price the residual, keep the levels on the audio,
  exactly the split `encode_channel` documents. It is not a syntax change and needs no header flag,
  because per-frame plane counts were always legal: nothing in the grammar moved, only the number that
  chooses them.

  **Why no check caught it, which is the part to remember.** The only place the codec ever holds its
  own model against its own writer is the pyramid probe in `plane_budget_for`, and that sits behind
  `if not pvq: return chosen` - it runs when pyramids run. `--tns` ships with pyramids off, so a
  cross-check that would have caught this was gated behind a flag that is off, on a feature that is
  off. The drift print that every rate number here depends on stayed at 2-7 bits and was right to,
  because it compares payload to cost, and the writer agrees with itself.

  What this takes back out of the file: anything quoted at `--bitrate N` with `--tns` on was landing
  5-8% short of what it said, so those arms were not rate matched and their quality deltas were not
  comparable deltas. Pairs made by byte-matching were safe already - matching a byte count does not
  care what the model thinks - which is why `_tns_ab.py`'s table survived this and the CLI arms did
  not. Re-measured through both CLIs at a rate both arms got, `--tns` lands 0.37 to 1.70 dB *under*
  the flag-off arm on fitted ES at 24 kbit/s across `_cat15`, `_cat15hf` and `_soup15`, so the flag
  stays off on the metric case as well as on the one that still needs a listener.


- **Silence is now an assertion, and it needed one.** `test_roundtrip.py` got a `-lead` case: the
  fixture with 1.5 s of digital silence in front of it, encoded on the erb/pyramid arm and checked
  for staying silent to −80 dBFS. Whether that case is worth its runtime was measured and not
  assumed - the same encode under the old price puts **+24.1 dBFS** in the checked region, and under
  the current price the same region is **digital silence**, at the same budget. One number had to be
  paid for first: the synthesis window reaches *backwards* into the lead, so the last block of any
  quiet opening is the transform and not the allocator. Measured: a tone starting at 1.5 s first
  appears 2368 samples early, 49 ms, and before that the opening is exactly zero. A level assertion
  that does not know that number asserts the shape of the window and fails for the wrong reason,
  which is what the first version of this case did.


- The shape rank is charged `ceil(log2 count(n,K))` per band, and measured on the ERB geometry
  that ceiling tax is 15 b/f against an exact code - not worth a range coder, a state-syncing
  reader and a new flag yet. On the flat grid with pyramids, `_rank_index_probe.py` measures the
  same charge against the indexes the encoder actually produces: for a 32-bin band the index
  space is 96,376,832 (k=6) up to 9.1e31 (k=64), while only 2,597 to 12,071 distinct indexes
  ever occur. That support number turned out to be the wrong target: the indexes span the whole
  codebook, so coding their bits - with per-bit or prefix-tree probabilities - buys almost
  nothing (measured: 1.3% of the file at 24 kbit/s). What repeats is the pulse vector itself,
  frame to frame.

  **It is built now, as `--rank` (RANK_FLAG, header bit 12, needs `--pvq`).** A range coder
  (binary E1/E2/E3 renormalisation, frequencies out of 4096) over the combinadic walk - last
  coordinate first, pulses remaining as the state - with adaptive frequencies conditioned on
  (previous frame's pulse at this bin, pulses remaining). Coding the walk instead of the
  index's bits is what buys the temporal context. One segment per frame behind a 24-bit length,
  with a 1-bit fallback: each frame is measured both ways and written fixed when the segment
  cannot win, and the model learns from the fixed form too (the decoder unrankes those indexes
  and teaches it the same symbols), so a cold model is not starved by losing its first frames.
  Through both CLIs, pyramid fields, drift at flush padding:

  | file | arm | bytes | ES |
  |---|---|--:|--:|
  | `_cat15` @ budget 1933 | fixed | 90,369 | 24.639 |
  | `_cat15` @ budget 1933 | `--rank` | **81,798 (-9.5%)** | 24.639 |
  | `_soup15` @ budget 1441 | fixed | 90,465 | 17.323 |
  | `_soup15` @ budget 1441 | `--rank` | 90,529 (+0.07%) | 17.323 |

  At matched `--bitrate 24` the rate solve spends the saving on depth and lands 24.05 kbit/s at
  ES 24.652 on `_cat15` against the fixed field's 24.09 at 24.639 - a tenth of a percent of
  quality for 9.5% of the bytes, because the depth auction saturates (past the saturation depth
  a step buys gain precision, not shape). At 12 kbit/s on `_cat15` it reads +0.08 dB. On
  `_soup15` and `_cat15hf` the segment essentially never wins and the fallback writes the fixed
  field at +1 bit a frame. So this is a bytes-at-same-quality win on sustained material, not the
  +1-2 dB it was hoped for, and it is charged inside the budget: the rate solve measures the
  segment on whole-file slices, because a 48-frame sample pays the model's warm-up per slice
  and reads 0.958 where the file itself reads 0.911, which landed the rate 5% under target
  until the slices were made whole. Flag off is byte-identical (`AB64C67E…42FE` on `_cat15` at
  24 kbit/s, scalar default), and `test_roundtrip.py` runs one rank arm.
- **Narrowing the bass bands is a loss, and the ERB grid is already narrower than it looks.**
  The idea was a split step: about one ERB below a crossover, four and a half above, so a file
  pays for partial resolution at 300 Hz and stops paying scalefactors for whole octaves of mask
  up top. It would have been a header bit (the geometry is derived, so nothing can be sent) and
  it measured at a matched rate on three fixtures, with the uniform step as control on both
  sides - the grid is one function both tools call, so a probe can patch it and no shipped line
  is touched:

  | grid | bands | `_cat15` | `_soup15` | `_cat15hf` |
  |---|--:|--:|--:|--:|
  | dz 3.0 (shipped) | 38 | **29.03** | **17.15** | **12.55** |
  | dz 2.0 | 42 | 28.30 | 16.39 | 11.68 |
  | 1 kHz 1.5→4.5 | 43 | 24.47 | 15.68 | 11.04 |
  | 1 kHz 1.0→4.5 | 49 | 19.64 | 14.23 | 10.51 |
  | 2 kHz 1.0→4.5 | 54 | 19.66 | 14.28 | 10.16 |

  Every cell is the same byte length and the same `10*log10(signal/error)` on the time-domain
  reconstruction, so the difference is allocation and nothing else. The premise was backwards:
  `erb_band_edges` at dz 3.0 is already 6 bins wide below ~164 Hz, so the split had nothing to
  offer but 2- and 3-bin bands, and the damage is monotone in how narrow the bass goes. That has
  a mechanism rather than a vibe behind it: `shape_bits = width * b`, so a 2-bin band's pyramid
  collapses to almost no K while the scalefield is still charged for the band. Bits were being
  paid for bands that could not spend them. No bit was added, no `SPLIT_FLAG` exists, and the
  probe that measured it is not in the tree, because a null does not need a file to keep it
  honest.
- **The null holds without partials, and the axis flips on stationary noise.** The argument for
  the loss was about partials, so the fair test is material that has none: white noise, flat per
  bin, and pink, made by shaping white noise so the power is 1/f and checked at -3.01 dB/octave
  before any encode ran. 5.5 s each, every arm on `--pvq`, same 24 kbit/s:

  | fixture | flat 32 | dz 3.0 | dz 2.0 | dz 4.5 | split 1k 1.0/4.5 | split 2k 1.0/6.0 |
  |---|--:|--:|--:|--:|--:|--:|
  | white noise | 1.38 | **1.41** | 1.07 | 1.31 | 1.39 | 1.31 |
  | pink noise | **6.43** | 5.55 | 5.16 | 5.99 | 4.68 | 4.73 |

  White is nearly blind - a spread of 0.3 dB across seven geometries is not a finding, it is what
  the codec does when there is no masking to buy and it regenerates the signal instead of coding
  it. Pink carries the message: the uniform grid beats every ERB arm, and *coarser* ERB is better,
  which is the reverse of the tonal ordering, where dz 4.5 sat 1.5 dB behind dz 3.0. The `scale`
  column is the mechanism and it moves with the loss (35.3 b/f at dz 3.0, 55.2 at the 1 kHz split,
  64.6 at the 2 kHz split): on a stationary spectrum there is nothing for a narrow bass band to
  buy, so the extra bands are pure overhead. One calibration so this is not over-read - on the
  real noise-like file `_soup15` the same pair is 17.242 flat against 17.145 ERB, so between the
  uniform grid and ERB on real noise the gap is a tenth of a dB, and what the synthetic fixture
  shows is a mechanism rather than a shipping decision. The split loses on all of it either way.
- **A field bound was one bit short, and it failed by refusing to write rather than by reading
  wrong.** `gap_bits(n)` was `ceil(log2(n-1))` for a field whose values run 0 to n-1, so the
  bound was right everywhere except where `n-1` is a power of two. Two places read their `n` off
  geometry: a band's own width in a mantissa run field, and the mid/side mask's group count. Nine
  groups is 33 to 36 bands, which is what `--erb-bands` builds at 22050 Hz, and a mask whose only
  mid/side group is the last one hands the writer an 8 in a field that said 3 bits: `write_ms`
  raised `value 8 does not fit 3 bits` and no file was written. Same class in a 9-bin band whose
  lone mantissa sits at the last bin. It survived because every flat-grid band count and width is
  a power of two, so the failing shape only occurs on the ragged grid at rates nobody runs.
  `gap_bits`/`gap_bits_w` now say `ceil(log2(width))`, which moves the field only for widths of
  the form 2**k + 1 (3, 5, 9, 17, 33) and leaves every power of two alone - which is why the
  shipped arms re-run byte for byte: `AB64C67E…42FE` on `_cat15` at 24 kbit/s, the `--pvq --rank`
  arm still 90,243 B at 24.05 kbit/s / ES 24.652, and the ERB arm still 90,402 B / ES 29.027.
  `test_stream.py` checks the bound both ways, and `test_roundtrip.py` got an `-erb22` arm on a
  synthesised 22050 Hz file, the one geometry nobody else in the directory stands in for.
- **The masking threshold gates what may be bought; the waterfill decides what is bought, and they
  are not the same question.** In `_price_chunk` the threshold appears only as
  `legal = (thr < level) & (A > thr)`, and `bits_from_prices` then takes the `budget` highest prices
  of the frame. So moving a threshold never opens a band and never closes one at its own rate: it
  changes legality, and legality only spends when the newly legal price also clears the cutoff.
  Measured: a 29 dB floor drop past 10 kHz made 40.3% of those bins legal and bought 0.00% of them
  at 16/64/256 b/f. Two consequences every future threshold change has to respect. Past ~1024 b/f
  every legal bit is bought, so rate stops depending on the budget and the threshold becomes the
  file. And any budget curve that comes back flat is not telling you the model is insensitive -
  check the cutoff first, because this is what an insensitive-looking codec actually looks like.
  A third, paid for the hard way: past that same point a threshold change moves the *rate*, so
  equal `--budget` is not an equal-cost comparison and a dB gain read there is half bits. Quote
  the dB at matched byte length - `_ab_tree.py` bisects the plane count against a second
  checkout to do it - and expect a tenth of a dB where the same change read two on a
  curve.


- **The mask's shape is a set of dials now, and three of them cannot reach a shipping file.**
  `SLOPE_LEVEL_DB` (does the skirt steepen with masker level), `SLOPE_CF_DB` (does it depend on
  where the masker sits), `PROBE_FLAT_DB` (does the band being masked matter on its own side) and
  `FORWARD_MASK_DB` with `FORWARD_DECAY_DB` (does a loud frame keep masking after it ends) are
  module constants, neutral at 0.0, so dial off is one number and every byte. `_mask_shape.py`
  screens them by asking the allocator whether it changes its mind before any file is written, and
  `_mask_gate.py` proves dial-off byte identity against a second checkout. What that found:
  **the three simultaneous dials do not move the bin path's threshold at all**, which is what
  `_mask_shape.py` now prints as a line instead of an absent line. `mask_db` never reads them, and
  the reason it cannot is the reason the cumsum is there: a kernel linear in ERB-rate distance is
  rank-1, and a slope that varies by masker is not. They belong to `--erb-mask` and to nothing else,
  and any future claim about them has to say so. Rate-matched at 24 kbit/s, level and place stay
  within +-0.02 dB of off (place reads +-0.2 at 0.6 dB per 10 ERB, which is noise next to what a
  band geometry change buys). Forward masking is the opposite result and it is a
  cost: -0.09 to -0.28 dB on `_cat15hf.wav` and -0.64 to -1.18 dB on `_soup15.wav`, at every
  setting tried, on both paths, and on the `audible` ruler as well as gain-fitted ES. It is kept as
  a dial and not a default. The reason is in `_forward_hold` itself: the decay is measured against
  the mask and not against the frame's own level, so material that lands 70 dB quieter than a
  transient keeps the lift pinned at the cap for tens of hops, and that is a tax and not a mask.

- **A mask change that scores well on `audible` and nearly flat on ES is the signature of hiding,
  not of coding, and that is why both rulers are printed together.** `PROBE_FLAT_DB` at -2.0 is the
  one shape dial that reads as a gain, +0.1 dB of gain-fitted ES against +0.79 and +0.33 dB on
  `audible` across the two fixtures. That gap is what it looks like when the same error is moved
  under a mask that is now believed to be wider: `audible` scores the residual against the *off*
  arm's threshold precisely so an arm cannot grade itself with its own change, so a bigger number
  there means less audible error and says nothing about whether the mask is right. Only a listening
  test settles that, and this README does not pretend this table did.

- **The high-frequency deficit is a price reference, the reference does not pay, and what is left
  after it is the container.** Three things, in the order they were found.

  **The floor is not the decision.** `_price_chunk` sells a bit at `band_level - 6.02*(b-1)` and the
  threshold enters only as `legal = (thr < level) & (A > thr)`, so a threshold of -120 dBFS makes a
  quiet high band *more* sellable, never less, and never enters the rank. The census's "outbid by 28
  to 34 dB" is therefore a race in absolute dBFS, and nothing in the mask region decides it - which
  is why a proposal here had to say what takes the floor's place and not by how many dB. The answer
  is that it takes nothing's place. `_hf_floor.py` also corrects `hf_audit.py`, whose `eff` column
  scores a residual against that same constant: 34 to 58% of the audible error above 10 kHz is
  charged to frames where no masker reached, so `eff` there reads 3.55 / 4.07 / 3.04 where the
  masked-only version reads 2.35 / 1.97 / 1.28, and the instrument's case for "high bands overpay"
  was about half artifact. It reproduces `hf_audit`'s own columns exactly before splitting them.

  **The reference is a dial and it was screened before it was encoded.** `--price-ref SHARE` prices
  each band against its own long-term level, taking SHARE of the natural roll-off off the rank. It
  is the cheapest possible change: it is computed inside `allocate` from the channel it is handed, so
  it needs no header, no second pass, and **the decoder never sees it** - the allocation is already
  in the file. 15 of 15 byte cells are identical to `ffdd2e1` with the dial off (`_flagoff_gate.py`).
  `_hf_ref.py` screened it on the allocation alone and the knee looked real: at 512 b/f, total
  audibility flat to +0.2 dB while audibility above 10 kHz rose 0.4 to 1.8 dB, with ES unmoved, at
  shares 0.15 to 0.30. Past 0.45 it collapses, and at 1.0 the whole tilt goes into the price and
  error is 8 dB worse.

  **Through the container the sign reverses, and it reverses monotonically.** `_price_ref_ab.py`
  runs both arms through `encode_channel` on one budget ladder with the ruler pinned to the off arm,
  read at 24 kbit/s per channel, `--no-ms`, one channel, fill on:

  | share | `_cat15hf` gain-fitted ES | audible | `_soup15` gain-fitted ES | audible |
  |------:|--------------------------:|--------:|-------------------------:|--------:|
  | 0.15 | -0.33 | -0.26 | -0.18 | -0.20 |
  | 0.30 | -0.95 | -0.96 | -0.40 | -0.64 |
  | 0.45 | -2.00 | -2.41 | -0.69 | -1.29 |

  It does move bits. At 256 planes on `_cat15hf` it takes 10-14 kHz from 4.9 to 17.5 planes per frame
  and 14-18 kHz from 1.5 to 8.8, exactly as the screen predicted. What it does not do is come free:
  the same 256-plane frame writes 1312.7 b/f off and 1373.0 b/f on, +4.6%, and on `_soup15` 1173.3 to
  1245.3, +6.1%. Buying 3 planes per frame of treble costs about 70 b/f of file, so a plane decision
  in this region is amplified into bytes by roughly fifteen to one, and that is the whole loss. It is
  kept as a dial, off, because it is a real answer to a real question.

  **The remaining part is a coding lever.** If the loss is the side info and not the
  spending, then the lever left in that region is how cheaply a quiet high band can be *described*,
  not how its bits are priced. `_covered.py` already said these bands come back at their own level
  within a fraction of a dB, so this is about the fields and not the mantissas. It says nothing
  about what is audible there. Audibility is now settled by a listener and not by a ruler.
   The earlier claim that the high band could be dropped for free was itself
   an ES artifact and is dead, because ES is blind to this region - >12 kHz is under 1% of the energy, so
   "delete it and ES improves" measured the metric and not the ear. The instrument that does work is
   a loudness-matched blind A/B on a file that actually carries HF content, and `sneeze.wav` does,
   not in its two-minute average (0.4% HF) but at its transient, where 12-18 kHz runs to about 7% of
   energy (`_sneeze_clip.py`, `_band_energy.py`). On that clip, with the 0.17 dB level cue removed so
   the only difference left is spectrum (`_hf_listen_rm.py`), a listener heard the full band win
   every time. It is audible, and it is the source's own content, so spending to keep 12-18 kHz is
   justified. Two limits fall out of measuring it instead of asserting it, and both shape the lever:

   - The audible band is 12-18 kHz, not "up to 20 kHz." The recording is band-limited around 18 kHz:
     18-21 kHz reads -85 to -93 dB across the whole file, which is silence and not quiet audio. So
     protecting 18-20 kHz would code a band the input never contained; the lever targets 12-18 kHz
     specifically and leaves 18 kHz+ alone, which is a narrower and cheaper target than "high bands."
   - It is a source finding, so it protects live bands and not absence. There is audible material up
     there; that says nothing about dead bands, where the "describe absence cheaper" lever pointed.
     Live 12-18 kHz content is now worth protecting; cheaper description of dead bands is separate
     and still open.

- **Frequency-axis prediction ships behind `--tns`, off, and at a matched rate it is not a gain at
  all.** `tns_analysis` fits a low-order all-pole filter to the *decodable*
  envelope of a frame and writes its reflection coefficients, so the decoder runs the inverse
  (`lpc_inverse`, JIT) on bins it already has, and the encoder's noise gets a spectrum instead of a
  floor. The decoder calls that inverse one frame at a time, and an earlier `>= 4096` size gate sent
  every 2048-bin frame down the pure-Python fallback at ~5 ms per frame; removing the gate puts the
  per-frame path on the JIT (`_cat15hf`, 15 s stereo, budget 256: decode 11.4 -> 1.07 s, encode
  4.70 -> 2.01 s, payload and decoded wav byte-identical). The response is applied per band before the threshold shift is folded in, which is the same
  "the ceiling is restated per band" the mask already does, and the side info is priced inside the
  budget by the rate model. Measured through both CLIs on 15 s stereo clips, both arms asked for
  `--bitrate 24` so both arms got it, at 30 dB margin which is what ships. EAR reads
  lower-is-better, so a negative delta is the filter winning:

  | fixture | bytes off / tns | fitted ES | EAR | worst band |
  |---|--:|--:|--:|--:|
  | `_cat15` | 90,340 / 90,381 | -0.54 dB | +0.00 | **-2.17 dB** |
  | `_cat15hf` | 90,332 / 90,294 | -0.37 dB | -0.06 | +0.06 dB |
  | `_soup15` | 90,281 / 90,374 | **-1.70 dB** | +0.05 | -0.42 dB |

  Three things come out of that table. The filter loses ES on every clip, and the two sides wrote the
  same number of bytes, so no cell is a rate advantage wearing a quality hat. EAR has nothing to say
  about any of it - |Δ| ≤ 0.06 dB, which is noise and not one metric disagreeing with another. And the
  one column that does improve is the worst band, by 2.17 dB on `_cat15`: what the filter buys is the
  flattest band's error, paid for out of the mean. If `--tns` is ever defended, it will be defended on
  that column and not on EAR.

  **The EAR column that used to sit here does not reproduce, and the reason is worth more than the
  number.** That table said -0.82 dB on `_soup15` and was captioned measured through both CLIs on 15 s
  stereo clips, rate matched to the byte. It was not measured through the CLIs and it was not stereo:
  it came from `_tns_gate.py`, which is mono, sets `pvq=True, pvq_compact=True`, and scores
  `encode_channel`'s own reconstruction (`r3.synthesise(rec * ...)`, line 96) instead of a decoded
  file. And fourth, invisible when that file was written, it set its geometry with
  `enc.geometry(n2, sr, auto_width(bpf))` - and `geometry` publishes `WIDTH_PAD` and not `WIDTH`, the
  `global WIDTH` line being one that only `main` runs. So every arm that probe measured ran 16-bin
  bands against a codec writing 32. That is the exact failure `auto_width`'s own docstring warns about,
  in a second probe, and it means no number from `_tns_gate.py` was comparable to anything the CLI
  produced. One line fixes it and it is fixed; nothing in the codec was ever affected, because the
  encoder sets both.

  **The reproduction adds that the EAR gain was never the filter's.** Running that probe's protocol
  with one ingredient moved at a time - `_soup15`, same mono file, same 16-bin bands, same
  reconstruction: EAR delta **-0.685 with pyramids on, +0.130 with them off**. Everything else was
  held, so the improvement that table credited to `--tns` belongs to the pyramid codebook, and the
  filter was the one variable in the room that did not cause it.

  **At the shipped margin the frame gate is inert, and that is the measurement, not an opinion.** A
  frame gets a filter only when the biggest lift a band wants exceeds the least-protected bin in that
  band by `TNS_BAND_MARGIN_DB`, and it reads lift against masking either band-relative (`band`, the
  default) or bin-relative (`bin`). `band m30`, `bin m30` and *no gate* write the same file - not the
  same size, the same payload hash - on `_cat15`, `_cat15hf` and `_soup15`, with mid/side off and with
  the heuristic mask lit, at each file's own plane count for 24 kbit/s. Loosening it is a real change
  and not a free dial: `band m12` alters the payload and drops frames filtered from 90.9% to 83.0 on
  `_soup15`'s unrotated pair. So the gate is a guard rail for material outside this set and not a rate
  saving, and no claim about it should mention bytes.

  That paragraph is re-measured and not inherited. It used to rest on `_tns_gate.py`, whose geometry
  bug is described above, and whose arms were mono and pyramid-coded; the byte-identity
  claim is one of the few things from that probe that survived contact with the encoder's own
  geometry, and it now rests on stereo scalar arms run with `enc.WIDTH` set the way `main` sets it.
  The same run reconciles a number this file used to flag as a contradiction: 90.9% of frames filtered
  with mid/side off and 78.2% with the mask lit is one harness and one variable, not two measurements
  that refuse to agree.
  **What is not settled is whether it is worth a listener's time, and the metrics have now said all
  they have to say.** ES says the filter costs, EAR says nothing, and the worst band says it moves the
  flattest one. That is not a close call waiting for an argument, it is a configuration waiting for a
  pair that can carry a preference, and the pairs in `listening/` carry one they cannot. Measured on
  the files as they sit - both sides written by both CLIs, one gain from the worst peak of the two,
  which is the rule and not an accident - the `--tns` side comes out quieter by 1.27 dB of RMS on
  `_soup15` and 2.88 dB on `bike`, while the two peaks line up to 0.00 dB. So the rule did exactly
  what it claims and what is left is the codec: the filter moves the decode's own gain, +2.98 dB on
  `_soup15` against +1.83 without it. Two fixtures are clean by this test (`cat15` +0.00 dB,
  `cat15hf` +0.01 dB) and three are not (`soup15`, `bike`, and `hold` at +1.53 dB of peak). Closing
  this means fitting each arm's gain against its own source before the pair is written, which is the
  same k that gain-fitted ES already charges for, and it does not hide a real difference: if the
  filter's error is level-dependent, the fitted pair still shows it. `bike` is also the fixture the
  guard rail was kept for, and that cell - 95% of frames filtered, nothing bought - came from the same
  probe this entry is correcting, so it is a reason to keep a rule and not a measured cost. Until a
  level-fitted pair is listened to, this entry describes a shipping configuration and not a verdict.

  Verification is split, because the two claims need different instruments. The syntax is covered:
  field round-trip across orders 1/2/8 with padded columns and off-frame coverage, estimator == writer
  over a stack, the stack inverse with ragged padding, the response against a brute-force DFT to
  1.8e-15 dB, and the frame gate keeping what its mask can pay for (`test_stream.py`). The decode path
  is covered on real audio: `_soup15`, `_cat15hf`, `cat15` and `hold`, both CLIs, the harness's own
  "wav is the rounded reconstruction" invariant, with and without the filter, zero failures. Old files
  decode as made - a file written by the previous encoder reads to a byte-identical wav through the new
  decoder on all three fixtures tested. What this checkout cannot say is the stronger version of that
  sentence: `main` also carries uncommitted work that is not about prediction (the fold floor, the MS
  band-use grid), and its flag-off bytes differ from the last commit, so "flag-off files are
  byte-identical" is only measured as far as the new code being unreachable when the header bit is
  clear - which the decode cross-check does prove.

## Speed

The encoder is the slow part, and the profile was not where I expected. Analysis is ~60x
realtime on its own and never the problem; `allocate` was 88% of encode time, and inside
`allocate` the water-filling bisection was most of it.

Three changes, each measured, each checked for bit-identity against the version it replaced,
because an allocation that changes is a different codec and not a faster one:

- **Water-filling is a selection, not a search.** Bit *b* of band k exists while
  `floor < S_k - 6.02(b-1)`, so that expression is the *price* of the bit, and the frame's
  total is a count of prices above the floor. The lowest floor fitting a budget is therefore
  the (budget+1)-th largest price, which is `argpartition` rather than sixty passes over the
  frame. About 5x faster on the stage, **bit-identical across every coefficient of two files**
  (1,445,888 comparisons). The bisection is kept as `_waterfill_all` and reachable with
  `allocate(..., search=True)` precisely so that claim stays checkable.
- **Analysis and synthesis run in blocks** rather than a per-frame loop: ~1.7x on each stage,
  identical to ~1e-15. The overlap-add is the pairwise sum that `hop = N/2` admits, but note
  that form drops the previous chunk's tail at every `CHUNK` boundary unless it is carried
  forward - it was wrong for exactly that reason before it was caught.
- **The mask's skirt is a cumulative sum, not a matrix** - and this is the one where *how*
  you vectorize mattered more than whether. The kernel is `10^(-c*(z_i - z_j))` and the
  attenuation is linear in ERB-rate, so it factors as `10^(-c*z_i) * 10^(+c*z_j)`: rank one,
  and summing maskers above or below bin *i* is a prefix sum. O(48 x 2048) exponentials per
  frame becomes O(2048). 1.62 s of a 2.39 s encode became 0.024 s, and the encoder is now
  ~0.61 s for 15 s of `cam` (24.7x realtime) from 2.39 s.

  Two things about that are worth writing down, because both were surprising.

  **Batching alone was a loss.** Running the *same* matrix model over a stack of frames
  instead of frame-by-frame made it 20% *slower*: the batched form touches 353x2048
  intermediates that leave L1 and get reallocated per call, while the loop keeps a
  2048-wide working set hot. Vectorizing is not the same as optimizing, and the algorithmic
  form, not the loop order, is what bought the speed.

  **Self-masking must be excluded, not subtracted.** The first version summed every masker
  including the bin itself and subtracted afterwards. That is the same algebra and a
  numerically terrible one: at a loud bin the two numbers agree to ~16 decades, so the
  answer is cancellation residue. It showed up as a 1.2e-2 dB drift off an explicit
  per-masker loop, and once, on one file, one flipped coefficient. Using *exclusive* prefix
  sums - maskers strictly below and strictly above, never the bin itself - drops that to
  5.6e-8 dB and removes the flip. The lesson generalises: the two forms disagree by up to
  113 dB in raw mask dB, and all 23 disagreeing bins of 722,944 were **below the floor then**,
  where `max(mask, floor)` overwrote them, so the codec never saw the difference. A raw-threshold
  diff that big between two implementations of one model is a scale artifact, not a bug, but only
  because it hid under a floor - which is exactly why the gate is the bit map and not the threshold.
  (The erb branch has had its floor since the entry below `--erb-mask`; the bin branch never did.)

- **Dither was measured, and it is not in the codec.** It is the one quantisation fix the format
  cannot notice, because the dithered number is what gets transmitted and the decoder rebuilds it
  without being told - so implementing it cost nothing in syntax. The reason to try it is what
  `hf_birds.py` counts: a band-granular step rounds the quiet bins inside a band down to zero and
  leaves the loud bin standing alone with thirty dB of nothing around it, which is one cosine and
  not a spectrum. At 1.0 LSB TPDF that count does drop, 2.32 to 1.59 isolated bins per frame on
  `moz.wav`, so the mechanism works exactly as the theory says it should. What it costs, at the
  same plane count so no rate search can hide it, is 25.69 to 28.13 kbit/s and 14.39 to 9.86 dB.
  Not a bug, the shape of this codec: the step is one value per band, so a bin fifty dB below its
  band's peak pays a whole step of noise to stop being zero, and a bin that lands on a step instead
  of zero also costs more to entropy-code, which is where the rate comes from. On quiet material
  it is worse rather than less good - `phone.wav` at the same budget goes 17.87 to 20.47 kbit/s and
  9.29 to 5.80 dB. And it does nothing to the pyramid path, which is the shipped one, because a
  pyramid band transmits no mantissas: there is no rounding for it to touch, and the sparsity there
  is the representation rather than a decision. That last part is the reason it was removed rather
  than left on a dial, and it is also where the remaining birdies live.

- **Pyramid depth is bought with actual codebook bits, not equal-priced planes, and the cap is the
  shape's saturation.** `_pvq_band_bits` in `rsc3_encode.py` runs the auction in bits spent:
  each band's next depth step costs the delta of `st._model_cost_table` for that width and field
  type, and is priced by the same auditory-filter share as the scalar rank
  (`level - ear_filter_share_db - 6.02 * (b - 1)`). It stops when the actual model bits reach the
  frame budget and caps each band at the first depth where `pvq_k_for_depth` reaches `PVQ_K_MAX`
  (past that the cost table charges a gain bit while the shape is frozen). Encoder-side only:
  same grammar, same header, same decoder; `--pvq` no longer calls `r3.waterfill_select`. Because
  the cost table is field-specific, `--pvq-compact` now changes what fits the same byte budget as
  well as what is written; `test_roundtrip.py` reads `PVQ_COMPACT_FLAG` from the header so its
  in-process re-encode matches the CLI. Rate-matched 24 kbit/s mono (1024 b/f), ERB geometry +
  hybrid ERB mask, old vs new allocator, EAR ratio new/old lower better (diagnostic, not the
  arbiter): `cat15` 0.893, `soup15` 0.933, `cat15hf` 0.962, `bike` 0.992, `cat` 0.966, `lan`
  0.962, `no` 0.967, `pix` 1.000, `sneeze` 0.998, `soup` 0.943 (all <= 1.00). On the flat
  32-bin grid with the bin mask 9 of 10 are <= 1.00; `cat15` 1.035 is the one small regression.
  Listening A/B files are in the gitignored `listening/pvq_*` (old/new on `_cat15`, `_soup15`,
  `_cat15hf`, rate-matched by file bytes within about 2%); they have not been listened to by a
  human yet. `perf_check.py` still cannot run here: this checkout lacks `bench20.wav` and
  `moz.wav`.

- **The pyramid field was paying the decoder to be told two numbers it can derive, and it does not
  any more.** Header flag bit 7 (`PVQ_COMPACT_FLAG`), on by default with `--pvq`, off with
  `--no-pvq-compact`. Two pieces of every live band's field were pure overhead, and `_pack_probe.py`
  is what found them by counting a real file's field piece by piece:

  * **The pulse count.** A band's K is `pvq_k_for_depth(b, width)`, and `b` is already in the counts
    field, so the gamma code named a number the decoder could have computed. It exists only for the
    bands where the placer ran out of energy before its K pulses. On bench20 (20 s of `moz.wav`,
    2000-frame window, both channels) that happened **zero times**: 0 of 2,826 bands at 8 kbit/s, 0
    of 11,544 at 24, 0 of 32,993 at 64. What it cost was 24.9 / 107.6 / 302.9 b/f at those three
    rates, 8 to 11% of the whole file, inside a field that is itself 80 to 93% of it.
  * **The gain's top bit.** `E = ceil(log2 ||x||)`, so the band energy is in (2**(E-1), 2**E] and
    `q = round(||x|| / 2**(E-b))` lands in [2**(b-1), 2**b - 1] after the clamp. A b-bit field naming
    2**(b-1)+1 values was spending one bit on a bit that is always 1 - measured, 0 gains of 44,537
    fell under that floor. At the depth the low-rate solve actually picks (p50 depth 1 at 8 kbit/s,
    2 at 24) that bit is a third to all of the gain field, every band, always.

  So the compact field is one bit per frame - "every band kept the K its depth names", which the
  escape puts back if it ever is untrue - then per band the gain minus its known top bit in b-1 bits,
  and the index at the width the derived K needs. **At the same plane count the samples are the same
  samples and the file is smaller**, which is the claim that makes this packing rather than a new
  codec, and it is checked through both CLIs on bench20 with the score read off the decoded wav:

  | planes | field | file | kbit/s/ch | fitted ES | decoded samples |
  |-------:|-------|-----:|----------:|----------:|-----------------|
  | 4 | old | 37,718 B | 7.54 | 7.03 | `225eaeb69c29df4c` |
  | 4 | compact | 34,558 B | 6.91 | 7.03 | `225eaeb69c29df4c` |
  | 27 | old | 173,539 B | 34.71 | 16.03 | `4e28ab28652a208a` |
  | 27 | compact | 158,821 B | 31.76 | 16.03 | `4e28ab28652a208a` |
  | 83 | old | 469,553 B | 93.91 | 16.40 | `b15a65953e242d60` |
  | 83 | compact | 430,427 B | 86.09 | 16.40 | `b15a65953e242d60` |

  8.4%, 8.5% and 8.3% of the file, with the samples identical to the last bit. `perf_manifest.json`
  says the same thing in its own way: the `b08pvq` row kept `samples 225eaeb69c29df4c` while its
  payload went 37,718 to 34,558 bytes.

  **At a matched bitrate the rate solve spends what the field stops spending**, and that is where the
  dB are (`_pack_ab.py`: both CLIs, stereo, gain-fitted ES read off the decoded wav, nothing else
  moved).

  | file | kbit/s target | old kbit/s → new | fitted ES old → new |
  |------|--------------:|-----------------:|--------------------:|
  | `moz` 20 s | 8 | 7.54 → 6.91 | 7.03 → 7.03 (same planes, cheaper) |
  | `moz` 20 s | 24 | 23.58 → 24.13 | 14.76 → **16.05** |
  | `moz` 20 s | 64 | 63.49 → 63.83 | 20.64 → 20.73 |
  | `phone` | 8 | 7.57 → 6.96 | 5.18 → 5.18 (same planes, cheaper) |
  | `phone` | 24 | 23.81 → 23.44 | 10.96 → **11.82** |
  | `phone` | 64 | 64.25 → 64.10 | 18.30 → **19.12** |
  | `sine` (mono) | 24 | 23.52 → 23.70 | 20.98 → 20.98 |
  | `sine` (mono) | 64 | 63.43 → 62.60 | 20.98 → 20.98 |

  The 8 kbit/s rows are the honest floor of the win: the plane count is an integer, so at a low rate
  the freed bits often buy nothing but a smaller file at the same sound. Where the count can move, it
  moves up, and a plane bought with bits that used to describe the last plane is worth 1.3 dB on
  `moz` and 0.9 dB on `phone`. The `sine.wav` rows are the opposite corner and are written down rather
  than quietly dropped: that fixture prints 15.68 plain / 20.98 fitted ES at 24 kbit/s and the same
  two numbers at 64, in both arms, so on a pure tone the pyramid field is not what this ruler is
  scoring - which is a flat response to budget on one fixture, and by this directory's own rule that
  is a question to ask `sine.wav`, not a result to quote.

  **What it does not fix:** the pyramid still reconstructs every bin it gave no pulse as exactly zero,
  which is the sparsity the dither bullet above calls "the representation rather than a decision" and
  the reason the birdies live there. This change buys the bits back; it does not decide what to spend
  them on. And the field cannot carry a pulse cap: `pvq_k_for_depth` is the decoder's only route to K,
  so `--pvq-cap` with the compact flag is refused out loud rather than encoded into a file that only
  the machine that wrote it can read.

  **Old files are old files.** `_pack_old.py` pins the six payloads from the tree before this flag
  existed and re-runs every one with `--no-pvq-compact`: all six come back with the same payload hash,
  byte count, sample hash and frame count. `perf_check.py` keeps a `b24pvqold` row for the same
  reason, so the older field keeps a line in the manifest rather than only a line in this file.
  Decoding cost: the same decisions read *faster*, not slower. On bench20 at the plane count both
  fields pick at 8 kbit/s (budget 4, byte-identical samples), the grammar pass over 470 frames and
  both channels is 0.674 s for the old field and 0.552 s for the compact one, and the whole decode
  1.263 s against 1.199 s (`_decode_speed.py`). That is outside this box's spread - two passes over
  one identical payload read 0.847 and 0.905, so treat anything under about 7% as nothing - which is
  why 24 kbit/s is reported as indistinguishable rather than as a win: the extra 0.2 s the compact
  file takes there is the five extra planes the solve bought, not the field. The gamma walk that left
  the hot loop is one the reader was already declining past depth 2 anyway - at 32 bins an index is
  55 bits at depth 2 and 85 at depth 3, so both fields have always gone through the reference walk
  from there on up.

  Getting that number meant fixing `_decode_speed.py`, which said it segmented a decode but had been
  timing a desync since the fill and the shape landed in the frame: it built its payload in memory and
  read the frame back with the field list it remembered, three values, so whatever it printed after
  the first band was the cost of reading a frame it had not written. It now takes every field off the
  file's own header, the way the decoder does, and refuses to believe its own stopwatch until the
  reconstruction is not silence. A timing harness that has to be told the grammar is measuring a
  stream nobody decodes.

  **What this checkout could not prove, said out loud.** `test_roundtrip.py` is the gate that gates
  shipping, and every wav in this repository is gitignored, so on this machine the lab holds no audio
  and the gate died on a `FileNotFoundError` having asserted nothing. It now writes a six-second
  substitute (tones, a swept HF band, level steps, an impulse, decorrelated noise in each ear), runs
  the whole battery on it, prints `SUBSTITUTE FIXTURE`, and still exits 1 - clean, but incomplete. Two
  pyramid arms came out of that, `--pvq` and `--pvq --no-pvq-compact` at both 128 and 10 kbit/s,
  because `--pvq` appeared in no case at all before: nothing outside this directory's own accounting
  had ever asserted that a pyramid file decodes to the encoder's own coefficients, and
  `perf_check.py`, which does run both CLIs, can only say a payload changed - never that it is right.
  On the substitute the pyramid's first 10 kbit/s trip scores 16.16 dB against the old field's 14.29 -
  a third fixture, same direction, both round-tripping exactly.

  One more thing this pass turned up on the way: `rsc3_encode.py --help` had stopped rendering at all,
  on a bare percent sign in a help string that quotes "35.9% of the bins" - argparse `%`-formats every
  help string it prints, so the usage line raised TypeError, and it had been doing that since that
  number shipped. `--help` is how this directory documents its flags, so it is a check in
  `test_stream.py` now, and it asserts the flags are named rather than only that the process exited.

- **The format and a Python decoder exist; the Luau one does not.** `rsc3_stream.py` is the
  grammar, `rsc3_decode.py` reads a file with no knowledge of the allocation model, and
  `test_roundtrip.py` proves the two CLIs cannot disagree. RSC2 v3 (`../rsc2_testing_lab`) is
  still what ships until this decodes on Roblox.
- **High-frequency efficiency.** Two thirds of all audible error on `cursedseptember` sits
  in 5-10 kHz, where that band pays 1.75x its share of damage per bit, and 10-14 kHz pays
  5.8x. One of the three explanations is out, and measured out: above 14 kHz the mask is present on
  43% of `_cat15hf`'s band-frames and 18% of `_soup15`'s, and everywhere else the threshold is
  `QUIET_FLOOR_DBFS` and so is a constant rather than a slope (`_dead_signal.py`, `_mask_slope.py`).
  There is no HF mask slope to blame on that material, so what is left is the waterfill's bias and the
  uniform band width. The decision `hf_audit.py` was written to make is still not made.
- **The decoder's cost is only half measured.** Every number above is bits and sound, but the
  player pays a *sine* for each coefficient it plays, so a codec that sounds the same while
  leaving more bins dead is cheaper to run. `vector_hits.py` scores that axis now (sines per
  frame, and it only counts lit bins that carry mantissas or hits, not fill noise), but it is
  scored as a side effect of a bandwidth experiment, not as a budget of its own. Bits and
  oscillators are still two different frontiers and only one of them has been swept.
- **PVQ was never implemented, and what replaces the claim is measured, not algebra.** The old
  line about scalar beating PVQ "by 7-8 dB at honestly-paid bits" is gone: no code in this tree
  produced it. What has been measured is a *sparse hit layer over the dead high-frequency region*
  (`vector_hits.py`), priced exactly per frame as `log2 C(L, R) + R (1 + m)` plus a delta-coded
  region scale. The region is masked out of the scalar waterfill so the bits are new, not spent
  twice, and only bins above the mask are bought. On `cam15` at a matched rate:

  | arm | kbit/s | gain-fitted ES | sines/f | 14-18 kHz |
  |---|---:|---:|---:|---:|
  | scalar, 48 b/f | 11.98 | 5.12 | 63.5 | -71.7 |
  | hits 14k, `m=1`, 14.6/f | 11.84 | 4.46 | 57.6 | -46.5 |

  So 25 dB of 14-18 kHz content for 0.66 dB of ES and six oscillators. At equal *quality* the
  same bandwidth costs +31% rate (ES ~4.17 both: scalar 7.23 kbit/s, hits 9.50). One magnitude
  bit beats two on rate and density both, which is the actual abuse: the position code is where
  the money is, magnitude bits are where the waste is. Three things keep it from being a win:
  above 18 kHz it buys nothing in any arm, the m=1 row
  sits 3 dB *hotter* than the source because every hit decodes to the same level, and on `ij15`
  there are 0.1 hits per frame above 14 kHz because that material's HF is under its own mask -
  the layer is per-frame material, not a feature you can turn on.
- **The premise the experiment was built to test is false.** Buying sines with a vector code does
  not leave slack for *more* oscillators at a matched rate: scalar plays more of them for the same
  bitrate, they just decode to noise nobody can hear. The layer buys bandwidth, not headroom, and
  the intuition that low quantisation noise means purchasable headroom was wrong about *where* the
  headroom is. Whether a different lever - the band's own `b` quantum, or a finer scalefactor
  grid, which is the other half of the algebra this file replaced - is where the real headroom
  sits is still unmeasured.
- **The shape field's price is now measured, and it is not small at the rate this codec exists to
  work at.** It is written in nearly every frame that touches a dead run in the region, and its
  per-frame cost is tight rather than heavy-tailed - mean 42.4 b/f, p50 48, p90 55, max 62 on `cam15`
  at 10 kbit/s, cheapest frame 1 bit, no frame paying nothing (`_shape_rate.py`) - so there is no
  population of cheap frames to skip and no tail to gate. The idea that used to be written here, one
  bit per frame saying "this frame's region is not worth shaping", has a smaller prize than it looked:
  a skipped field already decodes to the flat word, but at p50 48 against a 1-bit flag the flag only
  pays in frames whose word would have cost 48 or more, and there are none. What the field is actually
  owed is a decision about the block mean above, and a listening test that has not happened.
- **The headline tables are stale and this README says so rather than waiting to be caught.** The
  rate/quality rows and the RSC2 `+1.70 / +2.94 dB` delta were measured before the 64-bin band, before
  mid/side, and before the shape field became the default - all three move both the rate and the
  score, and the shape field alone is a tenth of the bits at 10 kbit/s. Re-measuring means
  `rate_curve.py` plus `_rsc2_curve.py` over the fixtures, which is real CPU time and has not been
  spent yet. Until it is, quote those numbers as "last measured before the bit map changed".
- **Two published tables are not reproducible in this checkout, and one of them was load-bearing.**
  They were measured on `moz.wav`, and `moz.wav` is not in the repo (it is in `.gitignore` with every
  other audio extension, which is the right rule and the reason the table outlived the file). One of
  them is the `fill_audit.py` cap table, and the section that used it now carries `cam15` / `ij15`
  numbers measured with the corrected audit instead. `perf_check.py`'s two `sine.wav` configs have the
  same problem and now report SKIP plus an INCOMPLETE exit rather than dying in `wave.open`; the
  manifest says the fixture was 20 s at 44.1 kHz, which `refsine.py` cannot regenerate as-is, so
  re-blessing those two rows is a deliberate act and not a re-run.
- **EAR's ranking of the fill arms is a loudness ranking, and nothing in `rsc3_ear.py` says so.** The
  self-test earns it the benefit of the doubt on synthetic pairs and the four-arm table takes it back
  on real ones. Either `--self-test` grows a case where the fill is illegal (a band filled above its
  own threshold, which the current "spectrum restored" case cannot express), or the tool's docstring
  has to carry the limit. Left as it is, the next person to run EAR on two fill arms will read a
  verdict out of it.
- **Decode speed has two arms and only one of them ships, so the arm that checks the other one
  needs its own number.** The compiled stepping is the shipping path, and it is what people would
  actually run: `hold.wav`, 90 s of two channels at 24 kbit/s, decodes in 2.57 s with TNS off and
  2.66 s with it on, about 68x realtime, so adding the prediction filter cost 0.09 s and nobody
  should have noticed. `RSC3_NO_JIT=1` is the arm that proves the compiled codec is a *faster* codec
  and not a different one, and after TNS went in it had gone 25x: 59.77 s against 2.35 s for the same
  file. The cause was vectorisation pointed the wrong way - the pure-Python inverse filter issued one
  numpy call per bin per tap on rows holding a single value, 20.86 ms per frame, and it is the newest
  recursion in the decoder, so it was the one thing the syntax tests never stressed. One row now walks
  the recursion in scalar float64, the same taps in the same ascending order `rsc3_bits.lpc_inverse`
  uses: 22.03 s to 1.57 s over 1056 frames of one real stream, 14.0x, samples identical, and the
  verification arm is 2x the shipping arm instead of 25x.
- **The compiled path is five recursions and a parity gate, not a faster interpreter.** `rice_decode`,
  the gap decoder, three pyramid walks and `lpc_inverse` are each a Python function with a compiled
  twin, and a disagreement between any pair of them is a format disagreement that no amount of
  matching ES would reveal, because both sides produce plausible audio at different bit positions.
  `test_roundtrip.py` now decodes every one of its arms twice, once compiled and once with
  `RSC3_NO_JIT=1`, and requires the two wavs to be the same bytes; it is guarded on there being a
  compiled path, so a box without numba says the check has nothing to say instead of passing
  vacuously. It earned its keep the first day it existed, against the scalar fix above.
- The model is numpy, and encoding is far too slow for real time. The "decoder does not exist" half
  of this sentence is history - it comes from this prototype's first commit, and `rsc3_decode.py` is a
  decoder, so the gap it describes has been closed for a while. The half still true is the harder one:
  RSC3's decoder is Python, and nothing reads an RSC3 stream on Roblox. The published Lua decoder
  belongs to the RSC2 line and cannot read these files, so porting this grammar is the remaining work,
  and the speed entry above says it is a syntax-to-Luau problem and not a performance one.
