# RSC3 prototype

Block-transform codec: fast MDCT, uniform scalefactor bands, reverse-waterfill bit
allocation against a psychoacoustic threshold model. It is the successor to the RSC2
additive-synthesis line. It now has a container, an encoder and a decoder, and every number
below is measured through the files those programs write. What it does not have is a decoder
that runs *on Roblox*: the Luau port is the remaining work, and until it exists RSC2 is what
ships.

```
rsc3_stream.py          container, bit grammar, and the frame the decoder reads
rsc3_encode.py          encoder CLI: --bitrate searches a budget, --budget spends one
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
hf_birds.py             isolated decoded bins per frame, decoded against source
psy_audit.py            what the mask model says, against what a blind one says
transient_audit.py      the failure mode a stationary mask cannot see
_cap_local.py           which of the two fill fields put a bin over its own ceiling, and why
_fill_verify.py         four fill arms through both CLIs: rate, ES, legality, energy per region
_shape_aud.py           the same four arms scored by every ruler, with a loudness control
_shape_rate.py          what the shape field costs, counted by walking the shipped reader
_listen_fill.py         cuts the A/B clips the listening decision still needs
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
| Scalefactor grid | uniform bands spanning 0-24 kHz with nothing cut off. The width is per file and lives in the header: `--band-width auto` picks **64 bins** up to 853 b/f and **32 bins** above it, so at the 4096-sample block these fixtures encode at, a 10 kbit/s file gets 32 bands and a 128 kbit/s file gets 64. A 10 kbit/s file and a 128 kbit/s file of the same clip do not share a grid |
| Rate, low end | down to 1.2 kbit/s/ch, and there the container is the rate: at 16 b/f (5.5 kbit/s) 37% of the file is scale, counts and fill, and only 63% is mantissas |
| Rate, working region | 10.4 kbit/s/ch at 40 b/f, 15.0 at 64, 25.1 at 128 |
| Field cost | b/f at budgets 1 / 16 / 40 / 192: scale 6 / 14 / 21 / 59, counts 13 / 52 / 86 / 159, mantissas 21 / 149 / 304 / 1174, fill 12 / 22 / 32 / 60 |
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
   filler, neither is the tiebreak - see the fill table.
3. **EAR.** `rsc3_ear.py ref.wav test.wav`. Lower is better, and 0 means the excitation
   patterns match past 1 dB. Each live Glasberg-Moore cam counts once, on short frames,
   with skirts of 10 dB/cam toward higher cams and 25 dB/cam toward lower ones, on the
   0.00437 scale. The codec's masker list is not an input. Flatness is its own column,
   so a tone replaced by noise shows up there and is not charged as a hole.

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
- **Upward band folding is dead.** Mirror alias is proportional to the loudest member of
  each pair, and upward folding pairs the loudest bins (bass) with the emptiest (treble),
  so the alias is always bass-loud. No per-frame energy correction fixes a shape error.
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
  113 dB in raw mask dB, and all 23 disagreeing bins of 722,944 are **below ATH**, where
  `max(mask, ATH)` overwrites them, so the codec never sees the difference. A raw-threshold
  diff that big between two implementations of one model is a scale artifact, not a bug, but
  only because it hides under the ATH floor - which is exactly why the gate is the bit map
  and not the threshold.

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

- **The format and a Python decoder exist; the Luau one does not.** `rsc3_stream.py` is the
  grammar, `rsc3_decode.py` reads a file with no knowledge of the allocation model, and
  `test_roundtrip.py` proves the two CLIs cannot disagree. RSC2 v3 (`../rsc2_testing_lab`) is
  still what ships until this decodes on Roblox.
- **High-frequency efficiency.** Two thirds of all audible error on `cursedseptember` sits
  in 5-10 kHz, where that band pays 1.75x its share of damage per bit, and 10-14 kHz pays
  5.8x. Whether that's the waterfill bias, the uniform band widths, or the mask's HF slopes
  is a decision `hf_audit.py` was written to make, not yet made.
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
- The model is numpy. Encoding is far too slow for real time, and the decoder does not exist.
