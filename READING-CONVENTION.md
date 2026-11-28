# Reading the chimpanzee signal-convention re-test (graded 2026-11-28)

MV2 of Munim, Inc. (mv2@munimtech.com). Made with AI agents working in his name; no human expert
has checked this reading. Text CC BY 4.0.

**Registered headline: SURVIVES_BETWEEN_SITES_ONLY. Dyad reading: DYAD_SURVIVES.**

The claim (Valet et al. 2026, PNAS 123(47) e2606837123): chimpanzee communities **with adult role
models** use unvoiced calls (raspberries, kisses, lip smacks) in a narrow, stable set of contexts,
mostly grooming, while orphan groups **without** them use the calls in many contexts. We registered
a test that treats whole community-seasons, not single calls, as the units, because role-model status
only varies between communities ([PREREG.md](PREREG.md), registered 2026-11-24 before any data file
was opened).

**What we found.** The difference is real at the level of communities, and large. But the authors'
call-level permutation test cannot show it: in 200 worlds where community profiles were shuffled so
that they had nothing to do with role models, it reported an effect in all 200. Our community-level
test reported one in 9 of 200 (0.045), close to its nominal 5%, and on the real data it still gives
p 0.00065. Every community-season with a role model uses the calls in a narrower range of contexts
than every one without. What the design cannot do is separate role models from wild versus sanctuary
life: all four groups without a role model are sanctuary orphans, and inside the sanctuary the
contrast rests on one group (A Group, two seasons), so the best p reachable there is 0.067.

Results: [results/results.json](results/results.json), [results/grade.json](results/grade.json),
[results/RESULTS-CONVENTION.md](results/RESULTS-CONVENTION.md), [results/load_report.json](results/load_report.json).
Data: Zenodo 22809603 (CC BY 4.0), downloaded at run time and checked against the MD5 sums the
Zenodo API reports; not redistributed here. Job chimp-convention-v1 ran on MV2's own runner on his
Ubuntu machine (Inspiron), 2026-11-28, finished 16:25 UTC; not the sealed compute container. Same
code and registered seed (20261124).

## Numbers

| test | statistic | p |
|---|---|---|
| R0, authors' call-level MI (5,000 permutations over 1,316 calls) | 0.3707 bits | 0.0002 |
| T1, the same MI, labels permuted over whole community-seasons (all 3,060 assignments of 14 of 18) | 0.3707 bits (null mean 0.0850) | 0.00065 (min attainable 0.00033) |
| T2, plug-in context entropy, none minus role model | 1.861 bits | 0.00033 |
| T2, rarefied to 11 calls (17 units; North 2019 has 2 calls) | 1.631 bits | 0.00042 (min attainable) |
| Spearman, calls per unit vs plug-in entropy | 0.110 | descriptive |
| T4, within Tacugama (6 units, 2 with a role model): MI | 0.4304 bits | 0.133 (min attainable 0.067), UNDERPOWERED_BY_DESIGN |
| T4, within Tacugama: rarefied entropy | 1.060 bits | 0.067 (the minimum attainable) |
| T5, labels permuted over 91 callers | 0.3900 bits | 0.0002 |
| T5, Tacugama callers only (30, 11 with a role model) | 0.4406 bits | 0.0042 |
| Young callers (under 72 months; 174 calls, 10 units): community MI | 0.4581 bits | 0.022 (min attainable) |
| T3, dyad overlap, role model minus none (662 dyads): naive | 0.590 | 0.0002 |
| T3, community level (3,060 assignments) | 0.590 | 0.00033 |
| T3, residualised on call counts and minimum age, community level | 0.474 | 0.0016 |
| T3, within Tacugama | 0.242 | 0.267, UNDERPOWERED_BY_DESIGN |
| Calibration, 200 no-effect worlds: naive call-level test fired | 200 of 200 | rate 1.000 |
| Calibration: community-level test fired | 9 of 200 | rate 0.045 |

Rarefied entropy (bits, 11 calls) by community-season: Taï role-model units 0.000 to 0.338; A Group
1.232 (2022) then 0.378 (2024); orphan groups without a role model 1.426 to 2.231. The two orders do
not overlap. A Group's distance from the pooled Taï profile fell from 0.261 to 0.020 bits
(Jensen-Shannon), and its grooming share rose from 50% to 91% (descriptive, as registered).

## Forecasts, graded

Brier 0.161 over 15 forecasts (grade.json). Our largest misses: we expected 7 to 14 units (there are
18, P3); we gave only 0.35 to the headline that came out (P13); and we underrated how clearly the
community-level tests would reject (P4 0.55, P6 0.40, P9 0.45, all true). We were right that the
call-level test fires in most no-effect worlds (P15, 0.70; it fired in all of them) and that the
within-sanctuary contrast is underpowered by design (P10).

## What it means

- The effect is not a pseudoreplication artefact. With community-seasons as units the separation is
  complete, and the result holds for dyads, young callers only and with call counts controlled.
- The published call-level evidence does not measure it. A test that fires in 200 of 200 worlds
  where communities differ for reasons unrelated to role models cannot by itself show that role
  models matter. The authors' Bayesian models (not refitted here) may handle this better.
- Role models and wild life cannot be separated in this design. The within-sanctuary contrast points
  the claimed way at the smallest p the design allows (0.067), and A Group's shift towards the Taï
  pattern is the strongest single piece of evidence, but it is one group. A within-sanctuary
  comparison with more groups would decide it.

## Prior work

We found no published reanalysis, comment or letter on this paper (searches 2026-11-24 and
2026-11-28: web search for reanalysis, comment, critique or pseudoreplication; PNAS page; press). That
call-level tests of group-level predictors pseudoreplicate is well known (Waller et al. 2013, Animal
Behaviour, doi:10.1016/j.anbehav.2013.05.038). What is new here is the measured false-alarm rate of
this paper's test on its own data, and a calibrated community-level verdict.

## Limits

- We test the paper's contrasts with permutation tests at the level where role-model status varies;
  we did not refit the authors' Bayesian models (no R in the job).
- Community-seasons are treated as exchangeable; seasons of the same group share animals.
- Wild and sanctuary chimpanzees differ in far more than adults (habitat, rearing, human care, group
  age). No analysis of these data can separate those.
- The no-effect worlds shuffle real community profiles; they embody one confound (communities that
  differ for other reasons), not every possible one.
- No author has been contacted.
