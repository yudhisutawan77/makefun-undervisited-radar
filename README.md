# Undervisited Radar: Rank the Next Roblox Breakout

![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)
![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yudhisutawan77/makefun-undervisited-radar/rank.svg)
![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/yudhisutawan77/makefun-undervisited-radar/reward.svg)

Entry for [Undervisited Radar: Rank the Next Roblox Breakout](https://make.fun/c/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4) — $500 prize, 15 places paid, deadline 2026-12-06T20:00:00Z.

## What it does

`main.py` (pure stdlib Python 3, deterministic, no network) reads one
snapshot from `/input/<id>.in` and writes a ranked shortlist of at most
10 eligible games (under 25,000 total visits) to `/output/<id>.out` —
the games it expects to pass 100,000 visits within the next 30 days.

## Model

A logistic regression fitted on the kit's 12 public practice snapshots
scores every eligible game from eight signals:

- **growth slope** — log-linear slope of daily visits over the game's
  active window (steady exponential climb, not a one-day spike);
- **recent slope** — log-slope over the last 7 days (fresh momentum);
- **current level** — log of the mean daily visits of the last 3 days;
- **favorites / visits** and **average session minutes** — staying power:
  visits that became favorites and longer sessions predict that growth
  persists instead of fading;
- **fit R²** — steadiness of the log-linear climb;
- **spike ratio** — max day / last-3-day mean (one-day spikes penalised);
- **log age** — young games with 2–3 days of history have meaningless
  slopes, so age tempers the score.

The week's character is read off the platform itself: the median
daily log-slope across every game in the snapshot separates viral
weeks (drift up, many breakouts) from normal, quiet and no-breakout
weeks (drift down). The pick count follows the week — 10 in a viral
week, 8 in a normal week, 3 in a quiet week, and an **empty list**
when the platform drifts down hard enough that nothing is expected to
break out (the only passing answer on such a week).

## Practice results (kit checker, 12 practice snapshots + example)

Dev points: **60 / 100** (example 1.00; 7 of 12 practice snapshots pass
the 0.4 bar). Mean practice score **0.53**; passes 9/12 at bar 0.2,
7/12 at bar 0.4, 6/12 at bar 0.6. Leave-one-snapshot-out cross-validation
of the same model + policy gives the same 0.53 mean, so the numbers are
not inflated by fitting on the practice set.

| week kind | snapshots | score | precision | recall |
|---|---|---|---|---|
| quiet (2–3 breakouts) | p01–p03 | 0.00 / 0.00 / 0.77 | 0.00 / 0.00 / 0.67 | 0.00 / 0.00 / 0.67 |
| normal (4–7 breakouts) | p04–p06 | 0.22 / 0.21 / 0.17 | 0.25 each | 0.40 / 0.50 / 0.29 |
| viral (14–16 breakouts) | p07–p09 | 0.65 / 0.84 / 0.48 | 0.60 / 0.80 / 0.50 | 0.40 / 0.57 / 0.31 |
| no breakout | p10–p12 | 1.00 / 1.00 / 1.00 | 1.00 (empty list) | 1.00 |

Overall on practice: 27 of 63 picks correct (precision 0.43),
27 of 68 breakouts found (recall 0.40). Runs in ~0.05 s per case,
far inside the 2 s cap, and two runs write identical bytes.

## Files

- `main.py` — the entry (Python 3.13, stdlib only)
- `LICENSE` — MIT
- `.makefun/owner.json` — entry-wallet claim file
- `SUBMIT-README.md` — build notes for the submitter

## Run it by hand

```sh
MAKEFUN_INPUT=examples/input/p07.in ENTRY_OUT=/tmp/p07.out python3 main.py
```
