"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot (JSON) and writes a ranked shortlist of at most 10
eligible game ids (total visits under 25,000) expected to reach 100,000
visits within 30 days. Pure stdlib Python, deterministic, no network.

Method
------
A logistic model fitted on the kit's 12 public practice snapshots scores
every eligible game from eight signals:

  * log-slope of daily visits over the game's active window (growth rate),
  * log-slope over the last 7 days (recent momentum),
  * log of the mean daily visits of the last 3 days (current level),
  * favorites / visits (staying power: visits that became favorites),
  * average session length in minutes (staying power),
  * R^2 of the log-linear growth fit (steadiness: a smooth climb beats a
    one-day spike that fades),
  * spike ratio max-day / last-3-day mean (one-day spikes are penalised),
  * log of days since release (young games with 2-3 days of history have
    meaningless slopes, so age tempers the score).

The week's character is read off the platform itself: the median
log-slope across every game in the snapshot separates viral weeks
(drift up, many breakouts) from normal, quiet and no-breakout weeks
(drift down). The pick count follows the week: 10 in a viral week,
8 in a normal week, 3 in a quiet week, and an empty list when the
platform drifts down hard enough that nothing is expected to break out
(an empty list is the only passing answer on such a week).

I/O: the grader mounts one case at /input/<id>.in and expects the
answer at /output/<id>.out. Env overrides (MAKEFUN_INPUT, ENTRY_OUT,
MAKEFUN_OUTPUT_DIR, INPUT_DIR) and argv[1]/argv[2] are honoured so the
program can also be run by hand.
"""

import json
import math
import os
import sys

# --- fitted model (logistic regression on the 12 practice snapshots) ---
# Feature order: growth slope, recent slope, log level, fav ratio,
# session minutes, fit R^2, spike ratio, log age.
WEIGHTS = (0.5483, -0.1891, 0.8393, 0.3703, 0.1089, 0.3322, -0.4227, -0.2905)
MEANS = (0.0160, 0.1791, 4.7122, 0.0525, 13.8987, 0.4183, 2.1344, 3.5728)
SCALES = (0.1002, 0.4147, 1.5461, 0.0298, 7.7481, 0.3449, 2.7336, 1.5817)
BIAS = -4.2821

MAX_PICKS = 10
ELIGIBLE_VISITS = 25000
MIN_PROB = 0.02

# Median platform log-slope (per day) -> (week kind, max picks).
# Practice weeks: viral +0.034..+0.039, normal +0.010..+0.012,
# quiet -0.005..0.000, no-breakout -0.015..-0.012.
DRIFT_BANDS = ((0.025, 10), (0.005, 8), (-0.0085, 3))


def linfit(xs, ys):
    """Least-squares slope, intercept and R^2 of ys against xs."""
    n = len(xs)
    if n == 0:
        return 0.0, 0.0, 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0:
        return 0.0, my, 0.0
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    icept = my - slope * mx
    tot = sum((y - my) ** 2 for y in ys)
    res = sum((y - (icept + slope * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - res / tot if tot > 0 else 0.0
    return slope, icept, r2


def game_signals(game):
    """Eight model signals for one game record."""
    daily = [float(v) for v in game.get("daily_visits", [])] or [0.0]
    visits = float(game.get("visits", 0) or 0)
    age = max(1, int(game.get("days_since_release", 1) or 1))
    active = daily[-min(len(daily), age):]
    logs = [math.log(v + 1.0) for v in active]
    slope, _icept, r2 = linfit(list(range(len(active))), logs)
    last7 = daily[-7:]
    slope7, _i7, _r7 = linfit(list(range(len(last7))),
                              [math.log(v + 1.0) for v in last7])
    last3 = sum(daily[-3:]) / 3.0
    fav = float(game.get("favorites", 0) or 0) / max(1.0, visits)
    sess = float(game.get("avg_session_min", 0) or 0)
    spike = (max(daily) / last3) if last3 > 0 else 0.0
    return (slope, slope7, math.log(last3 + 1.0), fav, sess, r2, spike,
            math.log(age))


# The fitted model as one table: (weight, mean, scale) per signal.
MODEL_TABLE = tuple(zip(WEIGHTS, MEANS, SCALES))


def breakout_odds(signals):
    """Logistic probability that the game breaks out in 30 days."""
    z = BIAS
    for (w, mu, sd), x in zip(MODEL_TABLE, signals):
        z += w * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    ez = math.exp(z)
    return ez / (1.0 + ez)


def week_drift(games):
    """Median daily log-slope across all games: the week's character."""
    slopes = []
    for game in games:
        daily = [float(v) for v in game.get("daily_visits", [])]
        if not daily:
            continue
        slope, _i, _r = linfit(list(range(len(daily))),
                               [math.log(v + 1.0) for v in daily])
        slopes.append(slope)
    if not slopes:
        return 0.0
    slopes.sort()
    mid = len(slopes) // 2
    if len(slopes) % 2:
        return slopes[mid]
    return (slopes[mid - 1] + slopes[mid]) / 2.0


def pick_budget(drift):
    """How many picks this kind of week deserves (0 = list nothing)."""
    for edge, cap in DRIFT_BANDS:
        if drift >= edge:
            return cap
    return 0


def find_case_paths():
    """Find (input_path, output_path) for this run.

    Precedence: argv, then env, then the grader's /input + /output
    mounts (one case file per run), then the current directory.
    """
    in_path = None
    out_path = None
    if len(sys.argv) > 1:
        in_path = sys.argv[1]
    if len(sys.argv) > 2:
        out_path = sys.argv[2]
    if in_path is None:
        in_path = os.environ.get("MAKEFUN_INPUT") or os.environ.get("ENTRY_IN")
    if out_path is None:
        out_path = os.environ.get("ENTRY_OUT") or os.environ.get("MAKEFUN_OUTPUT")
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if in_path is None and os.path.isdir(in_dir):
        names = sorted(n for n in os.listdir(in_dir)
                       if n.endswith(".in") or n.endswith(".json"))
        if names:
            in_path = os.path.join(in_dir, names[0])
    if in_path is None and os.path.isdir("/input"):
        names = sorted(os.listdir("/input"))
        if names:
            in_path = os.path.join("/input", names[0])
    if in_path is None:
        in_path = "input.json"
    case_id = os.path.splitext(os.path.basename(in_path))[0]
    if out_path is not None and os.path.isdir(out_path):
        out_path = os.path.join(out_path, case_id + ".out")
    if out_path is None:
        if os.path.isdir(out_dir):
            out_path = os.path.join(out_dir, case_id + ".out")
        elif os.path.isdir("/output"):
            out_path = os.path.join("/output", case_id + ".out")
        else:
            out_path = case_id + ".out"
    return in_path, out_path


def choose_picks(snapshot):
    """Return the ranked pick list for one snapshot dict."""
    games = snapshot.get("games", []) or []
    budget = pick_budget(week_drift(games))
    if budget == 0:
        return []
    scored = []
    for game in games:
        if float(game.get("visits", 0) or 0) >= ELIGIBLE_VISITS:
            continue
        odds = breakout_odds(game_signals(game))
        scored.append((odds, str(game.get("id", ""))))
    scored.sort(key=lambda item: (-item[0], item[1]))
    picks = [gid for odds, gid in scored[:budget] if odds >= MIN_PROB]
    return picks[:MAX_PICKS]


def main():
    in_path, out_path = find_case_paths()
    with open(in_path, "r", encoding="utf-8") as fh:
        snapshot = json.load(fh)
    picks = choose_picks(snapshot)
    parent = os.path.dirname(out_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump({"ranked": picks}, fh)
        fh.write("\n")


if __name__ == "__main__":
    main()
