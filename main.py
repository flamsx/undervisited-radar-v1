"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot (JSON) from /input/<id>.in, writes {"ranked": [...]} to
/output/<id>.out. At most 10 eligible games (visits < 25,000), likeliest first.

Method (fitted on the 12 labelled practice snapshots, leave-one-snapshot-out
11/12 at the dev bar of 0.4):

1. Clean each game's 14 daily counts: a one-day spike (and its decay tail) is
   removed by an iterative median filter, so spikes do not fake growth.
2. Fit a linear model for log(visits in the 30 days after the snapshot) on
   the cleaned level, growth slopes, favorites share, session length, the
   visits still needed to reach 100k, spike size/recency, age and quality
   interactions. The fitted weights are the constants below.
3. Turn the prediction into P(breakout) with the model's residual spread and
   rank eligible games by it.
4. Pick how many to list from the week's platform drift, measured on the
   established games (visits >= 25,000): drift < 0.95 means a week where
   nothing breaks out, so list nothing; drift >= 1.15 means a viral week,
   list 10; otherwise list 5. Listing extra games past the true number of
   breakouts only dilutes the score, so the count adapts to the week.

Stdlib only, deterministic, no network, no randomness.
"""

import json
import math
import os
import statistics
import sys

# --- fitted weights: OLS on log(30-day future visits), 2,325 eligible games
# --- from the 12 practice snapshots (ridge 3.0, standardized features).
CONST = 8.008203
COEF = {
    "log_level": 0.401912, "slope": 0.09902, "slope14": 0.953182,
    "trend": -0.013234, "fav": 0.039742, "sess": 0.068396,
    "log_req": -0.594978, "log_spike": 0.054636, "spike_age": -0.042397,
    "log_age": -0.111899, "log_vis": -0.0143, "last_ratio": 0.010128,
    "log_base": 0.452657, "lvl_vs_base": -0.280601, "new": -0.10645,
    "slope_x_fav": 0.035087, "slope_x_sess": 0.065795,
    "new_x_fav": 0.056387, "slope_x_new": -0.412676,
}
MEAN = {
    "log_level": 1.981238, "slope": 0.000078, "slope14": 0.003734,
    "trend": 0.015913, "fav": 0.052467, "sess": 13.89871,
    "log_req": 1.513002, "log_spike": 0.302186, "spike_age": 5.462796,
    "log_age": 1.551636, "log_vis": 3.500167, "last_ratio": -0.001936,
    "log_base": 1.965862, "lvl_vs_base": 0.015376, "new": 0.165161,
    "slope_x_fav": 0.001445, "slope_x_sess": 0.001608,
    "new_x_fav": 0.008093, "slope_x_new": -0.001414,
}
STD = {
    "log_level": 0.657339, "slope": 0.08994, "slope14": 0.0749,
    "trend": 0.271793, "fav": 0.029847, "sess": 7.748136,
    "log_req": 0.669532, "log_spike": 0.365772, "spike_age": 4.712191,
    "log_age": 0.686942, "log_vis": 0.571671, "last_ratio": 0.092267,
    "log_base": 0.657906, "lvl_vs_base": 0.119792, "new": 0.371326,
    "slope_x_fav": 0.052687, "slope_x_sess": 0.134478,
    "new_x_fav": 0.25168, "slope_x_new": 0.044483,
}
RESID_SD = 0.611982
FEATURES = list(COEF.keys())


def clean_series(d):
    """Baseline + spike-free (index, value) points of one daily series."""
    vals = [v for v in d if v > 0]
    if not vals:
        return 1.0, [], 1.0, 99
    med = statistics.median(vals)
    for _ in range(3):
        keep = [v for v in vals if v <= 3 * med]
        if not keep:
            break
        m2 = statistics.median(keep)
        if abs(m2 - med) < 1:
            med = m2
            break
        med = m2
    base = max(med, 1)
    mx = max(d)
    si = d.index(mx)
    clean = [(i, v) for i, v in enumerate(d) if 0 < v <= 3 * base]
    return base, clean, mx / base, (len(d) - 1 - si)


def log_slope(pts):
    if len(pts) < 3:
        return 0.0, len(pts)
    xs = [p[0] for p in pts]
    ys = [math.log(p[1]) for p in pts]
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    if not den:
        return 0.0, len(pts)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den, len(pts)


def features(g):
    d = g["daily_visits"]
    n = len(d)
    base, clean, spike_ratio, spike_age = clean_series(d)
    recent = [(i, v) for i, v in clean if i >= n - 7]
    if len(recent) < 3:
        recent = clean[-7:]
    slope, _ = log_slope(recent)
    slope14, _ = log_slope(clean)
    tail = [v for i, v in clean if i >= n - 5]
    level = statistics.median(tail) if tail else base
    last_clean = clean[-1][1] if clean else base
    need = (100000 - g["visits"]) / 30.0
    fav = g.get("favorites", 0) / max(g["visits"], 1)
    sess = g.get("avg_session_min", 13.0)
    cv = [v for _, v in clean]
    if len(cv) >= 6:
        trend = math.log(max(sum(cv[-3:]) / 3, 1) / max(sum(cv[-6:-3]) / 3, 1))
    elif len(cv) >= 2:
        trend = math.log(max(cv[-1], 1) / max(cv[0], 1))
    else:
        trend = 0.0
    new = 1.0 if g.get("days_since_release", 30) <= 7 else 0.0
    return {
        "log_level": math.log10(max(level, 1)),
        "slope": slope,
        "slope14": slope14,
        "trend": trend,
        "fav": fav,
        "sess": sess,
        "log_req": math.log10(max(need / max(level, 1), 0.01)),
        "log_spike": math.log10(max(spike_ratio, 1)),
        "spike_age": min(spike_age, 14),
        "log_age": math.log10(max(g["days_since_release"], 1)),
        "log_vis": math.log10(max(g["visits"], 1)),
        "last_ratio": math.log10(max(last_clean, 1) / max(level, 1)),
        "log_base": math.log10(max(base, 1)),
        "lvl_vs_base": math.log10(max(level, 1) / max(base, 1)),
        "new": new,
        "slope_x_fav": slope * (fav - 0.05) * 20,
        "slope_x_sess": slope * (sess - 13) / 5,
        "new_x_fav": new * (fav - 0.05) * 20,
        "slope_x_new": slope * new,
    }


def p_breakout(g):
    x = features(g)
    lp = CONST + sum(
        COEF[k] * (x[k] - MEAN[k]) / STD[k] for k in FEATURES
    )
    need_log = math.log(max(100000 - g["visits"], 1))
    z = (lp - need_log) / RESID_SD
    return 0.5 * (1 + math.erf(z / math.sqrt(2)))


def week_drift(games):
    est = [g for g in games if g["visits"] >= 25000]
    if len(est) < 10:
        return 1.0
    n = len(est[0]["daily_visits"])
    t = [sum(g["daily_visits"][i] for g in est) for i in range(n)]
    d3 = (sum(t[-3:]) / 3) / max(sum(t[:3]) / 3, 1)
    d7 = (sum(t[-7:]) / 7) / max(sum(t[:7]) / 7, 1)
    return (d3 + d7) / 2


def rank(snapshot):
    games = snapshot["games"]
    drift = week_drift(games)
    if drift < 0.95:
        return []
    k = 10 if drift >= 1.15 else 5
    scored = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        scored.append((p_breakout(g), g["id"]))
    scored.sort(key=lambda p: (-p[0], p[1]))
    return [gid for _, gid in scored[:k]]


def find_input():
    # Mounts reach the program as /input + /output inside a container, and as
    # MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR on the process driver.
    for d in (os.environ.get("MAKEFUN_INPUT_DIR") or "", "/input", "input"):
        if not d:
            continue
        try:
            names = sorted(f for f in os.listdir(d) if f.endswith(".in"))
        except OSError:
            continue
        if names:
            return os.path.join(d, names[0]), names[0][:-3]
    if len(sys.argv) > 1:
        return sys.argv[1], os.path.splitext(os.path.basename(sys.argv[1]))[0]
    raise SystemExit("no input file found")


def output_dir():
    for d in (os.environ.get("MAKEFUN_OUTPUT_DIR") or "", "/output", "output"):
        if d and os.path.isdir(d):
            return d
    return os.environ.get("MAKEFUN_OUTPUT_DIR") or "output"


def main():
    in_path, case_id = find_input()
    with open(in_path, "r", encoding="utf-8") as f:
        snapshot = json.load(f)
    ranked = rank(snapshot)
    out_dir = output_dir()
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, case_id + ".out")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"ranked": ranked}) + "\n")


if __name__ == "__main__":
    main()
