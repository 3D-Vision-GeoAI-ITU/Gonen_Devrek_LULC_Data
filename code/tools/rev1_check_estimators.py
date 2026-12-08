"""
Monte Carlo check of the design-based estimators in lib/accuracy.py.

A finite population (3 strata, 7 classes) with a map and a reference class per pixel is sampled
repeatedly by stratified random sampling. For OA, UA and PA of two classes and a paired OA difference the
script reports bias, the empirical SD of the estimates against the mean estimated SE, and the coverage
of the 95 % confidence intervals, for 300 points per stratum (pass/fail check of the formulas) and for
60 points per stratum (the revised design). With 60 points, UA/PA of a class whose errors fall in a
large stratum are carried by very few heavily weighted points and the intervals under-cover: report
this as a limitation of the sample size, not of the estimator.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402

from lib.accuracy import Design, paired_oa_difference  # noqa: E402

rng = np.random.default_rng(0)
N = {"A": 60000, "B": 15000, "C": 5000}
classes = list(range(1, 8))
pop = {}
for h, n in N.items():
    strat_class = {"A": 1, "B": 3, "C": 6}[h]
    ref = np.where(rng.random(n) < 0.8, strat_class, rng.choice(classes, n))
    m1 = np.where(rng.random(n) < 0.85, ref, rng.choice(classes, n))
    m2 = np.where(rng.random(n) < 0.80, ref, rng.choice(classes, n))
    pop[h] = (ref, m1, m2)
R = np.concatenate([pop[h][0] for h in N]); M1 = np.concatenate([pop[h][1] for h in N])
M2 = np.concatenate([pop[h][2] for h in N])
truth = {"OA": (R == M1).mean(), "UA3": ((R == 3) & (M1 == 3)).sum() / (M1 == 3).sum(),
         "PA6": ((R == 6) & (M1 == 6)).sum() / (R == 6).sum(), "dOA": (R == M1).mean() - (R == M2).mean()}

def simulate(nh, reps=2000):
  est = {k: [] for k in truth}
  ses = {k: [] for k in truth}
  cover = {k: 0 for k in truth}
  n_h = {h: nh for h in N}
  for _ in range(reps):
    keys, r, a, b = [], [], [], []
    for h in N:
        idx = rng.choice(N[h], n_h[h], replace=False)
        keys += [h] * n_h[h]
        r.append(pop[h][0][idx]); a.append(pop[h][1][idx]); b.append(pop[h][2][idx])
    r, a, b = map(np.concatenate, (r, a, b))
    des = Design(keys, N)
    vals = {"OA": des.proportion(r == a), "UA3": des.ratio((r == 3) & (a == 3), a == 3),
            "PA6": des.ratio((r == 6) & (a == 6), r == 6)}
    dd = paired_oa_difference(des, r, a, b)
    vals["dOA"] = (dd["dOA"], dd["dOA_se"] ** 2)
    for k, (e, v) in vals.items():
        est[k].append(e)
        ses[k].append(np.sqrt(v))
        cover[k] += abs(e - truth[k]) <= 1.96 * np.sqrt(v)
  ok = True
  print(f"--- {nh} points per stratum")
  for k in truth:
    bias = np.mean(est[k]) - truth[k]
    sd, se = np.std(est[k]), np.median(ses[k])
    cov = cover[k] / reps
    print(f"{k:4s} true {truth[k]:.4f} bias {bias:+.4f}  empirical SD {sd:.4f}  median SE {se:.4f}  coverage {cov:.3f}")
    ok &= abs(bias) < 0.01 and abs(se / sd - 1) < 0.15
  return ok


ok = simulate(300)
simulate(60)
print("OK" if ok else "CHECK FAILED")
