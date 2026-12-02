"""RMSE between bids / predicted reserve and the reserve delivered under the TRUE arrival rates.

For every policy pickle results/seed<S>/SOC_B_policy_results_DP_eps<E>_100_CDP_0.9.pkl:
  pred_*  : reserve the optimizer expects (arrivals = estimated lambda)
  true_*  : reserve of the same policy when arrivals = true lambda (expected value, no sampling)
  margin  : true reserve - bid          (negative = bid not deliverable on average)
  err     : true reserve - predicted    (estimation-induced reserve error)
RMSE is taken over the hours with a positive bid, per (seed, eps), then summarized over seeds.
"""
import argparse, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm

from SOC_bid_validation import parse_policy_output, simulate_single_path
from lam_price_setting import read_daily_prices


def load_true_lam(path, pkl):
    if path is not None:
        p = Path(path)
        if p.suffix == ".npy":
            return np.load(p)
        with open(p, "rb") as f:
            return np.asarray(pickle.load(f)["lambda"])   # e.g. the Oracle policy pickle
    with open(pkl, "rb") as f:
        r = pickle.load(f)
    for k in ("real_lam", "real_lambda"):
        if k in r:
            return np.asarray(r[k])
    raise ValueError("Pass --true-lam (.npy or a pickle with key 'lambda', e.g. the Oracle one)")


def hourly_reserve(r, steps_per_hour):
    r = np.asarray(r)
    return np.array([r[h*steps_per_hour:(h+1)*steps_per_hour].min()
                     for h in range(len(r)//steps_per_hour)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--eps", type=float, nargs="+", required=True)
    ap.add_argument("--method", default="CDP")
    ap.add_argument("--true-lam", default=None)
    ap.add_argument("--scale", type=int, default=100)
    ap.add_argument("--p-rate", type=float, default=12.0)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--out", type=Path, default=Path("results/seed_analysis/reserve_rmse.csv"))
    args = ap.parse_args()

    prices = read_daily_prices("data/fcrd_price.csv", "data/spot_price.csv")
    p_bup = np.mean([prices[d]["fcrd_down"] for d in range(60)], axis=0)    # as in validate_bids
    p_bdn = np.mean([prices[d]["fcrd_up"] for d in range(60)], axis=0)
    el_price = np.zeros(int(round(24 / args.dt)))

    rows = []
    for seed in args.seeds:
        for eps in args.eps:
            pkl = args.results_dir / f"seed{seed}" / f"SOC_B_policy_results_DP_eps{eps}_{args.scale}_{args.method}_0.9.pkl"
            if not pkl.exists():
                print("missing", pkl); continue
            parsed = parse_policy_output(pkl)
            lam_true = load_true_lam(args.true_lam, pkl)
            T = parsed.lam.shape[1]
            sph = int(round(1 / args.dt))

            def run(arrivals):
                r_up, r_dn, _, _ = simulate_single_path(
                    arrivals=arrivals, lam=parsed.lam, bias=parsed.bias, status=parsed.status,
                    z=parsed.z, y=parsed.y, Mz=parsed.Mz, My=parsed.My, dt=args.dt,
                    p_rate=args.p_rate, el_price=el_price, p_bup=p_bup, p_bdown=p_bdn,
                    negative_flow=0)
                return hourly_reserve(np.maximum(r_up, 0), sph), hourly_reserve(np.maximum(r_dn, 0), sph)

            pred_up, pred_dn = run(parsed.lam.astype(float))          # estimated rates
            true_up, true_dn = run(lam_true.astype(float))            # true rates

            for h in range(len(parsed.bid_up)):
                bu, bd = parsed.bid_up[h], parsed.bid_down[h]
                rows.append(dict(seed=seed, eps=eps, hour=h, bid_up=bu, bid_down=bd,
                                 pred_up=pred_up[h], pred_down=pred_dn[h],
                                 true_up=true_up[h], true_down=true_dn[h],
                                 margin_up=true_up[h] - (bu + 0.2 * bd),
                                 margin_down=true_dn[h] - bd))

    df = pd.DataFrame(rows)
    df["err_up"] = df["true_up"] - df["pred_up"]
    df["err_down"] = df["true_down"] - df["pred_down"]
    df["has_bid"] = (df["bid_up"] + df["bid_down"]) > 1e-3
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out.with_name("reserve_error_hourly.csv"), index=False)

    rmse = lambda x: float(np.sqrt(np.mean(np.square(x)))) if len(x) else np.nan
    per_run = (df[df.has_bid].groupby(["eps", "seed"])
               .apply(lambda g: pd.Series(dict(
                   rmse_margin_up=rmse(g.margin_up), rmse_margin_down=rmse(g.margin_down),
                   rmse_err_up=rmse(g.err_up), rmse_err_down=rmse(g.err_down),
                   bias_err_up=g.err_up.mean(), bias_err_down=g.err_down.mean(),
                   frac_short=((g.margin_up < 0) | (g.margin_down < 0)).mean())))
               .reset_index())
    per_run.to_csv(args.out, index=False)
    summary = per_run.groupby("eps").agg(["mean", "std"]).drop(columns="seed")
    print(summary.round(2).to_string())



    df = pd.read_csv("results/seed_analysis/reserve_error_hourly.csv")
    k = norm.ppf(1 - 0.1/2)                       # per-constraint kappa (beta = 0.1)
    d = df[df.has_bid].copy()
    d["buf_down"] = d.pred_down - d.bid_down
    d["buf_up"]   = d.pred_up - (d.bid_up + 0.2*d.bid_down)

    for s in ("up", "down"):
        ok = d[f"buf_{s}"] > 1
        d.loc[ok, f"z_{s}"]    = k * d.loc[ok, f"err_{s}"] / d.loc[ok, f"buf_{s}"]   # error in std units
        d.loc[ok, f"succ_{s}"] = norm.cdf(k + d.loc[ok, f"z_{s}"])

    print(d.groupby(["eps", "hour"])[["z_down", "succ_down", "z_up", "succ_up"]]
            .mean().round(2).to_string())
    print(d.groupby("eps")[["z_up", "z_down"]].std().round(2))   # should be well below 1


if __name__ == "__main__":
    main()