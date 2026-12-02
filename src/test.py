import numpy as np
from collections import defaultdict
from scipy.stats import norm


def true_success(z, y, bid_up, bid_down, Mz_sol, My_sol,
                 lam_hat, lam_true, flex_state, p_rate, dt, T):
    """
    Success probability of a solved bid when arrivals follow the TRUE rates.

    The realized flows are z = z_bar + sum_k M_{t,k} (a_k - lam_hat_k), so with
    a_k ~ Pois(lam_true_k):
        E[r_t]   = r_bar_t + p_rate * sum sens[t,k,j] * (lam_true - lam_hat)[j,k]
        Var[r_t] = p_rate^2 * sum sens[t,k,j]^2 * lam_true[j,k]
    Returns per-interval failure probabilities (up, down) and the Bonferroni
    bound on the joint success of each hour.
    """
    flex = set(flex_state)
    sens_up = defaultdict(float)
    sens_dn = defaultdict(float)
    for (t, k, j, i), v in Mz_sol.items():
        if i in flex:
            sens_up[t, k, j] += v
    for (t, k, j, i), v in My_sol.items():
        if i in flex:
            sens_dn[t, k, j] += v

    flex_idx = sorted(flex)
    r_up_bar = p_rate * z[flex_idx, :].sum(axis=0)
    r_dn_bar = p_rate * y[flex_idx, :].sum(axis=0)

    mean_up, var_up = r_up_bar.copy(), np.zeros(T)
    mean_dn, var_dn = r_dn_bar.copy(), np.zeros(T)
    for (t, k, j), s in sens_up.items():
        mean_up[t] += p_rate * s * (lam_true[j, k] - lam_hat[j, k])
        var_up[t] += (p_rate * s) ** 2 * lam_true[j, k]
    for (t, k, j), s in sens_dn.items():
        mean_dn[t] += p_rate * s * (lam_true[j, k] - lam_hat[j, k])
        var_dn[t] += (p_rate * s) ** 2 * lam_true[j, k]

    h_of = np.array([int(t * dt) for t in range(T)])
    req_up = bid_up[h_of] + 0.2 * bid_down[h_of]
    req_dn = bid_down[h_of]

    def fail(mean, var, req):
        sd = np.sqrt(np.maximum(var, 1e-12))
        return norm.cdf((req - mean) / sd)

    f_up = fail(mean_up, var_up, req_up)
    f_dn = fail(mean_dn, var_dn, req_dn)

    H = h_of.max() + 1
    joint = np.ones(H)
    for t in range(T):
        joint[h_of[t]] -= f_up[t] + f_dn[t]
    return f_up, f_dn, np.clip(joint, 0, 1)


# Usage, inside your experiment loop after cooptimization(...):
#   f_up, f_dn, joint = true_success(z, y, bid_up, bid_down, Mz_sol, My_sol,
#                                    lam_hat, lam_true, flex_state, p_rate, dt, T)
#   print(np.round(joint, 3))     # per-hour success under the true rates
# Average `joint` over many seeds and compare with 1 - beta.