"""08b_bkmr.py
Bayesian kernel machine regression (BKMR) for the five metals, written in NumPyro (JAX).

R's bkmr was dropped from the R pipeline (5.5 hours for 10,000 iterations, and its
sampler got stuck). This is a re-implementation of the same model, made fast in two ways:
  - Gaussian predictive process with 100 knots (k-means centres), so every likelihood
    evaluation costs O(n m^2) instead of O(n^3); the metal surface AND the covariate
    coefficients are integrated out analytically (Woodbury identity), so only 7
    continuous parameters (sigma, tau, five r's) are sampled
  - gradient-based sampling (NUTS) for the continuous parameters, plus Gibbs updates
    of the 0/1 inclusion indicators (NumPyro's DiscreteHMCGibbs), compiled with JAX

Model (outcome and continuous covariates standardized; metals log, standardized):
    SBP = X beta + h(z) + e,      e ~ N(0, sigma^2)
    h ~ Gaussian process, kernel K(z, z') = exp(-sum_j delta_j r_j (z_j - z'_j)^2)
    delta_j ~ Bernoulli(0.5)  (metal j in or out: posterior inclusion probability, PIP)
    r_j ~ LogNormal(0, 1), tau (variance of h) ~ HalfNormal(1),
    sigma ~ LogNormal(log s0, 1) with s0 the covariates-only residual SD,
    beta ~ N(0, 10^2) (integrated out)
Differences from R's bkmr: different (weakly informative) priors, the predictive-process
approximation, and NUTS instead of Metropolis steps. Treat it as a cross-check.

Usage:  python 08b_bkmr.py pilot      quick check: 1 chain x (150 + 150), ~2 minutes
        python 08b_bkmr.py            full run: 2 chains x (1000 warm-up + 1000 draws),
                                      then the summaries and figures
        python 08b_bkmr.py summary    summaries and figures only, from the saved draws
                                      (data/processed/bkmr_samples.npz)
Outputs: output/tables/mixture_bkmr_*.csv, output/figures/mixture_bkmr_*.png
"""
import os
import sys
import time

MODE = sys.argv[1] if len(sys.argv) > 1 else "full"
PILOT, SUMMARY_ONLY = MODE == "pilot", MODE == "summary"
N_CHAINS = 1 if PILOT else 2
os.environ.setdefault("XLA_FLAGS", f"--xla_force_host_platform_device_count={N_CHAINS}")

import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from jax.scipy.linalg import cho_solve, solve_triangular
from numpyro.diagnostics import summary
from numpyro.infer import MCMC, NUTS, DiscreteHMCGibbs
from sklearn.cluster import KMeans

from common import PROC, TAB, FIG, METALS, METAL_LABS, METAL_UNITS, LEVELS, load_imputations, log_axis

jax.config.update("jax_enable_x64", True)
numpyro.set_host_device_count(N_CHAINS)
WARMUP, DRAWS = (150, 150) if PILOT else (1000, 1000)
N_KNOTS, JITTER = 100, 1e-6

# ---- data ----------------------------------------------------------------------------------
d = load_imputations()[0]
std = lambda x: (x - x.mean()) / x.std()
Zraw = np.column_stack([np.log(d[m]) for m in METALS])
z_mean, z_sd = Zraw.mean(0), Zraw.std(0)
Z = (Zraw - z_mean) / z_sd
age_s = std(d["age"].to_numpy(float))
cols = [age_s, age_s ** 2, (d["sex"] == "Female").astype(float).to_numpy()]
for v in ["pir", "bmi", "egfr"]:
    cols.append(std(d[v].to_numpy(float)))
cols.append(std(np.log(d["cotinine"].to_numpy(float))))
cols.append(d["diabetes"].to_numpy(float))
for v in ["race", "educ", "smoke", "alcohol"]:
    for lev in LEVELS[v][1:]:
        cols.append((d[v] == lev).astype(float).to_numpy())
X = np.column_stack([np.ones(len(d))] + cols)
y_mean, y_sd = d["sbp_adj"].mean(), d["sbp_adj"].std()
y = (d["sbp_adj"].to_numpy() - y_mean) / y_sd
knots = KMeans(N_KNOTS, n_init=4, random_state=1).fit(Z).cluster_centers_
print(f"n = {len(y)}, covariate columns = {X.shape[1]}, knots = {N_KNOTS}, "
      f"chains = {N_CHAINS}, warm-up = {WARMUP}, draws = {DRAWS}")

Zj, Xj, yj, Kn = map(jnp.asarray, (Z, X, y, knots))


def kernel(A, B, r):
    d2 = ((A[:, None, :] - B[None, :, :]) ** 2 * r).sum(-1)
    return jnp.exp(-d2)


def low_rank_factor(Zs, r):
    """A such that h(Zs) = A v with v ~ N(0, tau I): A = K(Zs, knots) L^-T, K(knots) = L L^T."""
    Kmm = kernel(Kn, Kn, r) + JITTER * jnp.eye(N_KNOTS)
    L = jnp.linalg.cholesky(Kmm)
    return solve_triangular(L, kernel(Zs, Kn, r).T, lower=True).T


BETA_SD = 10.0
P_COV = X.shape[1]


def posterior_parts(A, sigma, tau):
    """Joint Gaussian posterior of u = (v, beta) given the hyperparameters:
    prior u ~ N(0, Lambda), Lambda = diag(tau I_m, BETA_SD^2 I_p); y = W u + e, W = [A, X].
    Returns the Cholesky factor of the posterior precision, W'y / sigma^2 and diag(Lambda^-1)."""
    W = jnp.concatenate([A, Xj], axis=1)
    s2 = sigma ** 2
    lam_inv = jnp.concatenate([jnp.full(N_KNOTS, 1 / tau), jnp.full(P_COV, 1 / BETA_SD ** 2)])
    P = jnp.diag(lam_inv) + W.T @ W / s2
    return jnp.linalg.cholesky(P), W.T @ yj / s2, lam_inv


# The residual SD is pinned down very precisely by n = 5,547, which makes the sampler take
# tiny steps. It is therefore sampled on a rescaled log scale around the covariates-only
# OLS residual SD s0: log(sigma) = log(s0) + 0.02 * eps, eps ~ N(0, 50), i.e. a
# LogNormal(log s0, 1) prior on sigma -- weakly informative, but well scaled for NUTS.
S0 = float(np.std(y - X @ np.linalg.lstsq(X, y, rcond=None)[0]))


def model():
    eps = numpyro.sample("eps", dist.Normal(0, 50))
    sigma = numpyro.deterministic("sigma", S0 * jnp.exp(0.02 * eps))
    tau = numpyro.sample("tau", dist.HalfNormal(1.0))
    r = numpyro.sample("r", dist.LogNormal(0, 1).expand([5]))
    delta = numpyro.sample("delta", dist.Bernoulli(0.5).expand([5]))
    A = low_rank_factor(Zj, r * delta)
    Lp, b, lam_inv = posterior_parts(A, sigma, tau)
    n = yj.shape[0]
    # y ~ N(0, sigma^2 I + W Lambda W'): Woodbury identity and matrix determinant lemma
    quad = yj @ yj / sigma ** 2 - b @ cho_solve((Lp, True), b)
    logdet = n * jnp.log(sigma ** 2) - jnp.log(lam_inv).sum() + 2 * jnp.log(jnp.diag(Lp)).sum()
    numpyro.factor("marginal_lik", -0.5 * (logdet + quad + n * jnp.log(2 * jnp.pi)))


SAMPLES = PROC / ("bkmr_pilot_samples.npz" if PILOT else "bkmr_samples.npz")
if SUMMARY_ONLY:
    post = dict(np.load(SAMPLES))
    print(f"loaded saved draws from {SAMPLES.name}")
else:
    kernel_ = DiscreteHMCGibbs(NUTS(model, target_accept_prob=0.85), modified=True)
    mcmc = MCMC(kernel_, num_warmup=WARMUP, num_samples=DRAWS, num_chains=N_CHAINS,
                chain_method="parallel" if N_CHAINS > 1 else "sequential", progress_bar=True)
    t0 = time.time()
    mcmc.run(jax.random.PRNGKey(2026))
    print(f"MCMC time: {(time.time() - t0) / 60:.1f} min")
    post = {k: np.asarray(v) for k, v in mcmc.get_samples(group_by_chain=True).items()}
    np.savez(SAMPLES, **post)     # saved before any summary, so the MCMC never has to be rerun
    print(f"draws saved to {SAMPLES.name}")

# ---- health checks ---------------------------------------------------------------------------
diag = summary({k: post[k] for k in ["sigma", "tau", "r"]}, group_by_chain=True)
print("\nparameter      mean     sd   n_eff   r_hat")
for k in ["sigma", "tau"]:
    s = diag[k]
    print(f"{k:10s} {float(s['mean']):8.4f} {float(s['std']):6.4f} {float(s['n_eff']):7.0f} {float(s['r_hat']):7.3f}")
for j, m in enumerate(METALS):
    s = diag["r"]
    print(f"r[{m:9s}] {float(s['mean'][j]):7.3f} {float(s['std'][j]):6.3f} {float(s['n_eff'][j]):7.0f} {float(s['r_hat'][j]):7.3f}")
flat = {k: np.asarray(v).reshape(-1, *np.asarray(v).shape[2:]) for k, v in post.items()}
pip = flat["delta"].mean(0)
pips = pd.DataFrame({"Metal": [METAL_LABS[m] for m in METALS], "PIP": pip.round(3)})
print(pips.to_string(index=False))
pips.to_csv(TAB / ("mixture_bkmr_pilot_pips.csv" if PILOT else "mixture_bkmr_pips.csv"), index=False)

fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
for c in range(N_CHAINS):
    ax[0].plot(np.asarray(post["tau"][c]), lw=0.6)
    ax[1].plot(np.asarray(post["sigma"][c]), lw=0.6)
    ax[2].plot(np.asarray(post["r"][c][:, 0] * post["delta"][c][:, 0]), lw=0.6)
for a, t in zip(ax, ["tau (variance of h, SD units)", "sigma (residual SD, SD units)",
                     "r x delta for lead"]):
    a.set(title=t, xlabel="draw")
fig.tight_layout()
fig.savefig(FIG / ("mixture_bkmr_pilot_trace.png" if PILOT else "mixture_bkmr_trace.png"), dpi=100)
plt.close(fig)
if PILOT:
    print("\nPilot done. Healthy if tau is clearly above 0 and moves, r_hat is not reported as nan,"
          " and the PIPs differ between metals. Then run the full version.")
    sys.exit()

# ---- posterior summaries of h (exact draws of the surface given each parameter draw) ----------
rng = np.random.default_rng(1)
idx = rng.choice(len(flat["tau"]), 300, replace=False)


@jax.jit
def h_draw(Zstar, sigma, tau, r, delta, key):
    """One draw of h at Zstar: exact draw of (v, beta) given the hyperparameter draw."""
    re = r * delta
    A = low_rank_factor(Zj, re)
    As = low_rank_factor(Zstar, re)
    Lp, b, _ = posterior_parts(A, sigma, tau)
    mean = cho_solve((Lp, True), b)
    u = mean + solve_triangular(Lp.T, jax.random.normal(key, (N_KNOTS + P_COV,)), lower=False)
    return As @ u[:N_KNOTS]


def h_samples(Zstar):
    Zs = jnp.asarray(Zstar)
    keys = jax.random.split(jax.random.PRNGKey(7), len(idx))
    return np.array([h_draw(Zs, flat["sigma"][i], flat["tau"][i], flat["r"][i],
                            flat["delta"][i], k) for i, k in zip(idx, keys)]) * y_sd   # mmHg


q_of = lambda p: np.quantile(Z, p, axis=0)
summ = lambda x: (x.mean(0), x.std(0), *np.percentile(x, [2.5, 97.5], axis=0))

# overall: all metals at a percentile vs all at the median
qs = np.round(np.arange(0.1, 0.91, 0.1), 2)
hs = h_samples(np.vstack([q_of(q) for q in qs]))
diff = hs - hs[:, [list(qs).index(0.5)]]
m_, s_, lo, hi = summ(diff)
overall = pd.DataFrame({"quantile": qs, "est": m_, "sd": s_, "lower": lo, "upper": hi}).round(3)
print(overall.to_string(index=False))
overall.to_csv(TAB / "mixture_bkmr_overall.csv", index=False)

# single metal: P75 vs P25 of one metal, others at their 25th / 50th / 75th percentile
rows = []
for qf in (0.25, 0.5, 0.75):
    for j, m in enumerate(METALS):
        base = q_of(qf)
        lo_z, hi_z = base.copy(), base.copy()
        lo_z[j], hi_z[j] = q_of(0.25)[j], q_of(0.75)[j]
        hsj = h_samples(np.vstack([lo_z, hi_z]))
        dd = hsj[:, 1] - hsj[:, 0]
        rows.append({"q.fixed": qf, "Metal": METAL_LABS[m], "est": dd.mean(), "sd": dd.std(),
                     "lower": np.percentile(dd, 2.5), "upper": np.percentile(dd, 97.5)})
single = pd.DataFrame(rows).round(3)
print(single.to_string(index=False))
single.to_csv(TAB / "mixture_bkmr_single.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
ok = overall["sd"] > 0
ov = overall[ok]
ax[0].errorbar(ov["quantile"], ov["est"], yerr=[ov["est"] - ov["lower"], ov["upper"] - ov["est"]],
               fmt="o", color="k", capsize=3)
ax[0].plot(0.5, 0, "o", color="k")
ax[0].axhline(0, ls=":")
ax[0].set(xlabel="Percentile of all five metals", ylabel="SBP difference vs. all at median (mmHg)",
          title="BKMR: overall mixture effect")
cols_q = {0.25: "steelblue", 0.5: "black", 0.75: "firebrick"}
for j, m in enumerate(METALS):
    pos = 5 - j
    for k, (qf, c) in enumerate(cols_q.items()):
        r_ = single[(single["q.fixed"] == qf) & (single.Metal == METAL_LABS[m])].iloc[0]
        yy = pos + (k - 1) * 0.2
        ax[1].plot([r_.lower, r_.upper], [yy, yy], color=c, lw=2)
        ax[1].plot(r_.est, yy, "o", color=c, label=f"others at {int(qf * 100)}th" if j == 0 else None)
ax[1].set_yticks(range(5, 0, -1), [METAL_LABS[m] for m in METALS])
ax[1].axvline(0, ls=":")
ax[1].set(xlabel="SBP difference, 75th vs 25th percentile of one metal (mmHg)", title="BKMR: single-metal effects")
ax[1].legend(loc="lower right")
fig.tight_layout()
fig.savefig(FIG / "mixture_bkmr_overall.png", dpi=110)
plt.close(fig)

# exposure-response curve per metal, others at their medians (5th-95th percentile)
fig, ax = plt.subplots(2, 3, figsize=(18, 11))
med = q_of(0.5)
for a, (j, m) in zip(ax.ravel(), enumerate(METALS)):
    grid = np.linspace(q_of(0.05)[j], q_of(0.95)[j], 40)
    Zg = np.tile(med, (len(grid) + 1, 1))
    Zg[:-1, j] = grid
    hs = h_samples(Zg)
    cur = hs[:, :-1] - hs[:, [-1]]                     # relative to the metal at its median
    mu, _, lo, hi = summ(cur)
    conc = np.exp(grid * z_sd[j] + z_mean[j])
    a.fill_between(conc, lo, hi, color="lightblue")
    a.plot(conc, mu, color="navy", lw=2.5)
    a.axhline(0, ls=":")
    log_axis(a)
    a.set(xlabel=f"{METAL_LABS[m]} ({METAL_UNITS[m]}, log scale)", ylabel="h(metal) vs. median (mmHg)",
          title=f"{METAL_LABS[m]} (PIP {pip[j]:.2f})")
ax[1, 2].axis("off")
fig.tight_layout()
fig.savefig(FIG / "mixture_bkmr_univariate.png", dpi=100)
plt.close(fig)
print("done")
