# Reference solution for a finished run of main.py: how far is the neural network from the TRUE optimum?
#
# compare_static_mixes.py only gives a lower bound (best constant mix). In the Black-Scholes model with constant
# parameters the optimum itself can be computed without a neural network, for any number of assets:
#   1. Rockafellar/Uryasev:  E[X] - beta*CVaR = max over xi of  E[X] + beta*(xi - E[(xi - X)+] / (1 - percentile)).
#      For a fixed threshold xi this is a standard dynamic programming (DP) problem, wealth is the only state.
#   2. Scaling y = X / xi: one DP per beta gives the result for all xi at once.
#   3. The value function is increasing and concave, so in every month only mean-variance efficient mixes can be
#      optimal. The choice of d weights becomes a choice along one curve (see efficient_mixes).
#   4. The state is a grid in log(y), discounted with the bank account. One step is a convolution (FFT).
# Approximation: the monthly return of a mix is treated as lognormal with the exact mean and variance. The strategy
# found is therefore simulated with the original asset model as an independent check.
#
# Usage (from the repository folder, with the virtual environment activated):
#   python optimal_benchmark.py runs/<timestamp>
#
# Reads    <run folder>/params.json and <run folder>/frontier.csv
# Writes   <run folder>/optimal_benchmark.png and <run folder>/optimal_benchmark.csv (only if all checks pass)
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only png files, no LaTeX needed
import matplotlib.pyplot as plt
import numpy as np
from scipy import fft
from scipy.optimize import minimize
from scipy.stats import norm


def load_market(params):
    """Drift, volatility and covariance per year of ALL assets (bank account = first asset without volatility)."""
    mu, sigma = np.array(params['mu']), np.array(params['sigma'])
    cov = np.outer(sigma, sigma) * np.array(params['correlationRiskyAssets'])
    if params['bankAccount']:
        mu = np.r_[params['r'], mu]
        cov = np.pad(cov, ((1, 0), (1, 0)))
    return mu, cov


def efficient_mixes(mu, cov, nbMixes):
    """Long-only mixes with the highest drift for their variance, from the lowest variance to the highest drift."""
    d = len(mu)
    best = np.eye(d)[mu.argmax()]
    path, w = [best], best
    scale = max(np.ptp(mu), 1e-6)
    for riskAversion in np.geomspace(0.02, 5000, 160):
        w = minimize(lambda x: (-(mu @ x) + riskAversion / 2 * x @ cov @ x) / scale, 0.9 * w + 0.1 / d,
                     jac=lambda x: (-mu + riskAversion * cov @ x) / scale, bounds=[(0., 1.)] * d,
                     constraints={'type': 'eq', 'fun': lambda x: x.sum() - 1., 'jac': lambda x: np.ones(d)},
                     method='SLSQP', options={'ftol': 1e-13, 'maxiter': 1000}).x
        w = np.clip(w, 0., None)
        w /= w.sum()
        path.append(w)
    if np.diag(cov).min() == 0.:
        path.append(np.eye(d)[np.diag(cov).argmin()])  # pure bank account
    path = np.array(path[::-1])
    vol = np.maximum.accumulate(np.sqrt(np.einsum('ij,jk,ik->i', path, cov, path)))
    # Between neighbouring points the efficient weights are (piecewise) linear: resample, finer at low risk
    keep = np.r_[True, np.diff(vol) > 1e-9]
    vol, path = vol[keep], path[keep]
    target = vol[0] + (vol[-1] - vol[0]) * np.linspace(0., 1., nbMixes) ** 2
    return np.column_stack([np.interp(target, vol, path[:, j]) for j in range(d)])


def monthly_lognormal(mixes, mu, cov, dt):
    """Mean and standard deviation of the log return of each mix over one step (matched mean and variance)."""
    growth = np.exp(mu * dt)
    mean = mixes @ growth
    var = np.einsum('ij,jk,ik->i', mixes, np.outer(growth, growth) * np.expm1(cov * dt), mixes)
    s = np.sqrt(np.log1p(var / mean ** 2))
    return np.log(mean) - s ** 2 / 2, s


class DynamicProgram:
    def __init__(self, m, s, r, N, dt, tail, h):
        """m, s: log return of each mix per step; r: discount rate; tail = 1 - percentile; h: grid spacing."""
        self.N, self.tail, self.discount = N, tail, np.exp(r * N * dt)
        m = m - r * dt
        spread = s.max() * np.sqrt(N)
        # Start values log(1/xi) (discounted) between -1.2 and 1.6, plus room for the wealth paths
        lo = -1.2 - 5 * spread
        hi = 1.6 + max(m.max() + s.max() ** 2, 0.) * N + 5 * spread
        self.grid = np.arange(round(lo / h), round(hi / h) + 1) * h
        self.start = (self.grid >= -1.2) & (self.grid <= 1.6)
        z, p = np.polynomial.hermite_e.hermegauss(31)
        p = p / p.sum()
        n = len(self.grid)
        self.pad = int((np.abs(m).max() + s.max() * z.max()) / h) + 2
        self.size = fft.next_fast_len(n + 2 * self.pad, real=True)
        kernel = np.zeros((len(m), self.size))
        for i in range(len(m)):
            shift = (m[i] + s[i] * z) / h
            k = np.floor(shift + 1e-10).astype(int)
            f = np.clip(shift - k, 0., 1.)
            np.add.at(kernel[i], (-k) % self.size, p * (1 - f))
            np.add.at(kernel[i], (-k - 1) % self.size, p * f)
        self.kernel = fft.rfft(kernel, axis=1)

    def solve(self, beta):
        """Optimal value E - beta*CVaR, optimal threshold xi (discounted) and the policy (index of the mix)."""
        y = np.exp(self.grid)
        v = y - beta / self.tail * np.maximum(1. - y, 0.)
        policy = np.empty((self.N, len(y)), dtype=np.uint8)
        for step in range(self.N - 1, -1, -1):
            padded = fft.rfft(np.pad(v, self.pad, mode='edge'), self.size)
            q = fft.irfft(padded * self.kernel, self.size, axis=1, workers=-1)[:, self.pad:self.pad + len(y)]
            policy[step] = q.argmax(axis=0)
            v = q.max(axis=0)
        xi = np.exp(-self.grid[self.start])
        value = xi * (v[self.start] + beta)
        best = value.argmax()
        return value[best] * self.discount, xi[best], policy


def static_values(m, s, N, tail, betaList):
    """Best constant mix for every beta (closed form of the lognormal distribution)."""
    mean = np.exp(m * N + s ** 2 * N / 2)
    worst = mean * norm.cdf(norm.ppf(tail) - s * np.sqrt(N)) / tail
    value = mean[:, None] + worst[:, None] * betaList[None, :]
    best = value.argmax(axis=0)
    return value.max(axis=0), mean, worst, best


def simulate_policies(dp, policies, xis, mixes, mu, cov, r, dt, nbPaths, seed, chunk=100000):
    """Final wealth of the DP strategies on fresh paths of the original asset model (all betas on the same paths)."""
    rng = np.random.default_rng(seed)
    risky = np.diag(cov) > 0
    chol = np.zeros_like(cov)
    chol[np.ix_(risky, risky)] = np.linalg.cholesky(cov[np.ix_(risky, risky)])
    drift = (mu - np.diag(cov) / 2) * dt
    h = dp.grid[1] - dp.grid[0]
    final = np.empty((len(xis), nbPaths))
    for a in range(0, nbPaths, chunk):
        n = min(chunk, nbPaths - a)
        X = np.ones((len(xis), n))
        rows = np.arange(n)
        for step in range(dp.N):
            growth = np.exp(drift + np.sqrt(dt) * rng.standard_normal((n, len(mu))) @ chol.T) @ mixes.T
            for b, xi in enumerate(xis):
                pos = np.rint((np.log(X[b] / xi) - r * step * dt - dp.grid[0]) / h).astype(int)
                X[b] *= growth[rows, policies[b][step][np.clip(pos, 0, len(dp.grid) - 1)]]
        final[:, a:a + n] = X
    return final


def main():
    parser = argparse.ArgumentParser(description='Compare the frontier of a run with the true optimum (DP).')
    parser.add_argument('runFolder', help='folder of a finished run, e.g. runs/2026-12-26_18-28-38')
    parser.add_argument('--mixes', type=int, default=61, help='number of efficient mixes to choose from (max. 255)')
    parser.add_argument('--grid', type=float, default=None,
                        help='grid spacing in log wealth (default: 1/140 of the largest monthly volatility)')
    parser.add_argument('--paths', type=int, default=400000, help='simulated paths for the independent check')
    args = parser.parse_args()
    if not 2 <= args.mixes <= 255:
        parser.error('--mixes must be between 2 and 255')

    runFolder = Path(args.runFolder)
    with open(runFolder / 'params.json') as f:
        params = json.load(f)
    betaList, expNN, cvarNN = np.loadtxt(runFolder / 'frontier.csv', delimiter=',', skiprows=1).T
    tail = 1. - params['percentile']
    N = int((params['T'] + 1e-10) / params['dt'])  # same as in MeanCVaROptimizer
    dt = params['T'] / N
    r = params['r'] if params['bankAccount'] else 0.

    mu, cov = load_market(params)
    mixes = efficient_mixes(mu, cov, args.mixes)
    m, s = monthly_lognormal(mixes, mu, cov, dt)
    h = args.grid or s.max() / 140
    dp = DynamicProgram(m, s, r, N, dt, tail, h)
    print(f'{len(mu)} assets, {N} steps, {len(dp.grid)} grid points, {len(mixes)} efficient mixes')
    solutions = [dp.solve(beta) for beta in betaList]
    value = np.array([x[0] for x in solutions])
    xis = [x[1] for x in solutions]
    valueStatic, meanStatic, worstStatic, bestStatic = static_values(m, s, N, tail, betaList)

    final = simulate_policies(dp, [x[2] for x in solutions], xis, mixes, mu, cov, r, dt, args.paths, seed=12345)
    quantile = np.quantile(final, tail, axis=1)
    expOpt = final.mean(axis=1)
    worst = np.array([x[x <= q].mean() for x, q in zip(final, quantile)])
    valueSim = expOpt + betaList * worst
    stdErr = np.array([np.std(x - b / tail * np.maximum(q - x, 0.)) for x, q, b in zip(final, quantile, betaList)])
    stdErr /= np.sqrt(args.paths)

    # Checks: a wrong reference would be worse than none
    failed = []

    def check(name, ok, detail):
        print(f'  {"ok    " if ok else "FAILED"} {name}: {detail}')
        if not ok:
            failed.append(name)

    print('Checks:')
    exact = np.exp(mu.max() * params['T'])
    numeric = dp.solve(0.)[0]
    check('beta=0 equals exp(max drift * T)', abs(numeric / exact - 1) < 2e-4, f'{numeric:.5f} / {exact:.5f}')
    check('never below the best constant mix', (value - valueStatic).min() > -2e-4 * value.max(),
          f'smallest difference {(value - valueStatic).min():+.5f}')
    probe = [len(betaList) // 4, len(betaList) // 2, len(betaList) - 1]
    coarse = DynamicProgram(m, s, r, N, dt, tail, 2 * h)
    change = max(abs(coarse.solve(betaList[i])[0] / value[i] - 1) for i in probe)
    check('grid twice as coarse gives the same', change < 2e-4, f'largest relative change {change:.1e}')
    # 4 standard errors, plus 0.005% for the grid (for large beta the standard error is almost zero)
    score = np.abs(valueSim - value) / stdErr
    check('simulated strategy reaches the value', np.all(np.abs(valueSim - value) < 4 * stdErr + 5e-5 * value),
          f'largest deviation {score.max():.1f} standard errors, {np.abs(valueSim / value - 1).max():.1e} relative')
    if failed:
        raise SystemExit('No files written, the reference solution is not reliable for this run.')

    valueNN = expNN - betaList * cvarNN
    gap = value - valueNN
    np.savetxt(runFolder / 'optimal_benchmark.csv',
               np.column_stack([betaList, value, valueNN, valueStatic, gap, value - valueStatic, expOpt, -worst,
                                valueSim, stdErr]), delimiter=',', comments='',
               header='beta,value_optimal,value_network,value_static,gap_network,gap_static,'
                      'exp_optimal_simulated,cvar_optimal_simulated,value_optimal_simulated,std_error_simulated')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.plot(-worstStatic, meanStatic, color='grey', label='constant mixes (mean-variance efficient)')
    ax1.plot(-worst, expOpt, color='tab:green', marker='.', label='optimum (dynamic programming)')
    ax1.plot(cvarNN, expNN, color='tab:blue', linestyle='dashed', marker='.', label='neural network')
    ax1.set_title('Efficient Frontier')
    ax1.set_xlabel('Conditional Value at Risk')
    ax1.set_ylabel('Expectation')
    ax1.legend()
    ax2.plot(betaList, value - valueStatic, color='grey', label='best constant mix')
    ax2.plot(betaList, gap, color='tab:blue', marker='.', label='neural network')
    ax2.axhline(0., color='tab:green', linewidth=1.)
    ax2.set_title('Distance to the optimum  (E - beta * CVaR)')
    ax2.set_xlabel('beta')
    ax2.set_ylabel('distance (0 = optimal)')
    ax2.legend()
    fig.tight_layout()
    fig.savefig(runFolder / 'optimal_benchmark.png', bbox_inches='tight')

    print(f'Distance of the network to the optimum: mean {gap.mean():.4f}, largest {gap.max():.4f} '
          f'(beta={betaList[gap.argmax()]:.4f}), smallest {gap.min():+.4f}')
    print('  beta     optimum  network  static   gap_network  gap_static')
    for i in range(0, len(betaList), max(1, len(betaList) // 13)):
        print(f'  {betaList[i]:.4f}  {value[i]:.4f}  {valueNN[i]:.4f}  {valueStatic[i]:.4f}  {gap[i]:+.4f}'
              f'      {value[i] - valueStatic[i]:+.4f}')
    print(f'Written: {runFolder / "optimal_benchmark.png"} and {runFolder / "optimal_benchmark.csv"}')


if __name__ == '__main__':
    main()
