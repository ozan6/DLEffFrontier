# Reference check for a finished run of main.py: compare the frontier of the neural network with the frontier of
# STATIC portfolios (constant weights over the whole horizon). With 2 assets all mixes (1-w, w) are compared, with more
# assets the mean-variance efficient ones (see efficient_mixes in optimal_benchmark.py).
#
# A constant mix (1-w, w) is a special case of the strategies the network can learn. For every beta the network should
# therefore reach at least the same value  E - beta * CVaR  as the best constant mix. If it does not, the training is
# not good enough (or the difference is only Monte Carlo noise).
#
# Usage (from the repository folder, with the virtual environment activated):
#   python compare_static_mixes.py runs/<timestamp>
#   python compare_static_mixes.py runs/<timestamp> --mixes 101 --paths 2000000
#
# Reads    <run folder>/params.json and <run folder>/frontier.csv
# Writes   <run folder>/comparison_static_mixes.png and <run folder>/comparison_static_mixes.csv
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # only png files, no LaTeX needed
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from optimal_benchmark import efficient_mixes, load_market
from utils import get_asset_model


def simulate_final_values(assetModel, weights, nbPaths, N, dt, chunkSize=50000):
    """Final portfolio values for many constant mixes on the SAME simulated asset paths.

    weights: array of shape (nbMixes, nbAssets), each row sums to 1.
    The portfolio is updated like in MeanCVaROptimizer.simPorfolio: X <- X * (1 + sum_i w_i * yield_i), rebalanced
    to the constant weights at every step. Returns an array of shape (nbMixes, nbPaths).
    """
    nbMixes, d = weights.shape
    weights = weights.astype(np.float32)
    finalValues = np.empty((nbMixes, nbPaths), dtype=np.float32)
    for start in range(0, nbPaths, chunkSize):
        n = min(chunkSize, nbPaths - start)
        assetPrev = tf.tile(tf.constant(assetModel.initValues(), shape=[1, d], dtype=tf.float32), [n, 1])
        portValue = np.ones((nbMixes, n), dtype=np.float32)
        for _ in range(N):
            asset = assetModel.oneStep(assetPrev, dt)
            yieldAsset = ((asset - assetPrev) / assetPrev).numpy()  # shape (n, d)
            portValue *= 1. + weights @ yieldAsset.T  # shape (nbMixes, n)
            assetPrev = asset
        finalValues[:, start:start + n] = portValue
    return finalValues


def mean_and_cvar(values, percentile):
    """Mean and CVaR as defined in MeanCVaROptimizer: CVaR = - mean of the values below the (1-percentile) quantile.

    "<=" instead of "<": for the pure bank account all final values are identical, so "<" would select no value at all.
    For the other mixes the difference to the optimizer is one value out of tens of thousands."""
    mean = values.mean()
    mask = values <= np.percentile(values, (1 - percentile) * 100)
    return mean, -values[mask].mean()


def main():
    parser = argparse.ArgumentParser(description='Compare the frontier of a run with constant portfolio mixes.')
    parser.add_argument('runFolder', help='folder of a finished run, e.g. runs/2026-12-26_18-28-38')
    parser.add_argument('--mixes', type=int, default=41, help='number of constant mixes between 0%% and 100%% (default 41)')
    parser.add_argument('--paths', type=int, default=1200000,
                        help='number of simulated paths (default 1200000, as in the full evaluation of main.py)')
    parser.add_argument('--tol', type=float, default=0.001,
                        help='tolerance for "network worse than static mix" (default 0.001, Monte Carlo noise is about 0.0003)')
    args = parser.parse_args()

    runFolder = Path(args.runFolder)
    with open(runFolder / 'params.json') as f:
        params = json.load(f)
    frontier = np.loadtxt(runFolder / 'frontier.csv', delimiter=',', skiprows=1)
    betaList, expNN, cvarNN = frontier[:, 0], frontier[:, 1], frontier[:, 2]

    tf.keras.utils.set_random_seed(params['seed'])
    tf.config.experimental.enable_op_determinism()

    # Rebuild the asset model from the parameters of the run
    nbAssets = params['nbAssets']
    bankAccount = params['bankAccount']
    nbRiskyAssets = nbAssets - 1 if bankAccount else nbAssets
    assetModel = get_asset_model(nbRiskyAssets, np.array(params['S0']), np.array(params['mu']),
                                 np.array(params['sigma']), np.array(params['correlationRiskyAssets']),
                                 bankAccount, params['r'])
    N = int((params['T'] + 1e-10) / params['dt'])  # same as in MeanCVaROptimizer
    dt = params['T'] / N
    percentile = params['percentile']

    # Constant mixes: w = share of the second asset (the risky one), or for more than 2 assets the position on the
    # curve of efficient mixes (0 = lowest risk, 1 = highest drift)
    w = np.linspace(0., 1., args.mixes)
    if nbAssets == 2:
        weights = np.column_stack([1. - w, w])
        mixName, mixLabel = 'best_static_share_risky', 'constant mixes (0% to 100% risky asset)'
    else:
        weights = efficient_mixes(*load_market(params), args.mixes)
        mixName, mixLabel = 'best_static_position', 'constant mixes (mean-variance efficient)'
    print(f'Simulating {args.paths} paths for {args.mixes} constant mixes ...')
    finalValues = simulate_final_values(assetModel, weights, args.paths, N, dt)

    stats = np.array([mean_and_cvar(finalValues[i], percentile) for i in range(args.mixes)])
    expStatic, cvarStatic = stats[:, 0], stats[:, 1]

    # Value of the objective  E - beta * CVaR  (the larger the better) for every beta
    valueNN = expNN - betaList * cvarNN
    valueMatrix = expStatic[:, None] - betaList[None, :] * cvarStatic[:, None]  # shape (nbMixes, nbBeta)
    bestMix = valueMatrix.argmax(axis=0)
    valueStatic = valueMatrix.max(axis=0)
    gain = valueNN - valueStatic  # > 0: network better than the best constant mix

    # Results as numbers
    table = np.column_stack([betaList, valueNN, valueStatic, gain, w[bestMix], expNN, cvarNN,
                             expStatic[bestMix], cvarStatic[bestMix]])
    np.savetxt(runFolder / 'comparison_static_mixes.csv', table, delimiter=',', comments='',
               header=f'beta,value_network,value_static,gain,{mixName},'
                      'exp_network,cvar_network,exp_static,cvar_static')

    # Plot: frontier of both and the gain of the network over beta
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    ax1.plot(cvarStatic, expStatic, color='grey', label=mixLabel)
    ax1.plot(cvarStatic[bestMix], expStatic[bestMix], 'o', color='tab:orange', markersize=4,
             label='best constant mix per beta')
    ax1.plot(cvarNN, expNN, linestyle='dashed', marker='.', color='tab:blue', label='neural network')
    ax1.set_title('Efficient Frontier')
    ax1.set_xlabel('Conditional Value at Risk')
    ax1.set_ylabel('Expectation')
    ax1.legend()
    ax2.plot(betaList, gain, marker='.', color='tab:blue')
    ax2.axhline(0., color='black', linewidth=0.8)
    ax2.axhline(-args.tol, color='red', linewidth=0.8, linestyle=':', label=f'tolerance -{args.tol}')
    ax2.set_title('Network minus best constant mix  (E - beta * CVaR)')
    ax2.set_xlabel('beta')
    ax2.set_ylabel('gain (positive = network better)')
    ax2.legend()
    fig.tight_layout()
    fig.savefig(runFolder / 'comparison_static_mixes.png', bbox_inches='tight')

    # Summary
    worse = gain < -args.tol
    print(f'Gain of the network over the best constant mix (value E - beta*CVaR):')
    print(f'  minimum {gain.min():+.4f} (beta={betaList[gain.argmin()]:.4f}),  maximum {gain.max():+.4f} '
          f'(beta={betaList[gain.argmax()]:.4f}),  mean {gain.mean():+.4f}')
    print(f'  betas where the network is worse than the tolerance -{args.tol}: {worse.sum()} of {len(betaList)}')
    print('  beta     network   static   gain   ' + mixName)
    for i in range(0, len(betaList), 3):
        print(f'  {betaList[i]:.4f}  {valueNN[i]:.4f}  {valueStatic[i]:.4f}  {gain[i]:+.4f}  {w[bestMix[i]]:.3f}')
    print(f'Written: {runFolder / "comparison_static_mixes.png"} and {runFolder / "comparison_static_mixes.csv"}')


if __name__ == '__main__':
    main()
