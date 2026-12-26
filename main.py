# Run the mean-CVaR efficient frontier experiment (training, or evaluation with trained weights).
# We need the plots and results (e.g. on the LRZ Linux Cluster).
#
# Usage (from the repository folder, with the virtual environment activated):
#   python main.py                        full training run
#   python main.py --quick                small smoke test (about 15 seconds)
#   python main.py --eval-only WEIGHTS    evaluate saved weights (.h5) without training
#
# Every run writes into its own folder  runs/<timestamp>/  containing
#   params.json   all parameters of the run (model, network, training, evaluation)
#   frontier.csv  beta, expectation, CVaR of the computed frontier
#   plots/        frontier and loss (png and pgf)
#   savedWeights/ trained weights (training runs only)
#   csv/          correlation matrix of the risky assets
import argparse
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
import tensorflow as tf

from AssetModel import asset_model_utils
from MeanCVaROptimizer.MeanCVaROptimizer import MeanCVaROptimizer
from NeuralNetworks.FeedforwardNeuralNetwork import FeedForwardWithPositiveAndNormedWeightsCreator
from utils import evaluate_optimizer, get_asset_model, save_frontier, save_loss

# We need the following objects:  -Neural Network with all parameters (No. of layers, activation functions, optimizer etc.)
#                                  - AssetModel with all Parameters (Initialvalue, drift, correlation, volatility)
#                                  - Simulation with all parameters (No. of Sim)
#                                  - Optimizer, combining AssetModel, Simulation and Neural Network to yield Objective Function
#                                                           and trainable optimizer as well

seed = 10

# Interest rate of the bank account.
# The risky asset has drift mu = 0.1 and volatility sigma = 0.05 (see run_main). The efficient frontier only becomes a
# curve if the risky asset pays a premium over the bank account (r < mu) while the bank account is still better in
# the worst 5% of outcomes (roughly r > 0.053 for these parameters). With r = mu all strategies have the same
# expectation and the frontier collapses to a single point.
RISK_FREE_RATE = 0.09


def run_main(train, pathForWeights=None, quick=False, outputRoot="runs"):
    # Evaluation needs existing weights: stop right away instead of evaluating an untrained network
    if not train:
        if not pathForWeights:
            raise ValueError('In order to evaluate a pretrained model, please specify a path to load the weights.')
        if not os.path.isfile(pathForWeights):
            raise FileNotFoundError(f'Could not find the file you specified as pathForWeights: {pathForWeights}')

    # Fix the random numbers of Python, numpy and TensorFlow (simulation and weight initialization of Keras)
    tf.keras.utils.set_random_seed(seed)
    # Same seed gives the same numbers: parallel computations are forced into a fixed order (slightly slower)
    tf.config.experimental.enable_op_determinism()

    # One folder per run, so that results of different runs never overwrite each other
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M-%S')
    runFolder = Path(outputRoot) / (timestamp + ('_quick' if quick else ''))
    weightsFolder = runFolder / "savedWeights"
    plotFolder = runFolder / "plots"
    csvFolder = runFolder / "csv"
    for folder in (weightsFolder, plotFolder, csvFolder):
        folder.mkdir(parents=True, exist_ok=False)
    print(f'Results of this run are written to: {runFolder}')

    ######################

    # Set relevant parameters

    ######################

    # Set the number of assets first and initialize
    nbAssets = 2
    S0 = np.ones(nbAssets)

    # Percentile for Conditional Value At Risk
    percentile = 0.95

    # Initial portfolio
    portValueInit = 1.

    # Set time horizon and rebalancing times (times for discretization as well)
    T = 5  # 5 years
    dt = 1. / 12  # each month

    ######################

    # Create asset model

    ######################

    # Set Bank Account
    bankAccount = True

    if bankAccount:
        nbRiskyAssets = nbAssets - 1
        r = RISK_FREE_RATE
    else:
        nbRiskyAssets = nbAssets
        r = None

    # Risky Asset Parameters (Initial value, Mu, Sigma)
    corr = asset_model_utils.create_correlation_risky_assets(nbRiskyAssets, bankAccount, str(csvFolder), seed)
    mu = np.arange(nbRiskyAssets) / (nbRiskyAssets + 5 * 20) + 0.1
    sigma = 0.1 * np.arange(nbRiskyAssets) / nbRiskyAssets + 0.05

    # Get asset model
    assetModel = get_asset_model(nbRiskyAssets, S0, mu, sigma, corr, bankAccount, r)

    ######################

    # Set optimizer variables

    ######################

    initialLR = 1E-2 / nbAssets
    finalLR = initialLR / 10

    # Network parameters
    activationFunction = tf.nn.tanh
    nbNeurons = 10 + nbAssets
    nbLayer = 3
    layerSize = np.ones([nbLayer]) * nbNeurons
    batchSize = 300

    if quick:
        # Small smoke test: checks that the whole chain (training, evaluation, plots) runs, results are not meaningful
        batchSizeEval = 500
        simulationsPerBeta = 5
        numBatchDraws = 5
        numEpochs = 2
        nBeta = 4
    else:
        batchSizeEval = 6000
        simulationsPerBeta = 200
        numBatchDraws = 50
        numEpochs = 50
        # Number of points on the Efficient Frontier
        nBeta = 40

    betaList = np.square(np.arange(0., 1.3, 1.3 / nBeta))

    # Document all parameters of this run
    params = {
        'mode': 'train' if train else 'eval-only',
        'quick': quick,
        'pathForWeights': str(pathForWeights) if pathForWeights else None,
        'seed': seed,
        'tensorflow': tf.__version__,
        'nbAssets': nbAssets,
        'bankAccount': bankAccount,
        'r': r,
        'mu': mu.tolist(),
        'sigma': sigma.tolist(),
        'correlationRiskyAssets': corr.tolist(),
        'S0': S0.tolist(),
        'percentile': percentile,
        'portValueInit': portValueInit,
        'T': T,
        'dt': dt,
        'initialLR': initialLR,
        'finalLR': finalLR,
        'activationFunction': 'tanh',
        'nbLayer': nbLayer,
        'nbNeurons': nbNeurons,
        'batchSize': batchSize,
        'batchSizeEval': batchSizeEval,
        'simulationsPerBeta': simulationsPerBeta,
        'numBatchDraws': numBatchDraws,
        'numEpochs': numEpochs,
        'nBeta': nBeta,
        'betaList': betaList.tolist(),
    }
    with open(runFolder / 'params.json', 'w') as f:
        json.dump(params, f, indent=2)

    ######################

    # Create keras model

    ######################
    kerasCreator = FeedForwardWithPositiveAndNormedWeightsCreator(nbAssets, layerSize, activationFunction)
    kerasModel = kerasCreator.create()

    if not train:
        inputs = tf.ones([batchSize, 3])  # Inputs are (t,x,\beta)
        kerasModel(inputs=inputs)
        kerasModel.load_weights(pathForWeights)

    optimizer = MeanCVaROptimizer(percentile, assetModel, kerasModel, betaList, portValueInit,
                                  T, dt, initialLR, finalLR)

    if train:
        optimizer.train(batchSize, numBatchDraws, numEpochs, str(weightsFolder))

    expOpt, cVaROpt, optimList = evaluate_optimizer(optimizer, batchSizeEval, simulationsPerBeta)

    # Results as numbers (the plots are made from these)
    np.savetxt(runFolder / 'frontier.csv', np.column_stack([betaList, expOpt, cVaROpt]),
               delimiter=',', header='beta,expectation,cvar', comments='')

    plot_name = f'{assetModel.name}_dim={nbAssets}_r={r}_b={batchSize}_bE={batchSizeEval}_nbBatchDraw={numBatchDraws}_nbEpochs={numEpochs}_nBeta={nBeta}'

    save_frontier(expOpt, cVaROpt, plotName=plot_name, plotFolder=str(plotFolder))
    # The loss only exists if the network was trained in this run
    if train:
        save_loss(optimizer, plotName=f'{plot_name}_loss', plotFolder=str(plotFolder))


def parse_args():
    parser = argparse.ArgumentParser(description='Efficient frontier with mean-CVaR criterion and a neural network.')
    parser.add_argument('--quick', action='store_true',
                        help='small smoke test with few epochs, few beta values and few simulations')
    parser.add_argument('--eval-only', metavar='WEIGHTS', default=None,
                        help='do not train, load the given weights file (.h5) and only evaluate')
    parser.add_argument('--output-dir', default='runs',
                        help='folder in which a new subfolder per run is created (default: runs)')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_main(train=args.eval_only is None, pathForWeights=args.eval_only,
             quick=args.quick, outputRoot=args.output_dir)
