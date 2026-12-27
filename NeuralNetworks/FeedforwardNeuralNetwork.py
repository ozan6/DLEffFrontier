import tensorflow as tf
from keras import layers

# Give back a weight between 0 and 1 with sum equal to one
# last activation function is sigmoid, yielding values in [0,1] corresponding to weights
############################################################################

class FeedForwardWithPositiveAndNormedWeights(tf.keras.Model):
    # inputScaling: None (inputs t, wealth, beta are used as they are) or the pair (T, betaMax)
    def __init__(self, dim, layerSize, activation=tf.nn.relu, activatePositive=tf.nn.sigmoid, inputScaling=None):
        super().__init__()
        self.inputScaling = inputScaling
        self.nameObj = "FeedForwardWithPositiveAndNormedWeights"
        self.dim = dim
        self.layerSize = layerSize
        self.listOfDense = [layers.Dense(nbNeurons, activation=activation) for nbNeurons in layerSize]
        self.listOfDense.append(layers.Dense(dim, activation=activatePositive))
        self.activatePositive = activatePositive

    def scaleInputs(self, inputs):
        """Brings (t, wealth, beta) to a similar size: t and beta to [-1, 1], wealth as logarithm."""
        if self.inputScaling is None:
            return inputs
        T, betaMax = self.inputScaling
        t, wealth, beta = tf.unstack(inputs, num=3, axis=-1)
        # square root: the beta values are squares, so this spreads the small ones evenly
        return tf.stack([2. * t / T - 1., tf.math.log(wealth), 2. * tf.sqrt(beta / betaMax) - 1.], axis=-1)

    def call(self, inputs):
        inputs = self.scaleInputs(inputs)
        for layer in self.listOfDense:
            inputs = layer(inputs)
        return inputs / tf.tile(tf.expand_dims(tf.reduce_sum(inputs, axis=-1), axis=-1),
                                [1, self.dim])

    def getPortfolioWeights(self, t, x):
        output = tf.concat([t * tf.ones([tf.shape(x)[0], 1]), x], axis=-1)
        output = self.scaleInputs(output)
        for layer in self.listOfDense:
            output = layer(output)
        return output / tf.tile(tf.expand_dims(tf.reduce_sum(output, axis=-1), axis=-1), [1, self.dim])


class FeedForwardWithPositiveAndNormedWeightsCreator:
    def __init__(self, dim, layerSize, activationFunction, activatePositive=tf.nn.sigmoid, inputScaling=None):
        self.inputScaling = inputScaling
        self.dim = dim
        self.layerSize = layerSize
        self.activation = activationFunction
        self.activatePositive = activatePositive

    def create(self):
        return FeedForwardWithPositiveAndNormedWeights(self.dim, self.layerSize, self.activation, self.activatePositive,
                                                       self.inputScaling)
