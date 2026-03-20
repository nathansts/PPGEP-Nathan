import tensorflow as tf
import tensorflow_probability as tfp
from tensorflow import keras
from tensorflow.keras import layers

tfd = tfp.distributions

def mdn_loss(y_true, y_pred):
    num_components = y_pred.shape[1] // 3
    pi, mu, sigma = tf.split(y_pred, num_or_size_splits=3, axis=1)

    sigma = tf.math.softplus(sigma) + 1e-6

    cat = tfd.Categorical(logits=pi)
    components = tfd.Normal(loc=mu, scale=sigma)

    mixture = tfd.MixtureSameFamily(
        mixture_distribution=cat,
        components_distribution=components
    )

    y_true_squeezed = tf.squeeze(y_true, axis=-1)
    log_likelihood = mixture.log_prob(y_true_squeezed)
    
    return -tf.reduce_mean(log_likelihood)

def build_model(num_components, input_shape=(1,)):
    num_params = 3 * num_components
    model = keras.Sequential([
        layers.Input(shape=input_shape),
        layers.Dense(64, activation='relu'),
        layers.Dense(64, activation='relu'),
        layers.Dense(num_params)
    ])
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=0.001), loss=mdn_loss)
    return model