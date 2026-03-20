import numpy as np
import tensorflow as tf
import tensorflow_probability as tfp
from sklearn.model_selection import train_test_split

from model import build_model
from utils import read_data, plot_results

tfd = tfp.distributions

NUM_COMPONENTS = 50
EPOCHS         = 200
BATCH_SIZE     = 32
TEST_SIZE      = 0.2 

# Load and prepare data
X, y = read_data(file_path='input/data.xlsx', sheet_name='DART')

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=TEST_SIZE, random_state=42
)

# Build the model
model = build_model(num_components=NUM_COMPONENTS, input_shape=(1,))
model.summary()

print("\nStarting model training...")
history = model.fit(
    X_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_data=(X_test, y_test),
    verbose=1
)
print("Training complete.")

#Evaluating the model
print("\nEvaluating model on the test set...")
nll = model.evaluate(X_test, y_test, verbose=0)
print(f"Final Negative Log-Likelihood on Test Set: {nll:.4f}")


#Predicting new samples
x_viz = np.linspace(X.min(), X.max(), 500).reshape(-1, 1).astype(np.float32)
y_pred_params = model.predict(x_viz)

pi_pred, mu_pred, sigma_pred = tf.split(y_pred_params, num_or_size_splits=3, axis=1)
sigma_pred = tf.math.softplus(sigma_pred) + 1e-6

cat_pred = tfd.Categorical(logits=pi_pred)
components_pred = tfd.Normal(loc=mu_pred, scale=sigma_pred)

mixture_pred = tfd.MixtureSameFamily(
    mixture_distribution=cat_pred,
    components_distribution=components_pred
)

num_viz_samples = 50
y_samples = mixture_pred.sample(num_viz_samples).numpy()

# Visualize the results
plot_results(X_train, y_train, X_test, y_test, x_viz, y_samples)