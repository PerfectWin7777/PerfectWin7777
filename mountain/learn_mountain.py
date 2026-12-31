"""
A neural network learns the shape of Mount Cameroon.
Everything is written by hand with NumPy, step by step, as in a deep learning course.

    input  X : a position on the map (x, y)
    output y : the altitude at this position

Steps
    1. Load the data
    2. Normalise the data
    3. Turn each position into waves (Fourier features)
    4. Initialise the weights
    5. Forward pass
    6. Loss
    7. Backward pass
    8. Update the weights (Adam)
    9. Training loop
    10. Test the result

To run it (a few minutes):
    pip install numpy pillow
    python learn_mountain.py
"""
import numpy as np
from mountain_data import load_mountain

rng = np.random.default_rng(1909)      # fixed seed: the same result at every run


# ------------------------------------------------------------
# Step 1. Load the data
# ------------------------------------------------------------
mountain = load_mountain()             # real altitudes in metres, a grid of 768 x 768 points
n = mountain.shape[0]


# ------------------------------------------------------------
# Step 2. Normalise the data
# ------------------------------------------------------------
# A network learns better with small numbers.

# X: one row per point, two columns (x, y), between 0 and 1
axis = (np.arange(n, dtype=np.float32) + 0.5) / n
grid_x, grid_y = np.meshgrid(axis, axis)
X = np.column_stack([grid_x.ravel(), grid_y.ravel()])          # shape (589824, 2)

# y: one altitude per point, with mean 0 and standard deviation 1
y_mean = mountain.mean()
y_std = mountain.std()
y = (mountain.reshape(-1, 1) - y_mean) / y_std                 # shape (589824, 1)


# ------------------------------------------------------------
# Step 3. Turn each position into waves (Fourier features)
# ------------------------------------------------------------
# With only x and y as input, this network learns a blurry mountain: 41 m of error instead of 8 m.
# So we give it 256 waves of the position: sin(2 pi X B) and cos(2 pi X B).
# Wide waves draw the whole volcano, narrow waves draw the valleys and craters.
# Idea from Tancik et al. (2020), "Fourier features let networks learn high frequency functions".
B = rng.normal(size=(2, 256))
B[:, 0:40] *= 1.5                      # wide waves
B[:, 40:128] *= 6.0                    # medium waves
B[:, 128:256] *= 16.0                  # narrow waves
B = B.astype(np.float32)


def fourier_features(X):
    angle = 2 * np.pi * X @ B
    return np.concatenate([np.sin(angle), np.cos(angle)], axis=1)      # shape (points, 512)


# ------------------------------------------------------------
# Step 4. Initialise the weights
# ------------------------------------------------------------
# Four layers: 512 -> 256 -> 256 -> 256 -> 1
# He initialisation, made for ReLU: random numbers times sqrt(2 / number of inputs).
def init_weights(n_in, n_out):
    W = rng.normal(size=(n_in, n_out)) * np.sqrt(2 / n_in)
    return W.astype(np.float32)


def init_bias(n_out):
    return np.zeros(n_out, dtype=np.float32)


W1, b1 = init_weights(512, 256), init_bias(256)
W2, b2 = init_weights(256, 256), init_bias(256)
W3, b3 = init_weights(256, 256), init_bias(256)
W4, b4 = init_weights(256, 1), init_bias(1)
W4 = W4 * 0.3                          # start with small bumps

params = [W1, b1, W2, b2, W3, b3, W4, b4]


# ------------------------------------------------------------
# Step 5. Forward pass: from the position to the altitude
# ------------------------------------------------------------
def relu(Z):
    return np.maximum(Z, 0)


def forward(X, params):
    W1, b1, W2, b2, W3, b3, W4, b4 = params

    A0 = fourier_features(X)

    Z1 = A0 @ W1 + b1                  # layer 1
    A1 = relu(Z1)

    Z2 = A1 @ W2 + b2                  # layer 2
    A2 = relu(Z2)

    Z3 = A2 @ W3 + b3                  # layer 3
    A3 = relu(Z3)

    y_hat = A3 @ W4 + b4               # layer 4: the answer, no ReLU here

    cache = [A0, A1, A2, A3]           # the backward pass needs these values
    return y_hat, cache


# ------------------------------------------------------------
# Step 6. Loss: how wrong is the network?
# ------------------------------------------------------------
def compute_loss(y_hat, y):
    """Mean squared error: L = mean((y_hat - y)^2)"""
    return np.mean((y_hat - y) ** 2)


# ------------------------------------------------------------
# Step 7. Backward pass: the chain rule, from the last layer to the first
# ------------------------------------------------------------
# dW1 means dL/dW1: how the loss changes when W1 changes.
# The slope of ReLU is 1 where A > 0, and 0 elsewhere.
def backward(y_hat, y, cache, params):
    W1, b1, W2, b2, W3, b3, W4, b4 = params
    A0, A1, A2, A3 = cache
    m = len(y)                         # number of points

    dZ4 = 2 * (y_hat - y) / m          # slope of the mean squared error
    dW4 = A3.T @ dZ4                   # layer 4
    db4 = dZ4.sum(axis=0)

    dZ3 = (dZ4 @ W4.T) * (A3 > 0)      # layer 3
    dW3 = A2.T @ dZ3
    db3 = dZ3.sum(axis=0)

    dZ2 = (dZ3 @ W3.T) * (A2 > 0)      # layer 2
    dW2 = A1.T @ dZ2
    db2 = dZ2.sum(axis=0)

    dZ1 = (dZ2 @ W2.T) * (A1 > 0)      # layer 1
    dW1 = A0.T @ dZ1
    db1 = dZ1.sum(axis=0)

    return [dW1, db1, dW2, db2, dW3, db3, dW4, db4]


# ------------------------------------------------------------
# Step 8. Update the weights (Adam)
# ------------------------------------------------------------
# Plain gradient descent would be: W = W - learning_rate * dW
# Adam also remembers the past gradients, so that each weight gets its own step size.
beta1, beta2, epsilon = 0.9, 0.999, 1e-8
M = [np.zeros_like(p) for p in params]         # mean of the past gradients
V = [np.zeros_like(p) for p in params]         # mean of the past squared gradients


def update(params, grads, learning_rate, t):
    for i in range(len(params)):
        M[i] = beta1 * M[i] + (1 - beta1) * grads[i]
        V[i] = beta2 * V[i] + (1 - beta2) * grads[i] ** 2
        M_hat = M[i] / (1 - beta1 ** t)        # correction: M and V start at zero
        V_hat = V[i] / (1 - beta2 ** t)
        params[i] = params[i] - learning_rate * M_hat / (np.sqrt(V_hat) + epsilon)
    return params


# ------------------------------------------------------------
# Step 9. Training loop
# ------------------------------------------------------------
iterations = 2000
batch_size = 12288                     # points used at each iteration

for t in range(1, iterations + 1):
    # take random points of the mountain (a mini-batch)
    batch = rng.integers(0, len(X), batch_size)
    X_batch, y_batch = X[batch], y[batch]

    # the learning rate goes up during 50 iterations, then slowly down
    learning_rate = 0.002 * min(1, t / 50) * 0.03 ** ((t - 1) / iterations)

    y_hat, cache = forward(X_batch, params)
    loss = compute_loss(y_hat, y_batch)
    grads = backward(y_hat, y_batch, cache, params)
    params = update(params, grads, learning_rate, t)

    if t == 1 or t % 100 == 0:
        error = np.sqrt(loss) * y_std          # back to metres
        print(f"iteration {t:4d}   loss {loss:.5f}   error {error:5.1f} m", flush=True)


# ------------------------------------------------------------
# Step 10. Test the result
# ------------------------------------------------------------
# We ask for the altitude of all the points and compare with the real mountain.
# The network trained on points of this same mountain: this test shows how well
# it learned Mount Cameroon. It does not know any other mountain.
parts = [forward(X_part, params)[0] for X_part in np.array_split(X, 24)]      # 24 parts, to save memory
y_hat = np.concatenate(parts)
learned = y_hat.reshape(n, n) * y_std + y_mean                                # back to metres

error = np.sqrt(np.mean((learned - mountain) ** 2))
print(f"The network redraws the mountain with an error of about {error:.1f} m")

np.save("learned_mountain.npy", learned)
