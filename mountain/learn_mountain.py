"""A neural network learns the shape of Mount Cameroon, in plain NumPy.

Give it a position (x, y), it answers with the altitude. It starts out wrong by 736 m.
After 2,000 rounds of practice on real elevations, it is wrong by 8 m.

    pip install numpy pillow
    python learn_mountain.py        # a few minutes; writes snapshots.npz

Read it from top to bottom: 1. the network, 2. how it learns, 3. the practice, 4. the data.
"""
import io, math, os, urllib.request
import numpy as np
from PIL import Image

ROUNDS = 2000       # rounds of practice
POINTS = 12288      # points of the mountain seen in each round
rng = np.random.default_rng(1909)       # fixed luck, so every run gives the same result


# ---------- 1. THE NETWORK: position in, altitude out ----------

# First, the position is turned into 256 waves (sine and cosine), some wide, some narrow.
# Wide waves draw the whole volcano, narrow ones its gullies and craters (Tancik et al., 2020).
waves = rng.normal(size=(2, 256)) * np.repeat([1.5, 6.0, 16.0], [40, 88, 128])
waves = waves.astype(np.float32)

# Then come four layers. Each one multiplies by its weights W and adds its bias b.
sizes = [512, 256, 256, 256, 1]
W = [(rng.normal(size=(i, o)) * math.sqrt(2 / i)).astype(np.float32) for i, o in zip(sizes, sizes[1:])]
b = [np.zeros(o, np.float32) for o in sizes[1:]]
W[-1] *= 0.3        # start with small bumps


def forward(xy):
    """The answer of the network. Keeps the output of every layer: backward() needs them."""
    angle = 2 * np.pi * xy @ waves
    out = [np.concatenate([np.sin(angle), np.cos(angle)], axis=1)]
    for i in range(4):
        z = out[i] @ W[i] + b[i]
        out.append(np.maximum(z, 0) if i < 3 else z)        # ReLU, except on the last layer
    return out


# ---------- 2. HOW IT LEARNS ----------

def backward(out, error):
    """Backpropagation: how much each weight is to blame for the error, last layer first."""
    dW, db = [None] * 4, [None] * 4
    blame = 2 * error[:, None] / len(error)                 # slope of the mean squared error
    for i in [3, 2, 1, 0]:
        dW[i] = out[i].T @ blame
        db[i] = blame.sum(axis=0)
        blame = (blame @ W[i].T) * (out[i] > 0)             # hand the blame to the layer before
    return dW + db


params = W + b
mean = [np.zeros_like(p) for p in params]       # Adam remembers the average slope...
power = [np.zeros_like(p) for p in params]      # ...and the average squared slope


def adam(slopes, rate, t):
    """Adam: move every weight a little, in the direction that lowers the error."""
    for p, g, m, v in zip(params, slopes, mean, power):
        m += 0.1 * (g - m)
        v += 0.001 * (g * g - v)
        p -= rate * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)


# ---------- 3. THE PRACTICE ----------

def learn():
    dem = elevation()                                       # the real mountain, in metres
    n, middle, spread = len(dem), dem.mean(), dem.std()
    axis = (np.arange(n, dtype=np.float32) + 0.5) / n       # positions go from 0 to 1
    xy = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    truth = ((dem - middle) / spread).ravel()

    photo_rounds = sorted({0} | {round(s) for s in np.geomspace(1, ROUNDS, 90)})
    maps, errors = [], []
    for t in range(ROUNDS + 1):
        if t in photo_rounds:       # draw the whole mountain as the network sees it now
            drawn = np.concatenate([forward(part)[-1][:, 0] for part in np.array_split(xy, 24)])
            drawn = drawn * spread + middle
            maps.append(drawn.reshape(n, n).astype(np.float16))
            errors.append(float(np.sqrt(np.mean((drawn - dem.ravel()) ** 2))))
            print(f"round {t:4d}   wrong by about {errors[-1]:5.1f} m", flush=True)

        pick = rng.integers(0, len(xy), POINTS)             # look at random points...
        out = forward(xy[pick])                             # ...guess their altitude...
        error = out[-1][:, 0] - truth[pick]                 # ...compare with the real one...
        rate = 2e-3 * min(1, (t + 1) / 50) * 0.03 ** (t / ROUNDS)
        adam(backward(out, error), rate, t + 1)             # ...and correct the weights
    np.savez_compressed("snapshots.npz", steps=photo_rounds, errors=errors, maps=maps, dem=dem)


# ---------- 4. THE DATA ----------

def elevation(lat=4.217, lon=9.172, zoom=12):
    """768 x 768 real altitudes around the summit, one every 76 m (Terrain Tiles, from SRTM)."""
    if os.path.exists("dem.npy"):
        return np.load("dem.npy")
    url = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{}/{}/{}.png"
    x0 = int((lon + 180) / 360 * 2 ** zoom) - 3
    y0 = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * 2 ** zoom) - 3
    rows = []
    for y in range(y0, y0 + 7):
        files = [urllib.request.urlopen(url.format(zoom, x, y)).read() for x in range(x0, x0 + 7)]
        tiles = [Image.open(io.BytesIO(f)) for f in files]
        rows.append(np.hstack([np.asarray(tile.convert("RGB"), np.float32) for tile in tiles]))
    rgb = np.vstack(rows)
    dem = rgb[..., 0] * 256 + rgb[..., 1] + rgb[..., 2] / 256 - 32768       # colours to metres
    dem = np.maximum(dem[180:1716, 60:1596], 0)                             # the sea is at 0
    dem = dem.reshape(768, 2, 768, 2).mean((1, 3))
    np.save("dem.npy", dem)
    return dem


if __name__ == "__main__":
    learn()
