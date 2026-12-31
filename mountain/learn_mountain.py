"""A neural network learns the shape of Mount Cameroon.

Input: a position (x, y). Output: the elevation there. Nothing else.
Random Fourier features (Tancik et al., 2020) + a small MLP, written in plain NumPy:
forward pass, backpropagation and Adam are all below.

    pip install numpy pillow
    python learn_mountain.py          # writes snapshots.npz, a few minutes on 4 CPU cores

Elevation: Terrain Tiles on AWS (Mapzen / SRTM), zoom 12, 38 m per pixel.
"""
import io, math, os, time, urllib.request
import numpy as np
from PIL import Image

LAT, LON, ZOOM = 4.217, 9.172, 12
TILES = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{}/{}/{}.png"
STEPS, BATCH, WIDTH, FEATURES = 2000, 12288, 256, 256
rng = np.random.default_rng(1909)          # 1909: a major eruption of the volcano


def elevation():
    """768 x 768 grid of elevations in metres, 76 m per cell, sea at 0."""
    if os.path.exists("dem.npy"):
        return np.load("dem.npy")
    n = 2 ** ZOOM
    cx = int((LON + 180) / 360 * n)
    cy = int((1 - math.asinh(math.tan(math.radians(LAT))) / math.pi) / 2 * n)
    dem = np.zeros((7 * 256, 7 * 256), np.float32)
    for j in range(7):
        for i in range(7):
            raw = urllib.request.urlopen(TILES.format(ZOOM, cx - 3 + i, cy - 3 + j)).read()
            r, g, b = np.moveaxis(np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"), np.float32), 2, 0)
            dem[j * 256:j * 256 + 256, i * 256:i * 256 + 256] = r * 256 + g + b / 256 - 32768
    dem = np.maximum(dem[180:180 + 1536, 60:60 + 1536], 0)
    dem = dem.reshape(768, 2, 768, 2).mean((1, 3))
    np.save("dem.npy", dem)
    return dem


class Network:
    def __init__(self):
        # Frequencies of three sizes: the whole volcano, its flanks, its gullies and craters.
        scale = np.repeat([1.5, 6.0, 16.0], [40, 88, 128])
        self.freq = (rng.normal(size=(2, FEATURES)) * scale).astype(np.float32)
        sizes = [2 * FEATURES, WIDTH, WIDTH, WIDTH, 1]
        self.W = [(rng.normal(size=(a, b)) * math.sqrt(2 / a)).astype(np.float32) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.W[-1] *= 0.3
        self.m = [np.zeros_like(p) for p in self.W + self.b]
        self.v = [np.zeros_like(p) for p in self.W + self.b]
        self.t = 0

    def forward(self, xy):
        phase = 2 * np.pi * xy @ self.freq
        self.a = [np.concatenate([np.sin(phase), np.cos(phase)], 1)]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = self.a[-1] @ W + b
            self.a.append(np.maximum(z, 0) if i < len(self.W) - 1 else z)
        return self.a[-1][:, 0]

    def backward(self, error):
        """Gradient of the mean squared error, from the last layer to the first."""
        d = (2 * error / len(error))[:, None]
        gW, gb = [], []
        for i in reversed(range(len(self.W))):
            gW.insert(0, self.a[i].T @ d)
            gb.insert(0, d.sum(0))
            if i:
                d = (d @ self.W[i].T) * (self.a[i] > 0)
        return gW + gb

    def adam(self, grads, lr):
        self.t += 1
        for p, g, m, v in zip(self.W + self.b, grads, self.m, self.v):
            m += 0.1 * (g - m)
            v += 0.001 * (g * g - v)
            p -= lr * (m / (1 - 0.9 ** self.t)) / (np.sqrt(v / (1 - 0.999 ** self.t)) + 1e-8)


def main():
    dem = elevation()
    n = len(dem)
    mean, std = dem.mean(), dem.std()
    axis = (np.arange(n, dtype=np.float32) + 0.5) / n
    xy = np.stack(np.meshgrid(axis, axis), -1).reshape(-1, 2)
    target = ((dem - mean) / std).ravel()
    net = Network()
    keep = sorted({0} | {int(round(s)) for s in np.geomspace(1, STEPS, 90)})
    maps, errors, t0 = [], [], time.time()
    for step in range(STEPS + 1):
        if step in keep:
            z = np.concatenate([net.forward(p) for p in np.array_split(xy, 24)]) * std + mean
            maps.append(z.reshape(n, n).astype(np.float16))
            errors.append(float(np.sqrt(np.mean((z - dem.ravel()) ** 2))))
            print(f"step {step:5d}  error {errors[-1]:7.1f} m  {time.time() - t0:5.0f} s", flush=True)
        pick = rng.integers(0, len(xy), BATCH)
        error = net.forward(xy[pick]) - target[pick]
        net.adam(net.backward(error), 2e-3 * min(1, (step + 1) / 50) * 0.03 ** (step / STEPS))
    np.savez_compressed("snapshots.npz", steps=keep, errors=errors, maps=maps, dem=dem)


if __name__ == "__main__":
    main()
