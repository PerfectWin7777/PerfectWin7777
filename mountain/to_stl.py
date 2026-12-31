"""Writes the relief learned by the network as a closed 3D model (binary STL), 58 km wide, heights x 2.

    python to_stl.py        # reads snapshots.npz, writes mount-cameroon.stl
"""
import numpy as np

N, WIDTH_KM, EXAGGERATION, BASE_KM = 192, 58.4, 2.0, 1.2
z = np.load("snapshots.npz")["maps"][-1].astype(np.float32)
k = len(z) // N
z = np.maximum(z.reshape(N, k, N, k).mean((1, 3)), 0) / 1000 * EXAGGERATION
axis = (np.arange(N) - (N - 1) / 2) * WIDTH_KM / N
x, y = np.meshgrid(axis, -axis)                         # north up
top = np.stack([x, y, z], -1)
low = np.stack([x, y, np.full_like(z, -BASE_KM)], -1)


def sheet(p):
    """Two triangles per cell of a grid of points."""
    a, b, c, d = p[:-1, :-1], p[1:, :-1], p[1:, 1:], p[:-1, 1:]
    return np.concatenate([np.stack([a, b, c], -2), np.stack([a, c, d], -2)]).reshape(-1, 3, 3)


def ring(p):
    return np.concatenate([p[0, :-1], p[:-1, -1], p[-1, :0:-1], p[:0:-1, 0], p[0, :1]])


tri = np.concatenate([sheet(top), sheet(low)[:, ::-1], sheet(np.stack([ring(low), ring(top)]))])
normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
normal /= np.linalg.norm(normal, axis=1, keepdims=True)
out = np.zeros(len(tri), np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
out["n"], out["v"] = normal, tri
with open("mount-cameroon.stl", "wb") as f:
    f.write(b"Mount Cameroon, relief learned by a neural network".ljust(80) + np.uint32(len(tri)).tobytes() + out.tobytes())
print(len(tri), "triangles")
