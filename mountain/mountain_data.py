"""Downloads the real altitudes around Mount Cameroon. No deep learning here.

Source: Terrain Tiles on AWS (Mapzen), made from SRTM data.
"""
import io, math, os, urllib.request
import numpy as np
from PIL import Image

LAT, LON, ZOOM = 4.217, 9.172, 12
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{}/{}/{}.png"


def load_mountain():
    """Returns a grid of 768 x 768 altitudes in metres, one point every 76 m, the sea at 0."""
    if os.path.exists("mountain.npy"):                  # already downloaded
        return np.load("mountain.npy")

    # The map of the world is cut into 2^ZOOM x 2^ZOOM square tiles (Web Mercator projection).
    # Tile that holds the summit, LAT in radians in the second formula:
    #     x = (LON + 180) / 360 * 2^ZOOM
    #     y = (1 - asinh(tan(LAT)) / pi) / 2 * 2^ZOOM
    # We take 7 x 7 tiles around it, so the first one is 3 tiles before.
    x0 = int((LON + 180) / 360 * 2 ** ZOOM) - 3
    y0 = int((1 - math.asinh(math.tan(math.radians(LAT))) / math.pi) / 2 * 2 ** ZOOM) - 3

    mountain = np.zeros((7 * 256, 7 * 256), np.float32)
    for j in range(7):
        for i in range(7):
            file = urllib.request.urlopen(URL.format(ZOOM, x0 + i, y0 + j)).read()
            tile = np.asarray(Image.open(io.BytesIO(file)).convert("RGB"), np.float32)
            red, green, blue = tile[:, :, 0], tile[:, :, 1], tile[:, :, 2]
            # the altitude is stored as a colour:
            #     altitude = red * 256 + green + blue / 256 - 32768
            altitude = red * 256 + green + blue / 256 - 32768
            mountain[j * 256:(j + 1) * 256, i * 256:(i + 1) * 256] = altitude

    mountain = mountain[180:1716, 60:1596]                             # keep the volcano in the middle
    mountain = np.maximum(mountain, 0)                                 # the sea is at 0
    mountain = mountain.reshape(768, 2, 768, 2).mean(axis=(1, 3))      # mean of 2 x 2 points
    np.save("mountain.npy", mountain)
    return mountain
