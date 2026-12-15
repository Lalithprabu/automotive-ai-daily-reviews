"""Generate the synthetic splits: python make_data.py [split]  (train 4000 / val 500 / test 1000 scenes)."""
import sys, time
import numpy as np
from pado.scenes import build_split

SPLITS = {"train": (4000, 101), "val": (500, 202), "test": (1000, 303)}

if __name__ == "__main__":
    for name in (sys.argv[1:] or SPLITS):
        n, seed = SPLITS[name]
        t = time.time()
        d = build_split(n, seed)
        np.savez_compressed(f"data/{name}.npz", **d)
        print(name, n, f"{time.time()-t:.0f}s", "objects/scene", d["n_obj"].mean().round(2),
              "tight", d["tight"].mean().round(3), "group", d["group"].mean().round(3), flush=True)
