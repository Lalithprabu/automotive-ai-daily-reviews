"""Re-time single-scene latency (forward + panoptic) for every checkpoint, 1 CPU thread, nothing else running."""
import glob, json, time
import numpy as np, torch
from pado.models import PanopticOcc, panoptic
from train import load, to_batch
torch.set_num_threads(1)
x = to_batch(load("val"), [0])["imgs"]
for f in sorted(glob.glob("results/eval_*_s*.json")):
    r = json.load(open(f))
    m = PanopticOcc(r["variant"]); m.load_state_dict(torch.load(f"results/ckpt/{r['variant']}_s{r['seed']}.pt")); m.eval()
    with torch.no_grad():
        for _ in range(5): panoptic(m, m(x), r["thr"])
        ts = []
        for _ in range(30):
            t = time.time(); panoptic(m, m(x), r["thr"]); ts.append(time.time() - t)
    r["latency_ms"] = 1000 * float(np.median(ts)); r["latency_note"] = "1 thread, idle machine, median of 30"
    json.dump(r, open(f, "w"), indent=1); print(r["variant"], r["seed"], round(r["latency_ms"], 1))
