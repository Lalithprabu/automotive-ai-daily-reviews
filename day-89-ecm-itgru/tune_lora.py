"""Choose the online-LoRA learning rate on the separate AGED validation cells (valaged), never on test.
    python tune_lora.py --chem lco"""
import argparse, json
import numpy as np, torch
import evaluate as E
from train import ROOT, load, load_model, origins

ap = argparse.ArgumentParser(); ap.add_argument("--chem", default="lco"); a = ap.parse_args()
torch.set_num_threads(1)
d = load(a.chem, "valaged"); m, n, ck = load_model(a.chem, "full", "ecm", "load", 0)
p, t0 = origins(d); Y = E.truth(d, p, t0)
res = {"offline": E.rmse_h(E.predict(m, n, d, p, t0) - Y)}
for lr in (3e-4, 1e-3, 3e-3):
    E.LORA["lr"] = lr
    pr = np.zeros_like(Y)
    for c in np.unique(d["cell"]):
        out, _ = E.online_lora(m, n, d, np.where(d["cell"] == c)[0], ck["sd_k"])
        for k, v in out.items(): pr[p == k] = v
    res[f"lr={lr}"] = E.rmse_h(pr - Y)
    print(a.chem, lr, res[f"lr={lr}"], flush=True)
print(json.dumps(res))
json.dump(res, open(ROOT / f"results/lora_tuning_{a.chem}.json", "w"), indent=1)
