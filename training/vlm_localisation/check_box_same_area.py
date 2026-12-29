import json, os, sys
sys.path.insert(0, "training/second_opinion"); sys.path.insert(0, "training")
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
from vlm_localise import box_map, images_with_masks, ROOT, SIZE, OUT, metrics
from heatmap import load_mask
d = images_with_masks()
recs = {json.loads(l)["sha256"]: json.loads(l) for l in open(f"{OUT}/vlm_box.jsonl")}
rows = []
for n in (132, 134, 159):
    G = np.load(f"{OUT}/gatt_{n}.npz")
    for p in d[d.split == "test"].itertuples():
        M = load_mask(os.path.join(ROOT, p.local_mask_path), SIZE)
        if M.sum() == 0: continue
        g = G[p.sha256]; B, _ = box_map(recs[p.sha256])
        if B.any():
            side = int(round(np.sqrt(B.sum())))
            i, j = np.unravel_index(g.argmax(), g.shape)
            r0 = int(np.clip(i - side // 2, 0, SIZE - side)); c0 = int(np.clip(j - side // 2, 0, SIZE - side))
            A = np.zeros_like(B); A[r0:r0 + side, c0:c0 + side] = True
            ctrl, comb = g * A, g * B
        else:
            ctrl = comb = g
        rows.append(dict(run=n, sha=p.sha256, label=p.label, gatt=metrics(g, M)["energy"], vlm=metrics(comb, M)["energy"],
                         ctrl=metrics(ctrl, M)["energy"], pg=metrics(g, M)["pointing"], pv=metrics(comb, M)["pointing"]))
D = pd.DataFrame(rows)
for n, x in D.groupby("run"):
    print(n, "gatt energy %.3f  gatt x VLM box %.3f  gatt x same-area box on the gatt peak %.3f  p(VLM vs control) %.2g" % (
        x.gatt.mean(), x.vlm.mean(), x.ctrl.mean(), wilcoxon(x.vlm, x.ctrl).pvalue),
        " p(VLM vs gatt) %.2g" % wilcoxon(x.vlm, x.gatt).pvalue)
print(D.groupby("label")[["gatt", "vlm", "ctrl", "pg", "pv"]].mean().round(3).assign(n=D.groupby("label").size() // 3))
D.to_csv(f"{OUT}/check_box_same_area.csv", index=False)
