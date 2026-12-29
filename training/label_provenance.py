"""Provenance of the labels of the 3161 usable images. Reads the manifests only.

Categories:
  A  authors of the source, unchanged (also PlantSeg, column Disease; healthy peach, original folder)
  B  iNaturalist community (identification of the observation), unchanged
  C  assigned in the visual review: the source only says «diseased» (peach: diseased leaves -> leaf_curl,
     diseased fruits -> brown_rot, confirmed visually)
  D  changed in the visual review with respect to the label of the source
The visual review was done with an AI assistant, not by a specialist.
Outputs in training/label_provenance/."""
import sys, os, glob
import pandas as pd
root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(root, "training"))
from data import load_records, CLASSES

df = load_records(root, list(CLASSES))
cols = ["sha256", "dataset", "source_label", "modified_in_review", "modified_fields", "review_confidence"]
man = []
for f in glob.glob(os.path.join(root, "*_manifest.csv")) + [os.path.join(root, "plantseg_Metadata_clean.csv")]:
    m = pd.read_csv(f, dtype=str, keep_default_na=False)
    man.append(m[[c for c in cols if c in m.columns]])
man = pd.concat(man).drop_duplicates("sha256")
d = df[["sha256", "client", "label", "split"]].merge(man, on="sha256", how="left").fillna("")
assert len(d) == 3161, len(d)


def origin(r):
    if "only 'Diseased'" in r.modified_fields:
        return "C"
    if r.source_label and r.source_label != r.label:
        return "D"
    if r.client == "inaturalist":
        return "B"
    return "A"


d["origin"] = d.apply(origin, axis=1)
out = os.path.join(root, "training", "label_provenance")
os.makedirs(out, exist_ok=True)
d.to_csv(os.path.join(out, "per_image.csv"), index=False)
for name, rows in [("class_name", "label"), ("source", "client")]:
    t = pd.crosstab(d[rows], d.origin, margins=True, margins_name="total")
    t.to_csv(os.path.join(out, f"{name}_per_origin.csv"))
    print(f"\n{name} x origin (all 3161)\n{t.to_string()}")
cv = os.path.join(root, "training", "cv", "assignment.csv")
t = pd.crosstab(d[d.split == "test"].label, d[d.split == "test"].origin, margins=True, margins_name="total")
t.to_csv(os.path.join(out, "test_v1_class_by_origin.csv"))
print(f"\ntest set of the fixed split\n{t.to_string()}")
print("\nimages D:\n", d[d.origin == "D"][["client", "source_label", "label", "modified_fields"]].to_string())
