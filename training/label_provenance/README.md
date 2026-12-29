# Label provenance

Script: `training/label_provenance.py` (reads the manifests only); tables in `training/label_provenance/`. Categories (column `origin`), over the 3161 usable images:

- `A`, **source authors, unchanged**: datasets labelled by their authors (also PlantSeg, column `Disease`; the healthy peach images from the original folder; figures from articles and theses identified by their authors).
- `B`, **iNaturalist community, unchanged**: identification of the observation on iNaturalist.
- `C`, **assigned in the visual review**: the source only says "diseased". These are the 221 diseased peach images: leaves → `leaf_curl` (peach leaf curl), fruits → `brown_rot` (brown rot), confirmed visually.
- `D`, **changed in the visual review** with respect to the source label.

The visual review was done with an AI assistant, not by a specialist. The field `modified_in_review = yes` (706 images) overstates the labels that were touched: in most cases it means that a field was filled in or normalised (organ, image crop, disease written out in full), not that the class changed.

| Class | A | B | C | D | Total |
|---|---|---|---|---|---|
| healthy | 1140 | 505 | 0 | 0 | 1645 |
| brown rot (`brown_rot`) | 212 | 149 | 93 | 0 | 454 |
| peach leaf curl (`leaf_curl`) | 105 | 197 | 128 | 1 | 431 |
| apple scab (`scab`) | 361 | 21 | 0 | 0 | 382 |
| bacterial canker of kiwifruit (PSA, `psa`) | 168 | 2 | 0 | 0 | 170 |
| sharka | 49 | 3 | 0 | 1 | 53 |
| brown spot (`brown_spot`) | 26 | 0 | 0 | 0 | 26 |
| **Total** | **2061** | **877** | **221** | **2** | **3161** |

The two `D` images: an iNaturalist observation changed from "healthy" to `leaf_curl`, a PlantDoc photo changed from "healthy" to `sharka`.
