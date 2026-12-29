# AGRIFOLD data (second test bed)

They are downloaded into `agrifold_data/` (outside the repository: 21 GB).
Each dataset has its own folder: original archive + `extracted/`. Checksums in `agrifold_data/SHA256SUMS`.
Scripts: `download_mendeley.sh` (download), `extract.sh` (extraction with a check of the paths; tools from the conda environment `archives`, libarchive + p7zip from conda-forge).

| Folder | Dataset (citation of the AGRIFOLD paper) | Source | Version | Licence | Extracted images |
|---|---|---|---|---|---|
| apple_tree_leaf_segm | Apple Tree Leaf Disease Segmentation (Feng & Chao, 2022) | ScienceDB 10.11922/sciencedb.01627 | V1 (MD5 checked) | CC BY-NC-SA 4.0 | 3282 (images + masks) |
| indigenous_apple | Indigenous Dataset for Apple Leaf Disease (Yatoo & Sharma, 2024) | Mendeley 9m2dcb5mmr | v3 | CC BY 4.0 | 7505 |
| jmuben3 | JMuBEN 3 (Jepkoech et al., 2023) | Mendeley jjn4ht687d | v4 | CC BY 4.0 | 1383 |
| plantvillage | PlantVillage, version of Pandian & Gopal (2019) | Mendeley tywbtsjrjv | v1 | CC0 1.0 | 116934 (with and without augmentation; the paper cites 61486 = with augmentation) |
| potato_tilahun | Potato Leaf (Healthy and Late Blight) (Tilahun, 2020) | Mendeley v4w72bsts5 | v1 (a v2 now exists) | CC BY 4.0 | 430 |
| rice_leaf_disease | Rice Leaf Disease Image Samples (Sethy et al., 2020) | Mendeley fwcj7stb8r | v2 | CC BY 4.0 | 5932 |
| sugarcane_leaf_disease | Sugarcane Leaf Disease (Daphal & Koli, 2022) | Mendeley 9424skmnrk | v1 | CC BY 4.0 | 2521 (the paper says 2569) |
| sugarcane_leaf_image | Sugarcane Leaf Image Dataset (Thite et al., 2023) | Mendeley 9twjtv92vk | v1 | CC BY 4.0 | 6748 |
| tomato_leaves | Dataset of Tomato Leaves (Huang & Chang, 2020) | Mendeley ngdgg79rzb | v1 | CC BY 4.0 | 92784 (contains copies for the CV and augmentation; the subset used by the paper has to be selected) |

Missing:
- Corn Leaf Disease (Indika & Saputra, 2023), Kaggle 10.34740/KAGGLE/DSV/6341289 and Potato Disease Leaf Dataset PLD (Rizwan et al., 2021), Kaggle 10.34740/KAGGLE/DS/1562973: they require a Kaggle account.
- PlantDoc: the cleaned version used in this study is not suitable for the replication, which needs the original.
