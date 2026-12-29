# Split with at most 1000 train images per client and class

```
split                                    heldout   test  train   val    All
client                reviewed_disease                                  
c01_plantvillage      bacterial_spot      2795   1086   1000   543   5424
                      black_rot            511    432   1000   216   2159
                      early_blight         400    400   1000   200   2000
                      healthy            11916   3694   1000  1845  18455
                      late_blight         1030    581   1000   290   2901
                      mosaic                 0    200    700   100   1000
                      powdery_mildew      1020    579   1000   288   2887
                      yellow              2749   1072   1000   536   5357
c02_potato_leaf       healthy                0     73    253    36    362
                      late_blight            0     14     46     7     67
c04_tomato_leaves     bacterial_spot         0     22     77    11    110
                      healthy                0     22     74    10    106
                      late_blight            0     20     68    10     98
                      powdery_mildew         0     32    109    16    157
c06_apple_tree_segm   brown_spot             0     44    149    21    214
                      healthy                0     82    286    41    409
                      rust                   0     70    240    34    344
c08_indigenous_apple  healthy              721    492   1000   246   2459
                      mosaic               766    505   1000   252   2523
c09_jmuben3           rust                   0     61    211    30    302
c10_rice              brown_spot             0    240    840   120   1200
c11_sugarcane_image   brown_spot             3    288   1000   143   1434
                      healthy                0     86    301    43    430
                      yellow                 0    184    641    91    916
c12_sugarcane_disease healthy                0     96    333    47    476
                      mosaic                 0     76    263    37    376
                      rust                   0     90    312    45    447
                      yellow                 0    100    345    49    494
All                                      21911  10641  15248  5307  53107
```
