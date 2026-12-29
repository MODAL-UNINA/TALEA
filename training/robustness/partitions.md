# Alternative client partitions

## client_rare_in_inaturalist (93 moved images)

Images per client and class (all):

```
label          healthy  brown_rot  leaf_curl  scab  sharka  psa  brown_spot  total
client                                                                                      
applescabfds        85        0      0            189       0    0                 0     274
bugwood              0       96      0              0      11    0                 0     107
diamos             138        0      0              0       0    0                 0     138
further_sources         3        0      0              2       0    0                 0       5
inaturalist        505      149    198             21      16   56                26     971
nzdl               262        0      0              0       0   77                 0     339
peach              378       93    128              0       0    0                 0     599
plantdoc            62        0      0             43       1    0                 0     106
plantseg             0      116    105            127      25    0                 0     373
roboflow_kiwi      212        0      0              0       0   37                 0     249
```

Training images per client and fold:

```
               fold0  fold1  fold2  fold3  fold4
client                                          
applescabfds     186    189    196    189    176
bugwood           74     76     76     74     74
diamos            86     69    105    109     99
further_sources       5      4      1      2      5
inaturalist      680    689    682    674    686
nzdl             221    213    241    239    231
peach            425    420    407    414    432
plantdoc          73     72     75     76     74
plantseg         261    264    263    258    260
roboflow_kiwi    173    178    175    171    171
```

## client_dirichlet_a0.1 (attempts: 4)

Images per client and class (all):

```
label   healthy  brown_rot  leaf_curl  scab  sharka  psa  brown_spot  total
client                                                                               
d00         229        0      1              0      42    2                 0     274
d01         337       28      0              0      10    2                 3     380
d02           0        5      0             55       0    0                 0      60
d03         212        0      0             11       0    0                22     245
d04           0      165    349            307       0  166                 0     987
d05         416        0      1              9       0    0                 1     427
d06          99        0      1              0       1    0                 0     101
d07         316        0     79              0       0    0                 0     395
d08          36        2      0              0       0    0                 0      38
d09           0      254      0              0       0    0                 0     254
```

Training images per client and fold:

```
        fold0  fold1  fold2  fold3  fold4
client                                   
d00       213    195    202    190    170
d01       215    270    275    294    291
d02        40     41     40     43     43
d03       188    161    166    161    167
d04       707    669    677    694    702
d05       309    300    295    252    278
d06        60     47     59     89     84
d07       259    285    297    276    272
d08        18     29     31     27     28
d09       175    177    179    180    173
```

## client_dirichlet_a0.5 (attempts: 1)

Images per client and class (all):

```
label   healthy  brown_rot  leaf_curl  scab  sharka  psa  brown_spot  total
client                                                                               
d00          43      128      0              0       1   38                 0     210
d01           1       65     14              0       3    5                 0      88
d02         185       29     66             65      11    3                 0     359
d03         154        0      0            177      15    1                 1     348
d04          53        7     27             33       6   15                 0     141
d05         243       81    116             67       4   11                 5     527
d06          14       91     47              7      10   22                11     202
d07         302        1     91              4       1   68                 9     476
d08         640       14     54             28       2    0                 0     738
d09          10       38     16              1       0    7                 0      72
```

Training images per client and fold:

```
        fold0  fold1  fold2  fold3  fold4
client                                   
d00       157    127    141    158    144
d01        62     65     65     59     66
d02       264    233    251    246    267
d03       226    248    238    243    243
d04       102     88     93    102     96
d05       387    365    350    360    387
d06       141    140    141    135    122
d07       360    350    342    302    278
d08       437    505    551    556    548
d09        48     53     49     45     57
```

## client_dirichlet_a1.0 (attempts: 1)

Images per client and class (all):

```
label   healthy  brown_rot  leaf_curl  scab  sharka  psa  brown_spot  total
client                                                                               
d00         104       29     63             56       9   16                 3     280
d01          58       48      4            100       9   86                10     315
d02         421        0     17              2       3    6                 1     450
d03          93       87     35             17      12   21                 0     265
d04         721       57     92             55       4    4                 5     938
d05           2       13     60              7       2    5                 1      90
d06           5       61     55             20       3    0                 1     145
d07          18       27     23             64       6   27                 4     169
d08         181       41     71             25       2    5                 0     325
d09          42       91     11             36       3    0                 1     184
```

Training images per client and fold:

```
        fold0  fold1  fold2  fold3  fold4
client                                   
d00       220    156    176    209    221
d01       219    234    207    207    206
d02       327    285    298    334    331
d03       199    200    192    155    179
d04       593    688    717    653    614
d05        57     64     61     70     58
d06       105     98     84     99    108
d07       115    107    127    121    120
d08       230    230    228    226    224
d09       119    112    131    132    147
```
