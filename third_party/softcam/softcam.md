
/kaggle/working/SoftCAM-UNet-paper/softcam repo/SoftCAM
WARNING: All log messages before absl::InitializeLog() is called are written to STDERR
I0000 00:00:1794281424.138976     239 cudart_stub.cc:31] Could not find cuda drivers on your machine, GPU will not be used.
============================================================
SOFTCAM APTOS TRAINING CONFIG
============================================================
Device: cuda
GPUs available: 2
  Using 2 GPU(s)
Network: resnet50
Conv Classifier (heatmaps): True
Epochs: 20
Batch Size: 64 (per GPU: 32)
Workers: 4 (persistent: True)
Loss: ce
MixUp: 0.5, CutMix: 1.0
Output: /kaggle/working/softcam_aptos
============================================================
Save path: /kaggle/working/softcam_aptos/resnet50/20261110-033045
Train samples: 2929, Val samples: 733
/usr/local/lib/python3.13/dist-packages/torchvision/models/_utils.py:208: UserWarning: The parameter 'pretrained' is deprecated since 0.13 and may be removed in the future, please use 'weights' instead.
  warnings.warn(
/usr/local/lib/python3.13/dist-packages/torchvision/models/_utils.py:223: UserWarning: Arguments other than a weight enum or `None` for 'weights' are deprecated since 0.13 and may be removed in the future. The current behavior is equivalent to passing `weights=ResNet50_Weights.IMAGENET1K_V1`. You can also use `weights=ResNet50_Weights.DEFAULT` to get the most up-to-date weights.
  warnings.warn(msg)
Downloading: "https://download.pytorch.org/models/resnet50-0676ba61.pth" to /root/.cache/torch/hub/checkpoints/resnet50-0676ba61.pth
100%|███████████████████████████████████████| 97.8M/97.8M [00:00<00:00, 228MB/s]
Using DataParallel on 2 GPUs
Model: resnet50, Parameters: 23,518,277

Starting training...
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
Epoch 0 [0/45] Loss: 1.6274
Epoch 0 [20/45] Loss: 1.1736
Epoch 0 [40/45] Loss: 0.9308
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")

Epoch 0 (216.4s):
  Train: Loss=0.9774, QWK=0.5757, Acc=0.6701, AUC=0.8192
  Valid: Loss=0.7920, QWK=0.8568, Acc=0.8008, AUC=0.9236, Kappa=0.6887
  AUC per class: [0.99745995 0.92692244 0.9256099  0.9002272  0.8675549 ]
  Acc per class: [0.98044693 0.3888889  0.9492386  0.21052632 0.12      ]
  Confusion Matrix:
[[351   5   2   0   0]
 [  8  35  47   0   0]
 [  2   2 187   6   0]
 [  0   0  28   8   2]
 [  0   2  36   6   6]]
  -> Best model saved (QWK: 0.8568)
Epoch 1 [0/45] Loss: 0.8056
Epoch 1 [20/45] Loss: 0.7315
Epoch 1 [40/45] Loss: 0.7119

Epoch 1 (203.7s):
  Train: Loss=0.8112, QWK=0.6304, Acc=0.6951, AUC=0.8281
  Valid: Loss=0.7519, QWK=0.8557, Acc=0.8267, AUC=0.9449, Kappa=0.7333
  AUC per class: [0.9969386 0.9338517 0.9436132 0.9206361 0.9294876]
  Acc per class: [0.9888268  0.67777777 0.8527919  0.18421052 0.32      ]
  Confusion Matrix:
[[354   3   1   0   0]
 [ 12  61  16   0   1]
 [  2  23 168   1   3]
 [  0   3  26   7   2]
 [  0   7  24   3  16]]
Epoch 2 [0/45] Loss: 0.6307
Epoch 2 [20/45] Loss: 0.8709
Epoch 2 [40/45] Loss: 0.6754

Epoch 2 (202.5s):
  Train: Loss=0.7543, QWK=0.8000, Acc=0.8063, AUC=0.9186
  Valid: Loss=0.7872, QWK=0.8639, Acc=0.8063, AUC=0.9419, Kappa=0.7059
  AUC per class: [0.9964022  0.92578197 0.93256116 0.9266566  0.9281991 ]
  Acc per class: [0.9888268  0.5555556  0.7461929  0.15789473 0.68      ]
  Confusion Matrix:
[[354   3   1   0   0]
 [ 13  50  22   1   4]
 [  4  11 147   2  33]
 [  0   1  22   6   9]
 [  0   1  12   3  34]]
  -> Best model saved (QWK: 0.8639)
Epoch 3 [0/45] Loss: 0.5472
Epoch 3 [20/45] Loss: 0.5527
Epoch 3 [40/45] Loss: 0.9917

Epoch 3 (202.3s):
  Train: Loss=0.6839, QWK=0.7253, Acc=0.7854, AUC=0.8970
  Valid: Loss=0.7648, QWK=0.8858, Acc=0.8254, AUC=0.9250, Kappa=0.7392
  AUC per class: [0.9970056  0.9525488  0.93737215 0.90374863 0.8341728 ]
  Acc per class: [0.98044693 0.8111111  0.7106599  0.42105263 0.5       ]
  Confusion Matrix:
[[351   6   1   0   0]
 [  6  73  11   0   0]
 [  1  33 140  16   7]
 [  0   3  17  16   2]
 [  0   7   9   9  25]]
  -> Best model saved (QWK: 0.8858)
Epoch 4 [0/45] Loss: 0.4984
Epoch 4 [20/45] Loss: 0.5094
Epoch 4 [40/45] Loss: 0.5268

Epoch 4 (203.0s):
  Train: Loss=0.6122, QWK=0.7341, Acc=0.8122, AUC=0.8961
  Valid: Loss=0.7452, QWK=0.8843, Acc=0.8322, AUC=0.9357, Kappa=0.7463
  AUC per class: [0.9977803  0.93224466 0.9330063  0.90825444 0.9072035 ]
  Acc per class: [0.9888268  0.6888889  0.79695433 0.23684211 0.56      ]
  Confusion Matrix:
[[354   3   1   0   0]
 [  6  62  19   1   2]
 [  1  16 157   9  14]
 [  0   1  20   9   8]
 [  0   4  13   5  28]]
Epoch 5 [0/45] Loss: 0.8887
Epoch 5 [20/45] Loss: 0.4601
Epoch 5 [40/45] Loss: 0.6368

Epoch 5 (202.2s):
  Train: Loss=0.6022, QWK=0.8156, Acc=0.8691, AUC=0.9518
  Valid: Loss=0.8014, QWK=0.8553, Acc=0.8090, AUC=0.9335, Kappa=0.7104
  AUC per class: [0.99744505 0.92512524 0.93813926 0.9204089  0.8866179 ]
  Acc per class: [0.9916201 0.6666667 0.6954315 0.5263158 0.42     ]
  Confusion Matrix:
[[355   2   1   0   0]
 [ 14  60  15   1   0]
 [  8  24 137  21   7]
 [  0   3  11  20   4]
 [  3   4  14   8  21]]
Epoch 6 [0/45] Loss: 0.4585
Epoch 6 [20/45] Loss: 0.7411
Epoch 6 [40/45] Loss: 0.4179

Epoch 6 (202.1s):
  Train: Loss=0.6458, QWK=0.7363, Acc=0.8122, AUC=0.9046
  Valid: Loss=0.7403, QWK=0.8905, Acc=0.8322, AUC=0.9431, Kappa=0.7404
  AUC per class: [0.9979293  0.9376533  0.94225883 0.9209012  0.91657394]
  Acc per class: [0.9860335  0.3888889  0.9593909  0.28947368 0.44      ]
  Confusion Matrix:
[[353   4   1   0   0]
 [  6  35  45   3   1]
 [  0   1 189   3   4]
 [  0   0  25  11   2]
 [  0   2  21   5  22]]
  -> Best model saved (QWK: 0.8905)
Epoch 7 [0/45] Loss: 0.4223
Epoch 7 [20/45] Loss: 0.4546
Epoch 7 [40/45] Loss: 0.4704

Epoch 7 (202.0s):
  Train: Loss=0.5766, QWK=0.8255, Acc=0.8792, AUC=0.9606
  Valid: Loss=0.7511, QWK=0.8971, Acc=0.8363, AUC=0.9336, Kappa=0.7494
  AUC per class: [0.99762386 0.9404527  0.93499506 0.8809542  0.9141435 ]
  Acc per class: [0.9888268  0.47777778 0.88324875 0.34210527 0.58      ]
  Confusion Matrix:
[[354   3   1   0   0]
 [  9  43  34   3   1]
 [  1   3 174   8  11]
 [  0   0  21  13   4]
 [  0   2  14   5  29]]
  -> Best model saved (QWK: 0.8971)
Epoch 8 [0/45] Loss: 0.4591
Epoch 8 [20/45] Loss: 0.6058
Epoch 8 [40/45] Loss: 0.4262

Epoch 8 (201.3s):
  Train: Loss=0.5698, QWK=0.7458, Acc=0.8330, AUC=0.9262
  Valid: Loss=0.7752, QWK=0.8938, Acc=0.8281, AUC=0.9289, Kappa=0.7329
  AUC per class: [0.9964246  0.9296354  0.94213575 0.8695191  0.9068228 ]
  Acc per class: [0.9916201  0.33333334 0.9492386  0.2631579  0.5       ]
  Confusion Matrix:
[[355   2   1   0   0]
 [  9  30  49   1   1]
 [  1   2 187   2   5]
 [  0   0  24  10   4]
 [  0   2  19   4  25]]
Epoch 9 [0/45] Loss: 0.8574
Epoch 9 [20/45] Loss: 0.4272
Epoch 9 [40/45] Loss: 0.9878

Epoch 9 (202.2s):
  Train: Loss=0.5460, QWK=0.7789, Acc=0.8389, AUC=0.9188
  Valid: Loss=0.7415, QWK=0.8954, Acc=0.8417, AUC=0.9245, Kappa=0.7585
  AUC per class: [0.9962384  0.93658197 0.9438783  0.8646725  0.88105416]
  Acc per class: [0.9860335  0.6666667  0.87309647 0.21052632 0.48      ]
  Confusion Matrix:
[[353   4   1   0   0]
 [  5  60  25   0   0]
 [  1  15 172   5   4]
 [  0   1  24   8   5]
 [  0   5  15   6  24]]
Epoch 10 [0/45] Loss: 0.8573
Epoch 10 [20/45] Loss: 0.6303
Epoch 10 [40/45] Loss: 0.4383

Epoch 10 (202.1s):
  Train: Loss=0.5607, QWK=0.7702, Acc=0.8385, AUC=0.9184
  Valid: Loss=0.7216, QWK=0.9036, Acc=0.8513, AUC=0.9384, Kappa=0.7740
  AUC per class: [0.99640965 0.9424226  0.9404027  0.9094661  0.9032211 ]
  Acc per class: [0.9888268  0.7111111  0.84771574 0.31578946 0.54      ]
  Confusion Matrix:
[[354   3   1   0   0]
 [  7  64  19   0   0]
 [  1  15 167   7   7]
 [  0   1  21  12   4]
 [  0   4  13   6  27]]
  -> Best model saved (QWK: 0.9036)
Epoch 11 [0/45] Loss: 0.6651
Epoch 11 [20/45] Loss: 0.6876
Epoch 11 [40/45] Loss: 0.5105

Epoch 11 (199.4s):
  Train: Loss=0.6012, QWK=0.6917, Acc=0.7965, AUC=0.8857
  Valid: Loss=0.7337, QWK=0.8999, Acc=0.8458, AUC=0.9356, Kappa=0.7632
  AUC per class: [0.99585104 0.9449801  0.9460376  0.89125323 0.89964855]
  Acc per class: [0.9888268  0.56666666 0.9187817  0.23684211 0.5       ]
  Confusion Matrix:
[[354   3   1   0   0]
 [  7  51  30   2   0]
 [  0   9 181   2   5]
 [  0   0  26   9   3]
 [  0   4  15   6  25]]
Epoch 12 [0/45] Loss: 0.4033
Epoch 12 [20/45] Loss: 0.4274
Epoch 12 [40/45] Loss: 0.5347

Epoch 12 (200.1s):
  Train: Loss=0.5311, QWK=0.7868, Acc=0.8576, AUC=0.9528
  Valid: Loss=0.7245, QWK=0.9060, Acc=0.8513, AUC=0.9321, Kappa=0.7723
  AUC per class: [0.9955158  0.94097114 0.94699407 0.90424085 0.87282574]
  Acc per class: [0.9888268  0.6        0.9137056  0.31578946 0.48      ]
  Confusion Matrix:
[[354   3   1   0   0]
 [  6  54  29   1   0]
 [  0   9 180   5   3]
 [  0   0  22  12   4]
 [  0   4  15   7  24]]
  -> Best model saved (QWK: 0.9060)
Epoch 13 [0/45] Loss: 0.8979
Epoch 13 [20/45] Loss: 0.7752
Epoch 13 [40/45] Loss: 0.4064

Epoch 13 (201.8s):
  Train: Loss=0.5594, QWK=0.7527, Acc=0.8205, AUC=0.9047
  Valid: Loss=0.7294, QWK=0.9003, Acc=0.8472, AUC=0.9368, Kappa=0.7673
  AUC per class: [0.9946667  0.935908   0.9448159  0.91465354 0.8938507 ]
  Acc per class: [0.9888268  0.67777777 0.8527919  0.31578946 0.52      ]
  Confusion Matrix:
[[354   3   1   0   0]
 [  6  61  22   1   0]
 [  1  20 168   3   5]
 [  0   1  22  12   3]
 [  0   4  14   6  26]]
Epoch 14 [0/45] Loss: 0.4456
Epoch 14 [20/45] Loss: 0.8491
Epoch 14 [40/45] Loss: 0.4879

Epoch 14 (202.4s):
  Train: Loss=0.5159, QWK=0.7576, Acc=0.8406, AUC=0.9461
  Valid: Loss=0.7285, QWK=0.9011, Acc=0.8527, AUC=0.9316, Kappa=0.7741
  AUC per class: [0.9954786  0.93844825 0.9456588  0.9159788  0.86257684]
  Acc per class: [0.9860335  0.62222224 0.92893404 0.2631579  0.46      ]
  Confusion Matrix:
[[353   4   1   0   0]
 [  6  56  27   1   0]
 [  0   8 183   3   3]
 [  0   1  23  10   4]
 [  0   4  17   6  23]]
Epoch 15 [0/45] Loss: 0.5710
Epoch 15 [20/45] Loss: 0.4418
Epoch 15 [40/45] Loss: 0.3958

Epoch 15 (204.0s):
  Train: Loss=0.5479, QWK=0.7878, Acc=0.8674, AUC=0.9338
  Valid: Loss=0.7233, QWK=0.9054, Acc=0.8527, AUC=0.9391, Kappa=0.7751
  AUC per class: [0.9944135  0.93893206 0.9419369  0.9195002  0.9004685 ]
  Acc per class: [0.9888268  0.64444447 0.88324875 0.31578946 0.54      ]
  Confusion Matrix:
[[354   3   1   0   0]
 [  7  58  24   1   0]
 [  1  11 174   5   6]
 [  0   0  22  12   4]
 [  0   4  13   6  27]]
Epoch 16 [0/45] Loss: 0.8536
Epoch 16 [20/45] Loss: 0.4055
Epoch 16 [40/45] Loss: 0.4064

Epoch 16 (202.6s):
  Train: Loss=0.5498, QWK=0.6591, Acc=0.7774, AUC=0.8788
  Valid: Loss=0.7187, QWK=0.9058, Acc=0.8581, AUC=0.9370, Kappa=0.7833
  AUC per class: [0.9953743  0.94173145 0.9454788  0.916471   0.8860322 ]
  Acc per class: [0.9888268  0.65555555 0.9086294  0.31578946 0.5       ]
  Confusion Matrix:
[[354   3   1   0   0]
 [  6  59  23   2   0]
 [  0  10 179   4   4]
 [  0   0  22  12   4]
 [  0   4  15   6  25]]
Epoch 17 [0/45] Loss: 0.4164
Epoch 17 [20/45] Loss: 0.3959
Epoch 17 [40/45] Loss: 0.4112

Epoch 17 (201.5s):
  Train: Loss=0.5184, QWK=0.7868, Acc=0.8507, AUC=0.9406
  Valid: Loss=0.7210, QWK=0.9066, Acc=0.8554, AUC=0.9344, Kappa=0.7782
  AUC per class: [0.9955903  0.9406774  0.94477797 0.90098447 0.8901025 ]
  Acc per class: [0.9888268  0.6        0.92893404 0.2631579  0.52      ]
  Confusion Matrix:
[[354   3   1   0   0]
 [  6  54  29   1   0]
 [  0   7 183   2   5]
 [  0   0  24  10   4]
 [  0   4  14   6  26]]
  -> Best model saved (QWK: 0.9066)
Epoch 18 [0/45] Loss: 0.6429
Epoch 18 [20/45] Loss: 0.9152
Epoch 18 [40/45] Loss: 0.4016

Epoch 18 (200.7s):
  Train: Loss=0.5527, QWK=0.7527, Acc=0.8319, AUC=0.9512
  Valid: Loss=0.7166, QWK=0.9059, Acc=0.8581, AUC=0.9368, Kappa=0.7833
  AUC per class: [0.9954711 0.9407983 0.9451095 0.9136691 0.8891947]
  Acc per class: [0.9860335  0.65555555 0.9137056  0.31578946 0.5       ]
  Confusion Matrix:
[[353   4   1   0   0]
 [  6  59  24   1   0]
 [  0   9 180   3   5]
 [  0   0  22  12   4]
 [  0   4  15   6  25]]
Epoch 19 [0/45] Loss: 0.3993
Epoch 19 [20/45] Loss: 0.4033
Epoch 19 [40/45] Loss: 0.9109

Epoch 19 (202.4s):
  Train: Loss=0.5311, QWK=0.7410, Acc=0.8253, AUC=0.9300
  Valid: Loss=0.7182, QWK=0.9078, Acc=0.8581, AUC=0.9369, Kappa=0.7831
  AUC per class: [0.99529237 0.94052184 0.9436699  0.91419923 0.89071745]
  Acc per class: [0.9888268  0.6333333  0.9137056  0.31578946 0.52      ]
  Confusion Matrix:
[[354   3   1   0   0]
 [  6  57  26   1   0]
 [  0   9 180   3   5]
 [  0   0  22  12   4]
 [  0   4  14   6  26]]
  -> Best model saved (QWK: 0.9078)

============================================================
Best validation QWK: 0.9078 at epoch 19
============================================================

=== Final Evaluation (Best Model) ===
FINAL: QWK=0.9078, Acc=0.8581, AUC=0.9369
Confusion Matrix:
[[354   3   1   0   0]
 [  6  57  26   1   0]
 [  0   9 180   3   5]
 [  0   0  22  12   4]
 [  0   4  14   6  26]]

Generating heatmaps...
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
Heatmaps saved to /kaggle/working/softcam_aptos/resnet50/20261110-033045/heatmaps

Generating submission...
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
/usr/local/lib/python3.13/dist-packages/torchvision/transforms/functional.py:475: UserWarning: Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.
  warnings.warn("Anti-alias option is always applied for PIL Image input. Argument antialias is ignored.")
Submission saved: /kaggle/working/softcam_aptos/resnet50/20261110-033045/submission.csv
diagnosis
0     233
1      78
2    1459
3     107
4      51
Name: count, dtype: int64

Done!
