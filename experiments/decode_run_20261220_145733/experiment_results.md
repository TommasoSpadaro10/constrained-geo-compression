# Decode experiments (CNNW v6 on HYPR-DCT3D, held-out SDRBench vs LLNL ZFP)

Start: 2026-12-20 14:57:33

| Run | Label | Steps | H | Weights B | Epochs | Train s | PSNR TC 256B | PSNR QV 256B | PSNR CL 256B | Avg PSNR (9) | Gain vs linear | Gain vs ZFP | Dec us (mean) | Dec us (p95 max) |
|:--:|:--|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|:--:|
| 1 | h4_s1_ref | 1 | 4 | 3944 | 40 | 70 | 64.47 | 52.95 | 38.98 | 56.19 | +1.17 | +5.07 | 84.5 | 112.7 |
| 2 | h8_s1_ref | 1 | 8 | 11320 | 40 | 105 | 64.74 | 52.98 | 39.25 | 56.40 | +1.38 | +5.28 | 168.4 | 215.3 |

End: 2026-12-20 15:00:29
