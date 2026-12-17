Accuracy (%), BLEU (text rec.), PSNR in dB (image rec.); -4 dB / 12 dB, mean ± std over seeds.

| Method | Text Cls. | Video Sent. | Image Cls. | Text Rec. | Image Rec. | VQA |
|---|---|---|---|---|---|---|
| SSCC | 49.1±0.0 / 81.5±0.5 | 60.3±8.1 / 82.9±0.9 | 10.0±0.0 / 92.2±0.2 | 0.000 / 1.000 | 12.50±0.00 / 36.15±0.00 | 24.0±0.0 / 49.9±0.1 |
| DeepSC | n/a | n/a | n/a | 0.127±0.004 / 0.757±0.026 | n/a | n/a |
| MU-SC | n/a | n/a | n/a | n/a | n/a | 33.1±0.1 / 39.9±0.1 |
| VQ-VAE-SC | n/a | n/a | 10.0±0.0 / 86.4±0.2 | n/a | 11.41±0.25 / 22.04±0.08 | n/a |
| U-DeepSC | 72.8±9.1 / 73.6±9.6 (76.9±1.5 / 78.0±1.1 without 2 of 10 failed seeds) | 79.1±5.9 / 81.3±6.7 (81.0±0.4 / 83.4±0.4 without 1 of 10 failed seeds) | 34.9±5.6 / 44.0±7.7 | 0.161±0.009 / 0.999±0.001 | 19.01±0.02 / 24.47±0.11 | 30.6±0.5 / 32.3±0.4 |
| MSL (ours) | 80.3 / 80.4 | 83.4 / 83.7 | 93.6 / 93.8 | 0.482 / 0.640 | 19.28 / 20.01 | 45.3 / 46.2 |

Channel uses per message (MSL: the full message).

| Method | Text Cls. | Video Sent. | Image Cls. | Text Rec. | Image Rec. | VQA |
|---|---|---|---|---|---|---|
| SSCC | 2,048 | 1,048,576 | 16,384 | 2,048 | 16,384 | 65,536 |
| DeepSC | n/a | n/a | n/a | 256 | n/a | n/a |
| MU-SC | n/a | n/a | n/a | n/a | n/a | 16 |
| VQ-VAE-SC | n/a | n/a | 512 | n/a | 512 | n/a |
| U-DeepSC | 8 | 24 | 8 | 256 | 512 | 16 |
| MSL (ours) | 1,024 | 768 | 1,024 | 1,024 | 1,024 | 2,048 |
