# Results (synthetic; 400 held-out sequences, 3 observed + 6 future frames, dt 0.5 s; seeds [0, 1])

Each model row is averaged over the seeds it was trained with (see 'Per seed').

| Model | params | avg mIoU | avg IoU | dynamic mIoU | mIoU @0.5 s | mIoU @3.0 s | IoU @3.0 s |
|---|---|---|---|---|---|---|---|
| persistence (copy last frame) | - | 0.4470 | 0.5813 | 0.1642 | 0.5784 | 0.3963 | 0.5025 |
| ego-warp persistence (+ ground extension) | - | 0.6777 | 0.8457 | 0.1626 | 0.8075 | 0.6120 | 0.7867 |
| height-channelized AE + plain AR (baseline) | 1,199,232 | 0.6895 | 0.8780 | 0.3355 | 0.7907 | 0.6043 | 0.8204 |
| baseline + decoder-only adaptation (class-weighted CE) | 1,199,232 | 0.6896 | 0.8439 | 0.3695 | 0.7663 | 0.6244 | 0.7833 |
| GeoTex AE + plain AR | 718,518 | 0.7119 | 0.8806 | 0.3496 | 0.8056 | 0.6342 | 0.8232 |
| GeoTex AE + relational memory | 925,494 | 0.7197 | 0.8857 | 0.3567 | 0.8094 | 0.6430 | 0.8289 |
| GeoTex AE + target-referenced residuals | 718,518 | 0.7239 | 0.8875 | 0.3688 | 0.8163 | 0.6475 | 0.8308 |
| GeoTex AE + memory + residuals | 925,494 | 0.7250 | 0.8886 | 0.3704 | 0.8176 | 0.6490 | 0.8319 |
| GeoTex full + decoder-only adaptation (class-weighted CE) | 925,494 | 0.6991 | 0.8505 | 0.3625 | 0.7761 | 0.6346 | 0.7863 |
| GeoTex full + decoder-only adaptation (plain CE) | 925,494 | 0.7285 | 0.8895 | 0.3765 | 0.8226 | 0.6520 | 0.8335 |
| ceiling: channelized AE reconstruction of the TRUE future | - | 0.9976 | 0.9997 | 0.9945 | 0.9972 | 0.9976 | 0.9996 |
| ceiling: GeoTex AE reconstruction of the TRUE future | - | 0.9999 | 1.0000 | 0.9999 | 1.0000 | 1.0000 | 1.0000 |

dynamic mIoU = mean IoU of car, truck, pedestrian.

## Paired differences, 95% CI by window bootstrap
| Comparison | A | B | diff | relative | CI |
|---|---|---|---|---|---|
| geo_full vs warp: miou (seeds -) | 0.6777 | 0.7250 | +0.0473 | +7.0% | +0.0433 .. +0.0514 |
| geo_full vs warp: iou (seeds -) | 0.8457 | 0.8886 | +0.0429 | +5.1% | +0.0394 .. +0.0466 |
| geo_full vs warp: dyn (seeds -) | 0.1626 | 0.3704 | +0.2077 | +127.7% | +0.2010 .. +0.2146 |
| geo_full_da vs chan_ar: miou (seeds [0, 1]) | 0.6895 | 0.6991 | +0.0095 | +1.4% | +0.0071 .. +0.0119 |
| geo_full_da vs chan_ar: iou (seeds [0, 1]) | 0.8780 | 0.8505 | -0.0275 | -3.1% | -0.0295 .. -0.0256 |
| geo_full_da vs chan_ar: dyn (seeds [0, 1]) | 0.3355 | 0.3625 | +0.0270 | +8.1% | +0.0222 .. +0.0319 |
| geo_full vs chan_ar: miou (seeds [0, 1]) | 0.6895 | 0.7250 | +0.0354 | +5.1% | +0.0336 .. +0.0374 |
| geo_full vs chan_ar: iou (seeds [0, 1]) | 0.8780 | 0.8886 | +0.0105 | +1.2% | +0.0095 .. +0.0116 |
| geo_full vs chan_ar: dyn (seeds [0, 1]) | 0.3355 | 0.3704 | +0.0349 | +10.4% | +0.0316 .. +0.0381 |
| geo_ar vs chan_ar: miou (seeds [0, 1]) | 0.6895 | 0.7119 | +0.0224 | +3.2% | +0.0208 .. +0.0242 |
| geo_ar vs chan_ar: iou (seeds [0, 1]) | 0.8780 | 0.8806 | +0.0026 | +0.3% | +0.0019 .. +0.0034 |
| geo_ar vs chan_ar: dyn (seeds [0, 1]) | 0.3355 | 0.3496 | +0.0141 | +4.2% | +0.0109 .. +0.0170 |
| geo_mem vs geo_ar: miou (seeds [0]) | 0.7114 | 0.7197 | +0.0083 | +1.2% | +0.0066 .. +0.0101 |
| geo_mem vs geo_ar: iou (seeds [0]) | 0.8801 | 0.8857 | +0.0056 | +0.6% | +0.0043 .. +0.0068 |
| geo_mem vs geo_ar: dyn (seeds [0]) | 0.3486 | 0.3567 | +0.0082 | +2.3% | +0.0058 .. +0.0103 |
| geo_full vs geo_res: miou (seeds [0]) | 0.7239 | 0.7236 | -0.0003 | -0.0% | -0.0010 .. +0.0005 |
| geo_full vs geo_res: iou (seeds [0]) | 0.8875 | 0.8879 | +0.0003 | +0.0% | -0.0001 .. +0.0007 |
| geo_full vs geo_res: dyn (seeds [0]) | 0.3688 | 0.3675 | -0.0014 | -0.4% | -0.0031 .. +0.0003 |
| geo_res vs geo_ar: miou (seeds [0]) | 0.7114 | 0.7239 | +0.0125 | +1.8% | +0.0110 .. +0.0140 |
| geo_res vs geo_ar: iou (seeds [0]) | 0.8801 | 0.8875 | +0.0074 | +0.8% | +0.0065 .. +0.0084 |
| geo_res vs geo_ar: dyn (seeds [0]) | 0.3486 | 0.3688 | +0.0203 | +5.8% | +0.0175 .. +0.0232 |
| geo_full vs geo_mem: miou (seeds [0]) | 0.7197 | 0.7236 | +0.0039 | +0.5% | +0.0024 .. +0.0055 |
| geo_full vs geo_mem: iou (seeds [0]) | 0.8857 | 0.8879 | +0.0022 | +0.2% | +0.0012 .. +0.0032 |
| geo_full vs geo_mem: dyn (seeds [0]) | 0.3567 | 0.3675 | +0.0107 | +3.0% | +0.0080 .. +0.0137 |
| geo_full_da vs geo_full: miou (seeds [0, 1]) | 0.7250 | 0.6991 | -0.0259 | -3.6% | -0.0285 .. -0.0234 |
| geo_full_da vs geo_full: iou (seeds [0, 1]) | 0.8886 | 0.8505 | -0.0380 | -4.3% | -0.0401 .. -0.0360 |
| geo_full_da vs geo_full: dyn (seeds [0, 1]) | 0.3704 | 0.3625 | -0.0079 | -2.1% | -0.0121 .. -0.0036 |
| geo_full_dauw vs geo_full: miou (seeds [0, 1]) | 0.7250 | 0.7285 | +0.0035 | +0.5% | +0.0030 .. +0.0041 |
| geo_full_dauw vs geo_full: iou (seeds [0, 1]) | 0.8886 | 0.8895 | +0.0009 | +0.1% | +0.0005 .. +0.0013 |
| geo_full_dauw vs geo_full: dyn (seeds [0, 1]) | 0.3704 | 0.3765 | +0.0061 | +1.7% | +0.0049 .. +0.0073 |
| geo_full_dauw vs chan_ar: miou (seeds [0, 1]) | 0.6895 | 0.7285 | +0.0390 | +5.6% | +0.0371 .. +0.0411 |
| geo_full_dauw vs chan_ar: iou (seeds [0, 1]) | 0.8780 | 0.8895 | +0.0114 | +1.3% | +0.0103 .. +0.0125 |
| geo_full_dauw vs chan_ar: dyn (seeds [0, 1]) | 0.3355 | 0.3765 | +0.0410 | +12.2% | +0.0377 .. +0.0443 |
| chan_ar_da vs chan_ar: miou (seeds [0, 1]) | 0.6895 | 0.6896 | +0.0001 | +0.0% | -0.0018 .. +0.0019 |
| chan_ar_da vs chan_ar: iou (seeds [0, 1]) | 0.8780 | 0.8439 | -0.0341 | -3.9% | -0.0358 .. -0.0326 |
| chan_ar_da vs chan_ar: dyn (seeds [0, 1]) | 0.3355 | 0.3695 | +0.0341 | +10.2% | +0.0302 .. +0.0377 |
| geo_full_da vs warp: miou (seeds -) | 0.6777 | 0.6991 | +0.0214 | +3.2% | +0.0180 .. +0.0245 |
| geo_full_da vs warp: iou (seeds -) | 0.8457 | 0.8505 | +0.0048 | +0.6% | +0.0009 .. +0.0091 |
| geo_full_da vs warp: dyn (seeds -) | 0.1626 | 0.3625 | +0.1998 | +122.9% | +0.1946 .. +0.2050 |
| chan_ar vs warp: miou (seeds -) | 0.6777 | 0.6895 | +0.0118 | +1.7% | +0.0077 .. +0.0160 |
| chan_ar vs warp: iou (seeds -) | 0.8457 | 0.8780 | +0.0323 | +3.8% | +0.0287 .. +0.0362 |
| chan_ar vs warp: dyn (seeds -) | 0.1626 | 0.3355 | +0.1728 | +106.3% | +0.1656 .. +0.1798 |

## Relative gain over the baseline (chan_ar) per horizon (0.5 ... 3.0 s)
* geo_full miou_h: +3.4%, +3.8%, +4.5%, +5.8%, +6.8%, +7.4%
* geo_full iou_h: +1.0%, +0.9%, +1.1%, +1.3%, +1.5%, +1.4%
* geo_full_da miou_h: -1.8%, -0.1%, +0.7%, +2.1%, +3.7%, +5.0%
* geo_full_da iou_h: -2.0%, -2.6%, -3.0%, -3.4%, -3.8%, -4.1%
* geo_full_dauw miou_h: +4.0%, +4.4%, +4.9%, +6.2%, +7.2%, +7.9%
* geo_full_dauw iou_h: +1.0%, +1.0%, +1.2%, +1.5%, +1.6%, +1.6%

## Per-class IoU (avg over horizons)
| Model | road | sidewalk | terrain | building | vegetation | car | truck | pedestrian | overhead |
|---|---|---|---|---|---|---|---|---|---|
| persist | 1.000 | 1.000 | 1.000 | 0.379 | 0.094 | 0.200 | 0.255 | 0.037 | 0.057 |
| warp | 1.000 | 1.000 | 1.000 | 0.842 | 0.856 | 0.162 | 0.261 | 0.065 | 0.914 |
| chan_ar | 1.000 | 1.000 | 1.000 | 0.844 | 0.588 | 0.412 | 0.571 | 0.024 | 0.768 |
| chan_ar_da | 1.000 | 1.000 | 1.000 | 0.830 | 0.563 | 0.440 | 0.562 | 0.106 | 0.704 |
| geo_ar | 1.000 | 1.000 | 1.000 | 0.849 | 0.734 | 0.444 | 0.572 | 0.033 | 0.775 |
| geo_mem | 1.000 | 1.000 | 1.000 | 0.856 | 0.754 | 0.455 | 0.580 | 0.035 | 0.797 |
| geo_res | 1.000 | 1.000 | 1.000 | 0.857 | 0.754 | 0.470 | 0.598 | 0.039 | 0.797 |
| geo_full | 1.000 | 1.000 | 1.000 | 0.859 | 0.756 | 0.475 | 0.599 | 0.037 | 0.799 |
| geo_full_da | 1.000 | 1.000 | 1.000 | 0.844 | 0.606 | 0.441 | 0.504 | 0.143 | 0.754 |
| geo_full_dauw | 1.000 | 1.000 | 1.000 | 0.862 | 0.760 | 0.471 | 0.607 | 0.051 | 0.805 |

## Per seed
| run | seed | mIoU | IoU | dynamic |
|---|---|---|---|---|
| chan_ar | 0 | 0.6887 | 0.8777 | 0.3346 |
| chan_ar | 1 | 0.6903 | 0.8784 | 0.3363 |
| geo_ar | 0 | 0.7114 | 0.8801 | 0.3486 |
| geo_ar | 1 | 0.7125 | 0.8811 | 0.3506 |
| geo_mem | 0 | 0.7197 | 0.8857 | 0.3567 |
| geo_res | 0 | 0.7239 | 0.8875 | 0.3688 |
| geo_full | 0 | 0.7236 | 0.8879 | 0.3675 |
| geo_full | 1 | 0.7264 | 0.8893 | 0.3733 |
| geo_full_da | 0 | 0.6970 | 0.8486 | 0.3601 |
| geo_full_da | 1 | 0.7012 | 0.8525 | 0.3649 |
| geo_full_dauw | 0 | 0.7268 | 0.8887 | 0.3725 |
| geo_full_dauw | 1 | 0.7302 | 0.8902 | 0.3805 |
| chan_ar_da | 0 | 0.6915 | 0.8454 | 0.3724 |
| chan_ar_da | 1 | 0.6878 | 0.8424 | 0.3668 |
