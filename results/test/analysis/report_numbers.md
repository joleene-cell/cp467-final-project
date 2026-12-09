# Report numbers (test split)

Frames: 480, videos: 102. Correct = IoU >= 0.9. CIs: 95%, bootstrap over videos.

## Main table
| index | frames | detection_rate | correct_rate (IoU>=0.9) | mean_IoU (misses=0) | mean_IoU (detected only) | corner_err_px (detected) | median_corner_err_px | runtime_ms (mean) |
|---|---|---|---|---|---|---|---|---|
| contour | 480 | 0.494 [0.409, 0.575] | 0.479 [0.393, 0.561] | 0.476 [0.392, 0.556] | 0.965 [0.948, 0.977] | 7.55 [3.45, 13.60] | 1.49 | 1.1 |
| hough | 480 | 0.829 [0.783, 0.874] | 0.471 [0.388, 0.551] | 0.609 [0.540, 0.674] | 0.735 [0.676, 0.786] | 54.68 [41.64, 70.11] | 2.22 | 51.5 |

## Draft sentences
- contour detected a document in 49.4% of frames and localized it correctly (IoU >= 0.9) in 47.9% (95% CI 39.3-56.1%). On detected frames, mean IoU was 0.965 and mean corner error 7.55 px. Mean runtime was 1.1 ms per frame.
- contour: best background background03 (98% correct), worst background04 (0%); best document type tax (60%), worst paper (42%).
- contour failures: 243 no-detection, 7 wrong-quadrilateral. Most common tags: low contrast (48% of failures), cluttered bg (34% of failures), blurry (18% of failures).
- hough detected a document in 82.9% of frames and localized it correctly (IoU >= 0.9) in 47.1% (95% CI 38.8-55.1%). On detected frames, mean IoU was 0.735 and mean corner error 54.68 px. Mean runtime was 51.5 ms per frame.
- hough: best background background03 (83% correct), worst background04 (0%); best document type letter (58%), worst tax (15%).
- hough failures: 82 no-detection, 172 wrong-quadrilateral. Most common tags: low contrast (47% of failures), cluttered bg (39% of failures), strong tilt (17% of failures).
- The methods differ on 94 frames (contour only: 49, hough only: 45). Correct rate difference (contour minus hough): +0.8 points (95% CI -5.8 to +7.7), so the difference is not clearly distinguishable from zero.

## By background
| background | contour: n | contour: correct | contour: detected | contour: mean_IoU | hough: n | hough: correct | hough: detected | hough: mean_IoU |
|---|---|---|---|---|---|---|---|---|
| background01 | 115 | 0.278 | 0.296 | 0.283 | 115 | 0.461 | 0.93 | 0.707 |
| background02 | 113 | 0.717 | 0.717 | 0.698 | 113 | 0.646 | 0.92 | 0.797 |
| background03 | 120 | 0.975 | 0.975 | 0.962 | 120 | 0.833 | 0.967 | 0.903 |
| background04 | 72 | 0.0 | 0.042 | 0.023 | 72 | 0.0 | 0.528 | 0.139 |
| background05 | 60 | 0.0 | 0.033 | 0.003 | 60 | 0.0 | 0.55 | 0.046 |

## By document type
| doctype | contour: n | contour: correct | contour: detected | contour: mean_IoU | hough: n | hough: correct | hough: detected | hough: mean_IoU |
|---|---|---|---|---|---|---|---|---|
| datasheet | 88 | 0.432 | 0.443 | 0.429 | 88 | 0.523 | 0.875 | 0.691 |
| letter | 83 | 0.518 | 0.542 | 0.515 | 83 | 0.578 | 0.819 | 0.655 |
| magazine | 84 | 0.452 | 0.452 | 0.445 | 84 | 0.512 | 0.869 | 0.644 |
| paper | 72 | 0.417 | 0.417 | 0.409 | 72 | 0.542 | 0.861 | 0.616 |
| patent | 75 | 0.453 | 0.467 | 0.445 | 75 | 0.507 | 0.747 | 0.556 |
| tax | 78 | 0.603 | 0.641 | 0.616 | 78 | 0.154 | 0.795 | 0.477 |