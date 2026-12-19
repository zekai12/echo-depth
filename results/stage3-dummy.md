# Stage 3: no-audio dummy on BV2 test (measured on Kaggle, 2026-12-16)

Scoring copied from the authors' code: depth clipped to 30 m, resized to 256 x 256, pixels with true depth 0 skipped, metrics per image then averaged over 584 test images.

| model | RMSE (m) | REL | log10 | d1 | d2 | d3 |
|---|---|---|---|---|---|---|
| dummy: mean training map (ours) | 2.418 | 2.671 | 0.255 | 0.359 | 0.540 | 0.663 |
| dummy: median training map (ours) | 2.480 | 1.659 | 0.240 | 0.380 | 0.557 | 0.692 |
| paper U-Net, audio only (published, not yet reproduced) | 2.676 | 0.432 | 0.160 | 0.497 | 0.717 | 0.835 |

Findings
* The dummy has LOWER RMSE than the published audio model. RMSE rewards safe middle guesses, which is exactly what an average map is.
* On every relative metric (REL, log10, d1 to d3) the published model is clearly better than the dummy.
* REL of the dummy is very large. Likely cause (assumption): resizing blends zero pixels into their neighbours, creating tiny but nonzero true depths at hole edges, and REL divides by those.
* The published numbers may have used a different resize setting, so the true gap is only known after Stage 4 reproduces the model with this exact scoring.
* Warnings during the run: some pixels have no valid reading in any training image; they were filled with the overall average.

Consequence: the plan's Stage 4 test "RMSE at least 10% lower than the dummy" would fail even for the published model. Proposed replacement: judge "audio helps" mainly on d1 and REL against the median dummy, and report RMSE alongside.
