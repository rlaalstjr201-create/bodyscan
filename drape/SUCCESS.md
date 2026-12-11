# Step 1 success criteria (product URL + size -> inventory item), set 2026-12-11 before checking

A product counts as done only when ALL hold. A failure is fixed in the pipeline, never by loosening a number here.

1. Points: every point the build uses is within 0.5 cm of a hand-checked truth (truth itself passes test_truth_points).
2. Shape vs the flat photo (flat_compare_top overlay, same scale): neck opening width and depth, shoulder width,
   hem width, sleeve length and cuff width each within 1.0 cm of the photo.
3. Build: report status ok, seam gap <= 1.5 cm, viewer written, inventory entry ok.
4. Tests: test_inside_triangles, test_product_build, test_truth_points, test_loop_subdivide all PASS.
5. Not one garment: a second product of another kind (tee or pants) passes 1-4 with no code written for it.

## Result 2026-12-11 (hybrid: DeepFashion2 + rib texture + Claude-read tiles)
| | m7779210 knit (FREE) | m6238769 tee (M), second kind, no code written for the garment itself |
|---|---|---|
| 1 points within 0.5 cm of truth | PASS (truth corrected: 5 points were wrong; Claude 0-0.46 cm) | not checked: no truth file for the tee yet |
| 2 shape vs flat photo within 1 cm | neck 17.2/16.4, sleeve 47.7, cuff 9.2: PASS. Shoulder 44.7 vs 53, hem 39.6 vs 46: FAIL | sleeve 22.9: PASS. Shoulder 44.1 vs 48, hem 38.4 vs 49.5, cuff 11.1 vs 17.5: FAIL |
| 3 build ok, gap <= 1.5, viewer, inventory | PASS (gap 0.7) | PASS (gap 0.8) |
| 4 tests | PASS | PASS |

Criterion 2 widths fail on both products in the same direction (photo 14-37 % narrower than the chart, lengths agree,
no aspect squash: front/back/brand photos share one aspect). The photos cannot be the source of widths; the chart is
(the pipeline uses it). Criterion 2 as written is not met; whether it should compare widths to the chart is the user's
call, not changed here.
