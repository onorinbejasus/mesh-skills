# Worked Example: `roar-200mm` Mouth & Brows

Reference log for `edits/roar-200mm.yaml` and `parts/roar-200mm.yaml`:

- **Brows:** `reclassify` yellow vs skin, bias 18.
- **Mouth pouch:** unified red automatically by the enclosed pass. One enclosure-based edit (`enclosed: 0.35`) fixes the throat rim, and a box limited to `enclosed: 0.45` fixes the tongue highlights.
- **Round 2 (views from above and below):** lip fronts painted as teeth (`open: 0.9` white -> skin), and roof, floor, and wall patches by `toward` the cavity's middle.
- **Round 3 (floor):** the front of a mouth floor slopes up toward the lips, so it faces forward-up and `toward` the middle misses it. Use `normal: {dir: [0,0,1], min: 0.3}` behind the teeth line; the teeth face forward and drop out on their own.
- **Round 4 (front view):** the round-2 lip rule had notched the teeth. Replaced by named texture patches; the two lip rules were deleted from the edits file.
- **Round 5 (user's annotated screenshot):** patch edges were ragged and red bled past the lips, and the bottom white band was lip, not teeth. `parts/roar-200mm.yaml` now defines the mouth from geometry (contour rim, `not` for lips, band + flat cut for the upper teeth). Edges are crisp.
- **Round 6 (side view):** the lower band was on the floor shelf and cheek walls, while the real teeth front (forward-facing strip behind the lower lip) was skin. The lower teeth are now that strip plus its biting edge (box + `normal`), and the shelf is floor.
- **Round 7 (3/4 view):** white spilled onto the lower lip corners past the teeth. The new check pass flagged both corners (0.23 and 0.22 mm²). Fix: the lower teeth are bounded by the lip crease (a concave fold): `band.barrier_deg: 25` stops the band at the lip line, and `crease_extent` ends the row where the crease ends. `crease_extent` counts only crease chains of at least 0.2 mm, so stray folds don't stretch it. Checks now PASS.
- **Round 8 (3/4 views):** skin wedges inside all four mouth corners. Corners open sideways, so their inner walls (openness 0.5–0.9) fell on the lip side of the 0.5 rim. Wrote failing corner checks first (1.78 / 1.73 mm²), then added corner parts: inside a box per corner, skin below a smoothed openness of 0.8 becomes red. Lessons:
  - **Make checks and parts agree on a boundary.** A corner rule at 0.85 against a lip check at 0.8 failed until both used one definition. The lip front is >= 0.9 open, so that's the lip check's line.
  - **Don't threshold raw openness for an edge.** It zigzags into compact spiky patches on folded surfaces, which a majority vote can't remove. Threshold a heavily smoothed field (`contour: {smooth: 40}`) instead.
  - Reproduce the user's camera angle (custom az/el shots) to turn their circled spots into coordinates.
- **Round 9:** the 0.8 corner line put red on the lip's inner roll. Measured the lip roll at openness ~0.65 on the side walls and lower corners and split the corner parts at z 179 (upper 0.8, side/lower 0.62). **Parts draw on smoothed openness and checks test raw openness, so leave a tolerance band** (red flagged at raw >= 0.7, skin at raw < 0.55), or the two fight over faces near the line.

Compare the orbit sheets in `jobs/example-roar-200mm-enhanced/inspect/`.
