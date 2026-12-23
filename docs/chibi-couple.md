# Chibi couple (150 mm, INDX), a first-anniversary gift

A woman in a black and gold saree and a man in a gray suit on a round base, from Meshy project `e293170d`.
v6 is awaiting the user's review (2026-12-23). It has not been printed.

## File to print from

`jobs/chibi-couple-150mm-indx-v6/`: 11h 18m, 182.0 g, 1,790 tool changes, without supports (none are set up yet).

`jobs/` is not in git. On this Mac:
- The v5 3MF is the user's own save, with their lash and brow touch-ups. A copy is in its `manual/` folder.
- v6 is that save plus the lettering. **Start any later version from the user's newest save**, not from the scripts'
  own output (`jobs/_couple/p6.3mf`), which lacks their paint.

Slots (`jobs/_couple/indx-couple.yaml`, a proposal, not a record of what is loaded): T1 Black, T2 White,
T3 Wood Brown (irises), T4 Sunlu Gold/Tan, T5 Overture Red, T6 Overture Gray (suit and base), T7 Matte Pastel Peach (skin).

## How it got there

| Version | Change |
|---|---|
| v1, v2 | Colors from the texture, eyes and mouths redrawn, brocade simplified to solid gold shapes. The user kept the suit gray |
| v3 | Belt buckle edge restored after `snap-seams` moved it to the wrong groove |
| v4 | Ragged seams and lower eyelids that the user marked in v3 |
| v5 | The paint judge's findings on v4, then the user's hand touch-ups |
| v6 | Raised lettering on the base: names and a heart on the front wall, "First Anniversary" on top |

## What we learned
The methods are in the `enhance-paint-details` skill.
- **Ragged seams where two parts touch come from the mesh.** Meshy leaves a rough strip 0.2 to 0.5 mm wide along the
  crease, and `smooth-edges` skips edges over 35 degrees, so the color alternates tooth by tooth there.
- **Run the `paint-judge` agent before handing a job over.** v3 went out without it, and the user found six defects.
  The judge then found 17 serious ones in v3 and six in v4, some of them caused by the v4 fixes.
- **Check the checker.** The audit renderer decoded sub-triangle paint wrongly and drew teeth that were not in the file.
  It now shares its decoder with the encoder (`indx/subpaint.py`), and a test compares the two.

## Scripts (`jobs/_couple/`, local only)
- `seamfix.py IN.3mf OUT.3mf`: contact seams, eyelids and the listed patches.
- `lettering.py USER_SAVE.3mf OUT.3mf [rounded|script]`: the base lettering. The text is set in `design()`. Method in
  [WORKFLOW.md](WORKFLOW.md), "Raised lettering on a base".
