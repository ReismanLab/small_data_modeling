# Vendored schematics

Two of the schematics in this folder are not ours. They come from
**DescriPyTor** (Milo group, Ben-Gurion University; Copyright (c) 2026 Eden
Specktor), MIT licence, and are reproduced here under it.

- Source: https://github.com/Milo-group/DescriPyTor
- Commit: `6c4e8c594328b84aa98f83378474477e5b979d0d` (2026-10-26)
- Path: `M2_data_extractor/feature_explorer/goldens/`
- Licence: MIT (https://github.com/Milo-group/DescriPyTor/blob/main/LICENSE)

| file here | file there |
|---|---|
| `sterimol.descripytor.svg` | `Cu-PyOx 041_theta_construction_on_1_3.svg` |
| `atomic_charge.descripytor.svg` | `p-OTf_CM5_charge_map.svg` |

Copied byte-for-byte, not edited, so they can be diffed against the source.

**They illustrate the quantity, not our numbers.** Both were drawn on
DescriPyTor's own example structures with its own level of theory - the charge
map is CM5, where our charge descriptors are NPA/NBO - so the caption served
with each says what it is a picture *of*. They are shown through
`GET /api/schematics/{name}` inside an `<img>`, which cannot execute script, so
a third-party SVG stays inert even though these two carry none.

Every other file in this folder is ours.
