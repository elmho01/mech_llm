# Inventor setup: matched mesh (all five parts)

Use this instead of section 6 of each `instructions.md`. Materials, fixed faces and load faces are unchanged.

## Per part

| Part | Folder | Local mesh size (mm) | Target nodes | Target elements | Load, vector components (lbf) | Skip stress within (mm) of fixed faces |
|---|---|---|---|---|---|---|
| 1 | test1_bdca5cb8 | 1.475 | 153,206 | 88,445 | Fz = -107.908 (face 7) | 4.875 |
| 2 | test2_1cb9c589 | 5.000 | 144,644 | 82,016 | Fz = -139.382 (face 10) | 3 |
| 3 | test3_a10b7478 | 6.000 | 3,220 | 1,610 | Fx = +760.855 (face 11) | 3 |
| 4 | test4_d09ee041_v2 | 5.581 | 167,901 | 103,304 | Fz = -236.049 (face 24) | 3 |
| 5 | test5_0b458b5b | 1.311 | 158,187 | 103,072 | Fy = -170.855 (face 7) | 4.5 |

Components not listed are 0. Face numbers are those in each `faces.png`.

## Steps (same for every part)

1. Open `part/part.ipt` and enter Environments > Stress Analysis.
2. Edit the force. Click `>>`, tick **Use Vector Components**, and enter the value above.
3. Mesh Settings: set Minimum Element Size to 0.25 and keep Create Curved Mesh Elements ticked.
4. Local Mesh Control: select all faces and type the size with its unit, for example `6 mm`.
5. Convergence Settings: set Maximum Number of h Refinements to 0.
6. Update the mesh, then check the node and element counts in Mesh Settings or the simulation log.
7. If the count is far from the target, raise Average Element Size (if too many) or lower it (if too few). Do this **before** looking at any results.
8. Simulate.

## Record

- Node and element count
- Mass
- Maximum displacement
- Largest von Mises stress outside the skip distance (probe it)
- Safety factor = yield strength / that stress

The counts will not match exactly, because the two meshers refine curved faces differently. Once a mesh is set, keep the result whatever it shows.
