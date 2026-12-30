# test1_bdca5cb8: static check in Inventor

Face numbers are those in `faces.png`. Coordinates are the part's own (mm).

## 1. Part
Open `part.step` (units mm).

## 2. Material (make a custom one; do not use Inventor's library values)
| Property | Value |
|---|---|
| Name | aluminum_6061 |
| Young's modulus | 68.9 GPa |
| Poisson ratio | 0.33 |
| Density | 2700 kg/m^3 |
| Yield strength | 276 MPa |

## 3. Study
Environments > Stress Analysis > Create Study > Static, single point.

## 4. Constraint: fixed in X, Y, Z
| Face | Type | Center (x, y, z) mm | Size (x, y, z) mm | Area mm2 |
|---|---|---|---|---|
| 11 | Cylinder | [16.0, 2.0, 24.0] | [6.5, 4.0, 6.5] | 81.7 |
| 12 | Cylinder | [16.0, 69.9, 141.0] | [6.5, 145.0, 6.5] | 1296.7 |

## 5. Load: force by vector components, total over these faces
Fx = 0 N, Fy = 0 N, Fz = -480 N
| Face | Type | Center (x, y, z) mm | Size (x, y, z) mm | Area mm2 |
|---|---|---|---|---|
| 7 | Plane | [16.0, 74.5, 152.0] | [32.0, 141.0, 0.0] | 4512.0 |

## 6. Solve
Mesh and simulate. Halve the element size and solve again until the maximum displacement changes by less than 5%.

## 7. Record
Stress next to a held face grows with mesh refinement, so read the largest von Mises stress farther than
4.875 mm from the constrained faces (use probes). Inventor's own minimum safety factor includes those spikes.

| Quantity | Pipeline | Inventor | Difference % | Pass within |
|---|---|---|---|---|
| Mass (g) | 141.5 | 141.5 | 0% | 2% |
| Max displacement (mm) | 0.00198 | 0.00190 | -0.04 | 10% |
| Max von Mises beyond 4.875 mm (MPa) | 3.225 | 3.228 | -0.09% | 20% |
| Safety factor from that stress | 85.57 | 85.20 | -0.43% | |
