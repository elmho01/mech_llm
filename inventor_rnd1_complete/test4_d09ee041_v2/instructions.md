# test4_d09ee041_v2: static check in Inventor

Face numbers are those in `faces.png`. Coordinates are the part's own (mm).

## 1. Part
Open `part.step` (units mm).

## 2. Material (make a custom one; do not use Inventor's library values)
| Property | Value |
|---|---|
| Name | wood_pine |
| Young's modulus | 8.5 GPa |
| Poisson ratio | 0.33 |
| Density | 390 kg/m^3 |
| Yield strength | 33.1 MPa |

## 3. Study
Environments > Stress Analysis > Create Study > Static, single point.

## 4. Constraint: fixed in X, Y, Z
| Face | Type | Center (x, y, z) mm | Size (x, y, z) mm | Area mm2 |
|---|---|---|---|---|
| 26 | Plane | [165.0, 115.0, 0.0] | [330.0, 230.0, 0.0] | 22704.0 |

## 5. Load: force by vector components, total over these faces
Fx = 0 N, Fy = 0 N, Fz = -1050 N
| Face | Type | Center (x, y, z) mm | Size (x, y, z) mm | Area mm2 |
|---|---|---|---|---|
| 24 | Plane | [165.0, 115.0, 190.0] | [330.0, 230.0, 0.0] | 75900.0 |

## 6. Solve
Mesh and simulate. Halve the element size and solve again until the maximum displacement changes by less than 5%.

## 7. Record
Stress next to a held face grows with mesh refinement, so read the largest von Mises stress farther than
3 mm from the constrained faces (use probes). Inventor's own minimum safety factor includes those spikes.

| Quantity | Pipeline | Inventor | Difference % | Pass within |
|---|---|---|---|---|
| Mass (g) | 1304.0 | 1304.1 | 0.0076% | 2% |
| Max displacement (mm) | 0.05732 | 0.05719 | -0.22% | 10% |
| Max von Mises beyond 3 mm (MPa) | 3.695 | 4.463 | 20.78%  | 20% |
| Safety factor from that stress | 8.96 | 7.416 | -17.23% | |
