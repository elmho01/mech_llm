# test2_1cb9c589: static check in Inventor

Face numbers are those in `faces.png`. Coordinates are the part's own (mm).

## 1. Part
Open `part.step` (units mm).

## 2. Material (make a custom one; do not use Inventor's library values)
| Property | Value |
|---|---|
| Name | wood_maple |
| Young's modulus | 12.6 GPa |
| Poisson ratio | 0.42 |
| Density | 710 kg/m^3 |
| Yield strength | 54 MPa |

## 3. Study
Environments > Stress Analysis > Create Study > Static, single point.

## 4. Constraint: fixed in X, Y, Z
| Face | Type | Center (x, y, z) mm | Size (x, y, z) mm | Area mm2 |
|---|---|---|---|---|
| 12 | Plane | [190.0, 110.0, 0.0] | [380.0, 220.0, 0.0] | 19600.0 |

## 5. Load: force by vector components, total over these faces
Fx = 0 N, Fy = 0 N, Fz = -620 N
| Face | Type | Center (x, y, z) mm | Size (x, y, z) mm | Area mm2 |
|---|---|---|---|---|
| 10 | Plane | [190.0, 110.0, 120.0] | [380.0, 220.0, 0.0] | 83600.0 |

## 6. Solve
Mesh and simulate. Halve the element size and solve again until the maximum displacement changes by less than 5%.

## 7. Record
Stress next to a held face grows with mesh refinement, so read the largest von Mises stress farther than
3 mm from the constrained faces (use probes). Inventor's own minimum safety factor includes those spikes.

| Quantity | Pipeline | Inventor | Difference % | Pass within |
|---|---|---|---|---|
| Mass (g) | 1272.3 | 1272.3 | 0% | 2% |
| Max displacement (mm) | 0.0664 | 0.0664 | 0% | 10% |
| Max von Mises beyond 3 mm (MPa) | 1.51 | 1.56 | 3.31% | 20% |
| Safety factor from that stress | 35.77 | 34.57 | -3.35% | |
