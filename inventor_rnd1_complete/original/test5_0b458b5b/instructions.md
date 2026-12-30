# test5_0b458b5b: static check in Inventor

Face numbers are those in `faces.png`. Coordinates are the part's own (mm).

## 1. Part
Open `part.step` (units mm).

## 2. Material (make a custom one; do not use Inventor's library values)
| Property | Value |
|---|---|
| Name | stainless_304 |
| Young's modulus | 193 GPa |
| Poisson ratio | 0.29 |
| Density | 8000 kg/m^3 |
| Yield strength | 207 MPa |

## 3. Study
Environments > Stress Analysis > Create Study > Static, single point.

## 4. Constraint: fixed in X, Y, Z
| Face | Type | Center (x, y, z) mm | Size (x, y, z) mm | Area mm2 |
|---|---|---|---|---|
| 17 | Cylinder | [13.0, 20.0, 26.0] | [6.0, 6.0, 52.0] | 980.2 |
| 18 | Cylinder | [13.0, 115.0, 2.0] | [6.0, 6.0, 4.0] | 75.4 |

## 5. Load: force by vector components, total over these faces
Fx = 0 N, Fy = -760 N, Fz = 0 N
| Face | Type | Center (x, y, z) mm | Size (x, y, z) mm | Area mm2 |
|---|---|---|---|---|
| 7 | Plane | [13.0, 34.0, 42.0] | [26.0, 0.0, 76.0] | 1976.0 |

## 6. Solve
Mesh and simulate. Halve the element size and solve again until the maximum displacement changes by less than 5%.

## 7. Record
Stress next to a held face grows with mesh refinement, so read the largest von Mises stress farther than
4.5 mm from the constrained faces (use probes). Inventor's own minimum safety factor includes those spikes.

| Quantity | Pipeline | Inventor | Difference % | Pass within |
|---|---|---|---|---|
| Mass (g) | 346.8 | 346.5 | -0.086% | 2% |
| Max displacement (mm) | 0.004124 | 0.004219 | | 10% |
| Max von Mises beyond 4.5 mm (MPa) | 15.49 | 9.15 | -40.92% | 20% |
| Safety factor from that stress | 13.36 | 22.62  | 69.31% | |
