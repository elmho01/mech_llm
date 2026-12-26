210GP# test3_a10b7478: static check in Inventor

Face numbers are those in `faces.png`. Coordinates are the part's own (mm).

## 1. Part
Open `part.step` (units mm).

## 2. Material (make a custom one; do not use Inventor's library values)
| Property | Value |
|---|---|
| Name | steel_generic |
| Young's modulus | 210 GPa |
| Poisson ratio | 0.3 |
| Density | 7850 kg/m^3 |
| Yield strength | 250 MPa |

## 3. Study
Environments > Stress Analysis > Create Study > Static, single point.

## 4. Constraint: fixed in X, Y, Z
| Face | Type | Center (x, y, z) mm | Size (x, y, z) mm | Area mm2 |
|---|---|---|---|---|
| 1 | Plane | [0.0, 30.0, 6.0] | [0.0, 60.0, 12.0] | 720.0 |

## 5. Load: force by vector components, total over these faces
Fx = 3384.45 N, Fy = 0 N, Fz = 0 N
| Face | Type | Center (x, y, z) mm | Size (x, y, z) mm | Area mm2 |
|---|---|---|---|---|
| 11 | Cylinder | [80.0, 30.0, 6.0] | [20.0, 20.0, 12.0] | 754.0 |

## 6. Solve
Mesh and simulate. Halve the element size and solve again until the maximum displacement changes by less than 5%.

## 7. Record
Stress next to a held face grows with mesh refinement, so read the largest von Mises stress farther than
3 mm from the constrained faces (use probes). Inventor's own minimum safety factor includes those spikes.

| Quantity | Pipeline | Inventor | Difference % | Pass within |
|---|---|---|---|---|
| Mass (g) | 319.5 | 319.3 | -0.06% | 2% |
| Max displacement (mm) | 0.005423 | 5.459e^-04 | -90% | 10% |
| Max von Mises beyond 3 mm (MPa) | 22.78 | 9.908 | -56.51% | 20% |
| Safety factor from that stress | 10.97 | 25.23 | 130% | |
