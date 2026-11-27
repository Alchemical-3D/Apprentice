# PM-200 Precision Pneumatic Manifold — Fabrication & Print Settings

> **Revision**: `v2.4` | **Scope**: FDM Polymer Structural Parts (`PRT-01` through `PRT-04`)
> **Purpose**: Clean-room benchmark reference document for material, slicing, and thermal constraints (`OV02`, `OV04`).

## 1. Recommended Structural Materials

All load-bearing and pressurized chamber parts of the PM-200 manifold operate inside a heated enclosure reaching **60 C – 85 C** ambient with localized radiative peaks up to **105 C** near the nozzle bulkhead.

| Polymer Class | Status | Heat Deflection Temp (HDT @ 0.45 MPa) | Notes & Failure Risk |
| --- | --- | --- | --- |
| **ABS / ASA** | **Recommended (Primary)** | 95 C – 102 C | Required baseline for all structural manifold components (`PRT-01`..`PRT-04`). High creep resistance and dimensional stability. |
| **PC-ABS / PC-CF** | Approved (Heavy Duty) | 115 C – 130 C | Suitable for continuous >75 C chambers; requires hardened steel nozzle and 110 C bed. |
| **PETG** | **Not Permitted** | 68 C – 72 C | Suffers rapid thermal creep above 65 C; causes **warped parts**, lost O-ring gland compression, and fastener boss loosening. |
| **PLA / PLA+** | **Strictly Prohibited** | 52 C – 58 C | Softens below normal chamber operating temperature; guaranteed catastrophic deformation and warped parts during first heat-soak. |

## 2. Mandatory Slicing Parameters (ABS / ASA)

Follow these exact structural minimums so heat-set insert bosses and pressurized sealing glands survive repeated thermal cycles without delamination:

| Parameter | Required Setting | Rationale |
| --- | --- | --- |
| **Layer Height** | `0.20 mm` (strict) | Matches CAD gland step increments and heat-set boss geometry |
| **Extrusion Width** | `0.40 mm – 0.45 mm` (0.4 mm nozzle) | Ensures solid perimeter bonding across thin duct walls |
| **Wall Perimeters** | **4 (minimum)** | Provides >= 1.6 mm radial meat around M3x5x4mm brass heat-set inserts |
| **Top / Bottom Solid Layers** | `5 top / 5 bottom` (>= 1.0 mm) | Seals pressurized plenum roof and floor against cross-layer porosity |
| **Minimum Infill Percentage** | **40%** (Gyroid, Grid, or Cubic) | Prevents boss buckling under 1.0–1.2 Nm clamping loads |
| **Part Cooling Fan** | `0% – 20%` (max 30% on bridges) | Preserves inter-layer weld strength in ABS/ASA; excessive airflow causes layer splitting |
| **Chamber Temperature** | `45 C – 60 C` passive or active | Eliminates corner curling and mating flange warp on `PRT-01` / `PRT-02` |
| **Shrinkage Compensation** | `100.4% – 100.6%` X/Y (calibrate per spool) | Maintains `9.0 mm` O-ring gland diameter within `+/- 0.08 mm` |

## 3. Post-Print Inspection & Dimensional Acceptance

1. **Flatness Check**: Place `PRT-01` and `PRT-02` mating flanges on a granite surface plate or float glass. Any corner gap exceeding `0.10 mm` (feeler gauge) is a reject; warped flanges cannot compress `SEL-03` evenly and will leak under pressure.
2. **Gland Inspection**: Verify the **9x2mm O-ring** counterbores are free of z-seam blobs, stringing, or elephant-foot lipping. Deburr gently with a rotary chamfer tool—never gouge the sealing floor.
3. **Boss Bore Diameter**: Pre-insertion holes for **M3x5x4mm** inserts must measure `4.60 – 4.75 mm`. Undersized bores displace excess molten polymer into thread reliefs and crack outer walls.
4. **Annealing Warning**: Do not oven-anneal ABS/ASA parts after installing brass inserts; differential thermal expansion loosens knurl grip.
