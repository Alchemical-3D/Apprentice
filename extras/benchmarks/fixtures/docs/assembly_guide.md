# PM-200 Precision Pneumatic Manifold — Assembly, Torque & Leak-Check Guide

> **Revision**: `v2.4` | **Applies To**: PM-200 Core Manifold, Plenum Cover, Sensor Carrier & Pneumatic Loop
> **Purpose**: Clean-room benchmark reference document for procedural failure modes, safety checks, and conceptual extraction (`OV04`, `EXT05`).

## 1. Pre-Assembly Safety & Material Verification

Before installing a single fastener, complete every pre-flight check below. Skipping material or electrical checks is the single largest source of field failures in closed-chamber assemblies.

1. **Polymer Verification Check**: Confirm every printed housing (`PRT-01` through `PRT-04`) was fabricated in **ABS or ASA** (or approved PC-ABS) using at least **4 wall perimeters** and **40% infill**. Never assemble a manifold printed in **PLA or PETG**; under a 60 C–85 C chamber heat-soak, PLA and PETG soften, creep under bolt preload, and produce **warped parts** that unseat both the perimeter face gasket and radial O-rings.
2. **Electrical Isolation Check**: Verify the 24 V DC supply rail is completely de-energized and locked out before routing `ELC-01` (4010 radial blowers), `ELC-02` (3010 axial fan), or `ELC-03` (100k NTC thermistor). Inspect harness insulation for nicks along the spine raceway.
3. **Chemical Compatibility Safety Check**: Clear the workbench of all **liquid anaerobic threadlocker (Loctite 242, Loctite 243, Loctite 271)**, cyanoacrylate superglue, and acetone solvents. Anaerobic methacrylate threadlockers chemically attack amorphous styrenic polymers (ABS and ASA), triggering rapid environmental stress cracking around threaded bosses and flanges—even tiny smears migrating down an M3 bolt shank will split a plastic boss overnight. All M3 screws threading into brass inserts inside plastic housings MUST be installed **clean and dry** (or paired strictly with mechanical Nord-Lock / split-lock washers where vibration retention is required).
4. **FOD (Foreign Object Debris) Inspection**: Blow clean dry air through every internal plenum airway and pressure tap port on `PRT-01`. Stranded print filaments or brass shavings trapped inside the gallery can lodge under an O-ring lip or jam the radial blower impeller.

## 2. Installing M3x5x4mm Brass Heat-Set Inserts

1. Set the temperature-controlled soldering iron to **235 C** for ABS (or **245 C** for ASA) fitted with a dedicated M3 conical insertion tip.
2. Position `PRT-01` flat on a rigid heat-resistant press platen. Place one **M3x5x4mm** brass insert squarely onto the counterbored entry lip of each of the 16 bosses.
3. Apply gentle, strictly axial downward pressure—let thermal conduction melt the bore wall rather than forcing the insert mechanically. Stop as soon as the top face sits flush (`0.00 to -0.10 mm` recessed below the mating flange).
4. Hold the part motionless for **15 seconds** so the displaced polymer resolidifies cleanly into the opposing knurl bands.
5. **Safety Check — Raised Volcano Lip**: Inspect every mating flange with a steel straightedge. If molten polymer extruded upward into a raised ridge ("volcano lip") around an insert, shave it flat with a sharp flush razor blade. A raised lip acts as a standoff that prevents `PRT-02` from seating flush, opening a micro-gap that causes immediate **air leaks**.
6. **Thermal Cool-Down Gate**: Allow all 16 inserts to cool to ambient room temperature (`< 30 C`) before threading any test screw. Threading into warm plastic pulls the insert out of alignment or strips the knurl lock.

## 3. Preparing & Seating the 9x2mm O-Rings and Face Gasket

Pneumatic integrity across the PM-200 manifold depends entirely on undistorted elastomer compression. Most pressure-loss failures trace back to rushed seal seating rather than defective seals.

1. **Visual & Tactile Elastomer Inspection**: Roll each **9x2mm O-ring** (`SEL-01`, FKM/Viton 75A) between clean gloved fingers under bright raking light. Reject any seal exhibiting mold flash across the inner/outer diameter, nicks, flat spots, or ozone crazing.
2. **Approved Lubrication**: Coat each `9x2mm O-ring` and `14x1.5mm` cap O-ring with a razor-thin translucent sheen of pure **PFPE or silicone grease**. Wipe off excess globs; pooled grease traps particulate debris and can migrate onto the MEMS differential pressure sensor diaphragm (`ELC-04`). Never use petroleum-based mineral oil on silicone (`SEL-02`).
3. **Seating Inside the Gland**: Press each `9x2mm O-ring` straight into its counterbored gland seat on `PRT-01` using a non-marring nylon spudger—never a metal screwdriver or tweezers, which nick the elastomer and create leak paths. Verify the ring rests uniformly flat at the bottom of the groove with **zero twist** and **zero protrusion** over the chamfer edge.
4. **Face Gasket Alignment**: Lay the `0.8 mm` fluorosilicone perimeter gasket (`SEL-03`) over the four alignment dowels on the lower diffuser flange. Confirm no bolt hole overlaps or folds the gasket web.
5. **Anti-Pinch Assembly Check**: When lowering the upper plenum cover (`PRT-02`) and pneumatic bulkhead onto `PRT-01`, lower vertically without sliding sideways. Lateral shearing rolls an unseated O-ring partially out of its gland groove; once clamped, a **pinched seal** is permanently notched and produces persistent **air leaks** even after retorquing.

## 4. Fastener Torque Sequence & Structural Cracking Prevention

Polymer-housed brass inserts provide strong pull-out resistance only when clamping loads stay inside the elastic window of the surrounding ABS/ASA boss. Over-torquing is the #1 mechanical cause of flanged boss fractures.

1. **Dry Hardware Check**: Verify all eight **M3x8mm SHCS** (`FST-03`) and six **M3x12mm SHCS** (`FST-04`) carry clean DIN 125 stainless flat washers (`FST-08`) and **zero liquid threadlocker / Loctite**.
2. **Hand-Start Every Screw**: Finger-thread all fasteners at least 3 full turns before touching a driver. If resistance spikes immediately, back out and check for cross-threading or stray melted plastic inside the brass threads.
3. **Two-Stage Cross-Pattern Torque**:
   - **Stage 1 (Snug Seating)**: Tighten all 8 upper plenum bolts in a diagonal crisscross pattern (`1 -> 5 -> 3 -> 7 -> 2 -> 6 -> 4 -> 8`) to **0.4 Nm**. Visually inspect the entire perimeter seam to verify the cover pulled down evenly and no section of an O-ring or face gasket is protruding or pinched.
   - **Stage 2 (Final Calibration Torque)**: Using a calibrated torque screwdriver, tighten in the identical crisscross pattern to **0.9 Nm – 1.0 Nm** nominal, with an absolute hard ceiling of **1.2 Nm**.
4. **Overtightening Failure Mode**: Bolts **overtightened past 1.2 Nm** pull the brass insert upward against the top polymer skin ("jacking"), shear the surrounding 4-perimeter boss wall, induce radial hoop **cracking**, and locally bow the flange so the opposing side lifts off its seal—creating simultaneous structural cracking and **air leaks**.
5. **Service Panel & Blower Mounts**: Tighten the four `M3x6mm BHCS` service panel screws to **0.5 Nm** max. Tighten the `M3x20mm` blower screws only until the TPU isolation pads compress by `0.3 – 0.5 mm` (`~0.6 Nm`); crushing the pads defeats vibration damping and cracks blower mounting ears.

## 5. Electromechanical Harness Routing & Power-Up Checks

1. Mount `ELC-01` dual radial blowers and `ELC-02` axial fan with airflow arrows pointing into the fin stack. Route leads cleanly inside the spine raceway and retain with heat-stabilized nylon cable ties (`ELC-05`), leaving `8 mm` of strain-relief slack near each JST header.
2. Seat `ELC-03` (100k NTC thermistor) fully into its thermal sensing pocket and verify lead resistance measures **`~100 kOhm` at 25 C** (`85–115 kOhm` acceptable bench window) with infinite resistance (`> 10 MOhm`) between either lead and any metallic frame ground (**Short-to-Chassis Safety Check**).
3. Connect `ELC-04` MEMS pressure module to `J_I2C` (`3.3 V`, `GND`, `SDA`, `SCL`) and double-check pin-1 orientation before powering the controller; reverse polarity destroys the sensor ASIC instantaneously.

## 6. Post-Assembly Pneumatic Leak Test & Thermal Soak Verification

Every assembled PM-200 manifold MUST pass both verification gates before entering service:

1. **Ambient Pressure-Decay Leak Test**: Cap the primary manifold outlet with a silicone test plug, attach a calibrated hand pump and gauge to the `PC4-M6` auxiliary tap (`PNU-01`), and pressurize the plenum to **30 kPa (0.30 bar)**. Isolate the supply valve and observe for **60 seconds**:
   - **PASS**: Pressure drop `<= 1.0 kPa` over 60 seconds.
   - **FAIL (`> 1.0 kPa` drop)**: Brush mild soapy water along the `PRT-01`/`PRT-02` seam, `9x2mm O-ring` cartridge seats, and `PC4-M6` threads to pinpoint **air leaks**. Immediately depressurize, disassemble, and inspect for a **pinched seal**, unshaved insert volcano lip, warped flange, or cracked boss. Never attempt to stop a leak by cranking bolts beyond **1.2 Nm**.
2. **Thermal Soak & Re-Verification**: Run the unit through a 30-minute enclosure soak at **70 C**, allow full return to ambient temperature, confirm zero dimensional warping across the exhaust shroud tip (`>= 2.0 mm` clearance maintained), and repeat the `30 kPa` decay test to confirm seals remain seated after thermal cycling.

## 7. Rapid Failure-Mode Troubleshooting Matrix

| Observed Symptom | Most Likely Root Cause | Corrective Action |
| --- | --- | --- |
| Flange gap / manifold warped after first heat cycle | Printed in **PLA or PETG** instead of ABS/ASA, or printed without enclosure | Reprint all structural parts in ABS/ASA (`4 wall perimeters`, `40% infill`, 50 C chamber) |
| Spiderweb hairline **cracking** radiating from insert bosses | **Liquid threadlocker / Loctite** contacted ABS/ASA, OR bolts **overtightened > 1.2 Nm** | Replace cracked printed body; clean all hardware in IPA; dry-assemble strictly <= 1.2 Nm |
| Rapid pressure drop / hissing **air leaks** during 30 kPa check | **Pinched seal** (twisted/rolled `9x2mm O-ring`), unshaved insert lip, or skipped crisscross torque | Depressurize, replace damaged O-ring, shave flange flush, re-torque 0.4 -> 1.0 Nm crisscross |
| Blower whine or resonant chassis hum | Blower `M3x20mm` bolts over-compressed isolation pads or debris in impeller | Back bolts off to 0.6 Nm (`0.4 mm` pad compression) and clear airway FOD |
