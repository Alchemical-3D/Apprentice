# PM-200 Precision Pneumatic Manifold — Bill of Materials (BOM)

> **Revision**: `v2.4` | **Assembly Class**: High-Temperature Closed-Chamber Manifold
> **Purpose**: Clean-room benchmark reference document for structured table extraction (`OV02`).

## 1. Fasteners & Threaded Inserts

| Item ID | Category | Specification | Material / Grade | Qty | Mounting Location | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `FST-01` | Heat-Set Insert | **M3x5x4mm** knurled brass threaded insert (OD 5.0 mm, L 4.0 mm) | C36000 Brass | 16 | Primary manifold shell, fan duct shroud, sensor bracket | Press at 235 C with dedicated M3 soldering tip; allow 15 s cooldown |
| `FST-02` | Heat-Set Insert | M2.5x4x3.5mm micro knurled insert | C36000 Brass | 4 | Optical endstop carrier | Keep perpendicular to datum face within 0.2 mm |
| `FST-03` | Socket Head Cap Screw | M3x8mm SHCS (ISO 4762) | 12.9 Alloy Steel, Black Oxide | 8 | Upper plenum lid to core body | Torque in cross pattern; do not exceed 1.2 Nm |
| `FST-04` | Socket Head Cap Screw | M3x12mm SHCS (ISO 4762) | 12.9 Alloy Steel, Black Oxide | 6 | Lower nozzle clamp & bulkhead flange | Pair with M3 DIN 125 flat washers |
| `FST-05` | Button Head Cap Screw | M3x6mm BHCS (ISO 7380) | A2-70 Stainless Steel | 4 | Side service panel & wire strain relief | Hand-snug to 0.5 Nm |
| `FST-06` | Socket Head Cap Screw | M3x20mm SHCS (ISO 4762) | 12.9 Alloy Steel, Black Oxide | 4 | Dual-axial blower housing mount | Thread into `FST-01` inserts through rubber isolators |
| `FST-07` | Set Screw | M3x4mm Cup-Point Grub Screw (DIN 916) | 12.9 Alloy Steel | 2 | Thermal break collar lock | Dry install only — no threadlocker near plastics |
| `FST-08` | Flat Washer | M3 DIN 125 Washer (OD 7.0 mm, T 0.5 mm) | 304 Stainless Steel | 14 | Under all load-bearing M3x8 / M3x12 bolt heads | Prevents flange crushing on polymer bosses |

## 2. Seals, Gaskets & Pneumatic Fittings

| Item ID | Category | Specification | Elastomer / Material | Qty | Sealing Interface | Pressure / Temp Rating |
| --- | --- | --- | --- | --- | --- | --- |
| `SEL-01` | Dynamic / Static O-Ring | **9x2mm O-ring** (ID 9.0 mm, CS 2.0 mm, OD 13.0 mm) | FKM / Viton 75A | 4 | Manifold plenum inlet ports & cartridge seat | -20 C to +200 C; 0.6 MPa continuous |
| `SEL-02` | Static O-Ring | 14x1.5mm O-ring (ID 14.0 mm, CS 1.5 mm) | Silicone 70A (VMQ) | 2 | Upper inspection cap gland | -50 C to +180 C; lubricate lightly with PFPE grease |
| `SEL-03` | Face Gasket | 0.8 mm die-cut perimeter gasket (42 x 28 mm) | Closed-Cell Fluorosilicone | 1 | Lower plenum diffuser plate | Compress 20%–25% max to avoid extrusion |
| `PNU-01` | Push-to-Connect Fitting | PC4-M6 straight pneumatic coupler (4 mm OD tubing) | Nickel-Plated Brass | 2 | Auxiliary purge line & differential pressure tap | 1.0 MPa max working pressure |
| `PNU-02` | PTFE Feed Liner | 4.0 mm OD x 2.0 mm ID virgin PTFE tubing (L = 85 mm) | Virgin PTFE | 1 | Internal guide channel | Chamfer entry bore at 45 deg |

## 3. Electromechanical & Sensing Sub-Components

| Item ID | Category | Specification | Electrical Rating | Qty | Harness Pinout / Interface | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| `ELC-01` | Radial Blower Fan | 4010 Dual-Ball-Bearing Radial Blower | 24 V DC, 0.12 A, 3-wire Tach | 2 | `J_FAN0` / `J_FAN1` (JST-XH 3-pin) | Verify polarity before power-on |
| `ELC-02` | Axial Cooling Fan | 3010 High-Static-Pressure Axial Fan | 24 V DC, 0.08 A, 2-wire | 1 | `J_HE_FAN` (JST-XH 2-pin) | Intake label facing manifold fin stack |
| `ELC-03` | Temperature Sensor | 100k NTC Glass-Bead Thermistor (Beta 3950) | 3.3 V ADC pull-up (4.7k) | 1 | `J_TH0` (JST-XH 2-pin) | Retain with silicone sleeve; do not pinch leads |
| `ELC-04` | Differential Pressure Sensor | MEMS Gauge Sensor Module (0–50 kPa) | 3.3 V I2C (`0x28`) | 1 | `J_I2C` (JST-SH 4-pin) | Mount away from direct exhaust airstream |
| `ELC-05` | Wire Retention Clip | High-temp cable tie (100 x 2.5 mm) | Nylon 6/6 Heat-Stabilized | 6 | Spine cable raceway | Trim tails flush to prevent harness abrasion |

## 4. Printed Structural Components

| Part Code | Component Name | Material Family | Qty | Mass Est. (g) | Critical Feature Tolerance |
| --- | --- | --- | --- | --- | --- |
| `PRT-01` | Main Manifold Core Body | ABS or ASA | 1 | 44.5 | O-ring gland depth `1.55 +/- 0.05 mm` |
| `PRT-02` | Upper Plenum Cover | ABS or ASA | 1 | 21.0 | Mating flange flatness `<= 0.10 mm` |
| `PRT-03` | Dual-Duct Exhaust Shroud | ABS or ASA | 1 | 18.2 | Tip clearance `>= 2.0 mm` above heater block |
| `PRT-04` | Sensor Carrier Bracket | ABS or ASA | 1 | 6.4 | M2.5 insert boss coaxiality `<= 0.15 mm` |
| `PRT-05` | Vibration Isolation Pad | TPU 95A (optional) | 4 | 1.1 | Shore 95A damper under blower lugs |

## 5. Consumables & Required Assembly Tools

- **Calibration Instruments**: 0.4–2.0 Nm calibrated torque screwdriver (hex H2.5 bit), digital calipers (`0.01 mm` resolution), soap-bubble leak detector or `30 kPa` hand pressure pump.
- **Assembly Lubricants**: Food-grade / inert PFPE or pure silicone O-ring grease (petroleum-free; petroleum swells silicone seals).
- **Thermal Insertion Tool**: Temperature-controlled soldering iron (`230–245 C`) with vertical press jig and dedicated M3 heat-set tip.
- **Prohibited Chemicals**: Anaerobic cyanoacrylate and **anaerobic liquid threadlocker (Loctite 242/243/271)** MUST NEVER contact printed ABS/ASA housings; aromatic methacrylate esters induce environmental stress cracking within hours.
