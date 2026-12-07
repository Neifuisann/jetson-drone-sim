# Verified Parts, Datasheet Pinouts, and KiCad 10 Library Reference

Date: 2026-12-06  
Target Project: `/home/neifui/Desktop/jetson/pcb/rover_drone_h743/`  
KiCad Version Verified: `kicad-cli 10.0.8` (`0` DRC violations, `0` footprint errors, SVG exports verified)

---

## 1. Library Paths & Table Entries

All specialized ICs missing from stock KiCad 10.0.8 libraries have been created and verified in:

- **Custom Symbol Library (`custom`)**: `/home/neifui/Desktop/jetson/pcb/rover_drone_h743/libs/custom.kicad_sym`
  - Contains: `custom:ICM-45686`, `custom:BMP581`, `custom:ICP-20100`, `custom:MMC5983MA`, `custom:TPS2121RUXR`, `custom:SMBJ28A` (plus `custom:SCT2450STER` for ≤4S reference only)
- **Custom Footprint Library (`custom`)**: `/home/neifui/Desktop/jetson/pcb/rover_drone_h743/libs/custom.pretty/`
  - Contains:
    - `custom:InvenSense_ICM-45686_LGA-14_2.5x3mm_P0.5mm`
    - `custom:Bosch_BMP581_LGA-10_2x2mm_P0.5mm`
    - `custom:InvenSense_ICP-20100_LGA-10_2x2mm_P0.5mm`
    - `custom:MEMSIC_MMC5983MA_LGA-16_3x3mm_P0.5mm`
    - `custom:L_YJYCOIN_YSPI0750T_7.3x6.6mm` (`L1` 4.7 µH 10 A inductor, `G=8.4mm H=3.7mm F=3.5mm`, `2.35×3.50 mm` pads at `x=±3.025 mm`)
    - `custom:L_TAI-TECH_TMPC0302H_3.5x3.2mm` (`L2` 2.2 µH 3.5 A inductor, `L=4.1mm G=1.9mm H=1.45mm`, `1.10×1.45 mm` pads at `x=±1.50 mm`)
- **Stock KiCad 10 Libraries**: `/usr/share/kicad/symbols/` and `/usr/share/kicad/footprints/`

Project `sym-lib-table` and `fp-lib-table` entries for schematic/PCB authoring:

```lisp
;; sym-lib-table
(lib (name "custom")(type "KiCad")(uri "${KIPRJMOD}/libs/custom.kicad_sym")(options "")(descr "Rover+Drone H743 Custom Symbols"))

;; fp-lib-table
(lib (name "custom")(type "KiCad")(uri "${KIPRJMOD}/libs/custom.pretty")(options "")(descr "Rover+Drone H743 Custom Footprints"))
```

---

## 2. Master BOM, KiCad `Lib:Name`, Footprint & JLCPCB/LCSC Table

| Role | MPN | LCSC Code | KiCad Symbol (`Lib:Name`) | KiCad Footprint (`Lib:Footprint`) | Key Rating / Spec |
|---|---|---|---|---|---|
| Main MCU | `STM32H743VIT6` | `C114409` | `MCU_ST_STM32H7:STM32H743VITx` | `Package_QFP:LQFP-100_14x14mm_P0.5mm` | 480 MHz Cortex-M7, 2 MB Flash, 1 MB RAM, LQFP-100 |
| HSE Crystal (16 MHz rec.) | `X322516MLB4SI` | `C13738` (Basic) | `Device:Crystal_GND24` | `Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm` | 16 MHz, 12 pF, ±10 ppm, 4-pad SMD (`C9006` = 25 MHz, `C9002` = 8 MHz) |
| 6-Axis IMU (SPI1) | `ICM-45686` | `C22459454` | `custom:ICM-45686` | `custom:InvenSense_ICM-45686_LGA-14_2.5x3mm_P0.5mm` | 1.71–3.6 V, 24 MHz 4-wire SPI, LGA-14 (2.5×3.0×0.81 mm) |
| Barometer 1 (SPI) | `BMP581` | `C5362283` | `custom:BMP581` | `custom:Bosch_BMP581_LGA-10_2x2mm_P0.5mm` | 1.71–3.6 V, 12 MHz 4-wire SPI, LGA-10 (2.0×2.0×0.75 mm) |
| Barometer 2 (SPI) | `ICP-20100` | `C5343527` | `custom:ICP-20100` | `custom:InvenSense_ICP-20100_LGA-10_2x2mm_P0.5mm` | 1.62–3.63 V, 12 MHz 4-wire SPI, LGA-10 (2.0×2.0×0.80 mm) |
| Magnetometer (SPI) | `MMC5983MA` | `C404329` | `custom:MMC5983MA` | `custom:MEMSIC_MMC5983MA_LGA-16_3x3mm_P0.5mm` | 2.8–3.6 V, 10 MHz 4-wire SPI Mode 3, LGA-16 (3.0×3.0×1.0 mm) |
| **5V 5A 60V Sync BEC (Primary)** | `LM76005RNPR` | `C2866241` (`C470958`) | `Regulator_Switching:LM76005` | `Package_DFN_QFN:Texas_RNP0030B_WQFN-30-1EP_4x6mm_P0.5mm_EP1.8x4.5mm_ThermalVias` | **3.5–60 V op (`65 V` abs max)**, **5 A synchronous** buck, internal comp, WQFN-30 |
| 5V 5A 60V Async BEC (Alt) | `TPS54560BDDAR` | `C465738` | `Regulator_Switching:TPS54560BDDA` | `Package_SO:Texas_HSOP-8-1EP_3.9x4.9mm_P1.27mm_ThermalVias` | 4.5–60 V (`65 V` abs max), 5 A async buck (requires `SS56` `C2848693` catch diode) |
| 5V BEC Inductor (`L1`) | `YSPI0750T-4R7M` | `C49140857` | `Device:L` | `custom:L_YJYCOIN_YSPI0750T_7.3x6.6mm` | 4.7 µH, 10 A Isat, 7.3×6.6×4.8 mm shielded molded SMD |
| **USB+BEC Power MUX (Primary)** | `TPS2121RUXR` | `C485916` | `custom:TPS2121RUXR` | `Package_DFN_QFN:Texas_VQFN-HR-12_2x2.5mm_P0.5mm` | 2.8–22 V, **4.5 A**, 56 mΩ, **5 µs** `XCOMP` (`CP2 ≥ 1.06 V`) ideal-diode MUX |
| Dual Ideal Diode (Alt ≤1.5A) | `LM66100DCKR` | `C2869734` | `Power_Management:LM66100DCK` | `Package_TO_SOT_SMD:SOT-363_SC-70-6` | 1.5–5.5 V, 1.5 A, 79 mΩ ideal diode (use 2× cross-coupled) |
| **3.3V MCU Buck (`3V3_MCU`)** | `TLV62569DBVR` | `C141836` | `Regulator_Switching:TLV62569DBV` | `Package_TO_SOT_SMD:SOT-23-5` | 2.5–5.5 V in, 3.3 V **2 A** sync buck (`L2` = `C305199` `custom:L_TAI-TECH_TMPC0302H_3.5x3.2mm`) |
| **3.3V Sensor LDO (`3V3_SENS`)** | `LP5907MFX-3.3` | `C80670` | `Regulator_Linear:LP5907MFX-3.3` | `Package_TO_SOT_SMD:SOT-23-5` | 250 mA ultra-low-noise (`<10 µVrms`), 82 dB PSRR LDO (`EN` -> `+3V3_MCU`) |
| **VBAT Ideal Diode Ctrl** | `LM74700QDBVRQ1` | `C2941042` | `Power_Management:LM74700` | `Package_TO_SOT_SMD:SOT-23-6` | -65 V to +60 V zero-Iq reverse-polarity ideal diode controller |
| VBAT 60V Power N-MOSFET | `NCE6050KA` | `C96013` | `Transistor_FET:Q_NMOS_GDS` | `Package_TO_SOT_SMD:TO-252-2` | 60 V, 50 A, ~8 mΩ N-FET (`1=G, 2=D(tab), 3=S`) for `LM74700` |
| VBAT 60V P-MOSFET (Alt) | `NCE60P50K` | `C130104` | `Transistor_FET:Q_PMOS_GDS` | `Package_TO_SOT_SMD:TO-252-2` | -60 V, -50 A, ~12 mΩ P-FET (requires 12 V Zener `BZT52C12` `C282531`) |
| VBAT Input SMD Fuse | `0451010.MRL` | `C44479` | `Device:Fuse` | `Fuse:Fuse_Littelfuse-NANO2-451_453` | Littelfuse NANO2 10 A, 125 V |
| **VBAT Surge TVS Diode** | `SMBJ28A` | `C2848703` | `custom:SMBJ28A` *(or `Device:D_Zener`)* | `Diode_SMD:D_SMB` | **Unidirectional** 600 W TVS (`1=K` `+VBAT_PROT`, `2=A` `GND`), `Vrwm=28.0 V`, `Vc=45.4 V` |
| 5V Periph PPTC Polyfuse | `SMD1812P150TF/24` | `C32404` | `Device:Polyfuse` | `Fuse:Fuse_1812_4532Metric` | `Ihold = 1.5 A`, `Itrip = 3.0 A`, 24 V (`5V_SYS -> 5V_PERIPH`) |
| 5V Jetson PPTC Polyfuse | `TLC-MSMD300` | `C262035` | `Device:Polyfuse` | `Fuse:Fuse_1812_4532Metric` | `Ihold = 3.0 A`, `Itrip = 6.0 A`, 6 V (`5V_BEC -> 5V_JETSON`) |
| USB 2.0 ESD Array | `USBLC6-2SC6` | `C2687116` | `Power_Protection:USBLC6-2SC6` | `Package_TO_SOT_SMD:SOT-23-6` | Low-capacitance rail-to-rail ESD for USB D+/D- & VBUS |
| Signal ESD Diode (Bidir) | `LESD5D5.0CT1G` | `C5274290` | `Device:D_TVS` | `Diode_SMD:D_SOD-523` | **Bidirectional** 5 V ESD clamp (`1=A1, 2=A2`) for external UART/SWD/IO pins |
| **CAN Transceiver (Primary)** | `TJA1051T/3` | `C5342108` | `Interface_CAN_LIN:TJA1051T-3` | `Package_SO:SOIC-8_3.9x4.9mm_P1.27mm` | 5 V CAN bus + **3.3 V `VIO` Pin 5** native STM32 logic, 5 Mbps FDCAN |
| CAN Transceiver (Alt 3.3V) | `SN65HVD230DR` | `C12084` | `Interface_CAN_LIN:SN65HVD230` | `Package_SO:SOIC-8_3.9x4.9mm_P1.27mm` | 3.3 V single-supply CAN transceiver, 1 Mbps |
| **Watchdog/Lamp/Buzzer 60V N-FET** | `NCE6003` | `C112351` | `Transistor_FET:2N7002` | `Package_TO_SOT_SMD:SOT-23` | **60 V**, 3.0 A, **`2.5 V`-gate-rated** (`Vgs(th)=1.0–2.0 V`, `1=G, 2=S, 3=D`) + `SS56` flyback |
| USB Type-C 16P | `TYPE-C-31-M-12` | `C165948` | `Connector:USB_C_Receptacle_USB2.0_16P` | `Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12` | USB 2.0 Type-C 16-pin SMD + 4 TH shield tabs |
| MicroSD Push-Push | `DM3AT-SF-PEJM5` | `C114218` | `Connector:Micro_SD_Card_Det2` | `Connector_Card:microSD_HC_Hirose_DM3AT-SF-PEJM5` | Push-push MicroSD with card-detect (`1..10, SH`) |
| Tactile Button (BOOT0/RST) | `KMR231NG LFS` | `C110153` | `Switch:SW_Push` | `Button_Switch_SMD:SW_Push_1P1T_NO_CK_KMR2` | 4.2×2.8 mm SMD tactile switch (`1, 2`) |
| Battery Header (6S) | `XT60PW-M` | `C98732` | `Connector_Generic:Conn_01x02` | `Connector_AMASS:AMASS_XT60PW-M_1x02_P7.20mm_Horizontal` | 60 A horizontal PCB-mount (**`1=GND (-)`**, **`2=+VBAT (+)`**!) |
| JST XH2.54 2P..8P | `B2B-XH-A`..`B8B` | `C158012`.. | `Connector_Generic:Conn_01x02`..`08` | `Connector_JST:JST_XH_B*B-XH-A_1x*_P2.50mm_Vertical` | `B2B`=`C158012`, `B3B`=`C144394`, `B4B`=`C144395`, `B5B`=`C157991`, `B6B`=`C144397` |

> **CRITICAL Polarity Trap in Stock KiCad `Connector_AMASS` (Verified from `.kicad_mod`)**: Across ALL stock KiCad 10 `Connector_AMASS:AMASS_XT60PW-M*` and `AMASS_XT30*-M*` footprints, **Pad `1` is `-` (`GND`, chamfered side)** and **Pad `2` is `+` (`+VBAT_RAW`, flat side)**! Do NOT wire Pin 1 to `+VBAT`!

---

## 3. Specialized SPI Sensors — Datasheet Pinouts, Rules & Pad Coordinates

All four sensors operate at **3.3 V** from the dedicated ultra-low-noise **`+3V3_SENS`** LDO rail (`LP5907MFX-3.3`, `<10 µVrms`).  
In `custom.kicad_sym`, every SPI `SDO` (MISO) pin is typed **`tri_state`** so sharing a bus (e.g., `BMP581` + `ICP-20100` on SPI4) passes KiCad 10 ERC with zero `output-to-output` conflicts.

### 3.1 IMU: TDK InvenSense `ICM-45686`
- **Symbol**: `custom:ICM-45686`
- **Footprint**: `custom:InvenSense_ICM-45686_LGA-14_2.5x3mm_P0.5mm` (LGA-14, `2.5 × 3.0 × 0.81 mm`, `0.50 mm` pitch; Pin 1 at top-left `(-1.1625, -0.75)`)
- **LCSC**: `C22459454` | **Datasheet**: TDK `DS-000577` Rev 1.0
- **Supply & Decoupling**: `VDD = 1.71–3.6 V` (Abs Max `4.0 V`), `VDDIO = 1.71–3.6 V` (Abs Max `4.0 V`). Place `100 nF` (0402 X7R) + `2.2 µF` (0603 X5R/X7R) right at Pin 8 (`VDD`) and `100 nF` right at Pin 5 (`VDDIO`) to `GND` (datasheet requires `>100 nF` if supply ripple `>50 mVpp`).
- **4-Wire SPI Rules**: Supports **SPI Mode 0 `(0,0)` and Mode 3 `(1,1)`** up to **24 MHz** on dedicated `SPI1`. Add a `10 kΩ` pull-up resistor from `~{AP_CS}` (Pin 12) to `+3V3_SENS` so the IMU stays deselected during STM32 reset/boot.
- **`RESV` Pin Rule (Verified from `DS-000577`)**: Pins **2, 3, 7, 10, 11** are `RESV` (multiplexed with secondary `AUX1` OIS/master bus). Datasheet explicitly permits **"No Connect or Connect to VDDIO or Connect to GND"**; for standalone 4-wire UI SPI mode (`AUX1` disabled), **leave Pins 2, 3, 7, 10, 11 unconnected (NC)** with KiCad `no_connect` (`X`) flags in the schematic.

| Pin | Datasheet Name | Symbol Pin Name | KiCad Type | Pad `(x, y)` mm | Pad Size `(w, h)` mm | 4-Wire SPI Wiring |
|---:|---|---|---|---|---|---|
| 1 | `AP_SDO / AP_AD0` | `AP_SDO` | `tri_state` | `(-1.1625, -0.75)` | `0.625 × 0.28` | `SPI1_MISO` (MCU MISO) |
| 2 | `RESV / AUX1_SDIO / MAS_DA` | `RESV_AUX_DA` | `passive` | `(-1.1625, -0.25)` | `0.625 × 0.28` | **NC** (`no_connect` flag) |
| 3 | `RESV / AUX1_SCLK / MAS_CLK` | `RESV_AUX_CK` | `passive` | `(-1.1625, +0.25)` | `0.625 × 0.28` | **NC** (`no_connect` flag) |
| 4 | `INT1 / INT` | `INT1` | `output` | `(-1.1625, +0.75)` | `0.625 × 0.28` | `IMU_INT1` (Dedicated STM32 EXTI line) |
| 5 | `VDDIO` | `VDDIO` | `power_in` | `(-0.50, +0.9125)` | `0.28 × 0.625` | `+3V3_SENS` + `100 nF` to `GND` |
| 6 | `GND` | `GND` | `power_in` | `(0.00, +0.9125)` | `0.28 × 0.625` | `GND` |
| 7 | `RESV` | `RESV` | `passive` | `(+0.50, +0.9125)` | `0.28 × 0.625` | **NC** (`no_connect` flag) |
| 8 | `VDD` | `VDD` | `power_in` | `(+1.1625, +0.75)` | `0.625 × 0.28` | `+3V3_SENS` + `100 nF` + `2.2 µF` to `GND` |
| 9 | `INT2 / FSYNC / CLKIN` | `INT2_CLKIN` | `bidirectional` | `(+1.1625, +0.25)` | `0.625 × 0.28` | `IMU_CLKIN` (STM32 TIM PWM 32 kHz sync / EXTI) |
| 10 | `RESV / AUX1_CS` | `RESV_AUX_CS` | `passive` | `(+1.1625, -0.25)` | `0.625 × 0.28` | **NC** (`no_connect` flag) |
| 11 | `RESV / AUX1_SDO` | `RESV_AUX_DO` | `passive` | `(+1.1625, -0.75)` | `0.625 × 0.28` | **NC** (`no_connect` flag) |
| 12 | `AP_CS` | `~{AP_CS}` | `input` | `(+0.50, -0.9125)` | `0.28 × 0.625` | `IMU_CS` + `10 kΩ` pull-up to `+3V3_SENS` |
| 13 | `AP_SCL / AP_SCLK` | `AP_SCLK` | `input` | `(0.00, -0.9125)` | `0.28 × 0.625` | `SPI1_SCK` |
| 14 | `AP_SDA / AP_SDIO / AP_SDI` | `AP_SDI` | `bidirectional` | `(-0.50, -0.9125)` | `0.28 × 0.625` | `SPI1_MOSI` |

---

### 3.2 Barometer 1: Bosch `BMP581`
- **Symbol**: `custom:BMP581`
- **Footprint**: `custom:Bosch_BMP581_LGA-10_2x2mm_P0.5mm` (LGA-10 metal-lid, `2.0 × 2.0 × 0.75 mm`, `0.50 mm` pitch; verified directly from official Bosch `BST-BMP581-DS004-13` Figures 23, 29, 30, 32: `1.525 mm` center-to-center `±0.7625 mm`, `0.325 × 0.30 mm` land pads, top-right vent hole `(0.335, -0.335)` when Pin 1 is top-left)
- **LCSC**: `C5362283` | **Datasheet**: Bosch `BST-BMP581-DS004-13`
- **Supply & Decoupling**: `VDD = 1.71–3.6 V`, `VDDIO = 1.08–3.6 V`. Connect both to `+3V3_SENS` with `100 nF` at Pin 10 (`VDD`) and `100 nF` at Pin 1 (`VDDIO`) to `GND`. *(Note: Bosch Sec 6.2.5 requires a 10 Ω series resistor only if supply ramp-up `< 10 µs`; `LP5907` LDO soft-starts in `>50 µs`.)*
- **4-Wire SPI Rules**: Supports **SPI Mode 0 `(0,0)` and Mode 3 `(1,1)`** up to **12 MHz**. Powers up ready for **4-wire SPI**; first falling edge on `CSB` (Pin 6) locks SPI interface until next POR. Add `10 kΩ` pull-up on `~{CSB}` to `+3V3_SENS`. **Never leave `SDI` (Pin 4) floating** (causes shoot-through input buffer current). **All three `VSS` pins (`3, 8, 9`) MUST be connected to `GND`**.
- **PCB Layout Rules**: **No copper traces, pours, or vias directly underneath the `2.0 × 2.0 mm` package** on `F.Cu`, and **no solder mask under the sensor body** (included in custom footprint via central `F.Mask` opening). Keep away from direct LED light and prop-wash / heat sources.

| Pin | Datasheet Name | Symbol Pin Name | KiCad Type | Pad `(x, y)` mm | Pad Size `(w, h)` mm | 4-Wire SPI Wiring |
|---:|---|---|---|---|---|---|
| 1 | `VDDIO` | `VDDIO` | `power_in` | `(-0.7625, -0.25)` | `0.325 × 0.30` | `+3V3_SENS` + `100 nF` to `GND` |
| 2 | `SCK` | `SCK` | `input` | `(-0.7625, +0.25)` | `0.325 × 0.30` | `BARO_SPI_SCK` |
| 3 | `VSS` | `VSS` | `power_in` | `(-0.50, +0.7625)` | `0.30 × 0.325` | `GND` |
| 4 | `SDI` | `SDI` | `bidirectional` | `(0.00, +0.7625)` | `0.30 × 0.325` | `BARO_SPI_MOSI` |
| 5 | `SDO` | `SDO` | `tri_state` | `(+0.50, +0.7625)` | `0.30 × 0.325` | `BARO_SPI_MISO` |
| 6 | `CSB` | `~{CSB}` | `input` | `(+0.7625, +0.25)` | `0.325 × 0.30` | `BMP581_CS` + `10 kΩ` pull-up to `+3V3_SENS` |
| 7 | `INT` | `INT` | `output` | `(+0.7625, -0.25)` | `0.325 × 0.30` | `BMP581_INT` (Dedicated STM32 EXTI line) |
| 8 | `VSS` | `VSS` | `power_in` | `(+0.50, -0.7625)` | `0.30 × 0.325` | `GND` |
| 9 | `VSS` | `VSS` | `power_in` | `(0.00, -0.7625)` | `0.30 × 0.325` | `GND` |
| 10 | `VDD` | `VDD` | `power_in` | `(-0.50, -0.7625)` | `0.30 × 0.325` | `+3V3_SENS` + `100 nF` to `GND` |

---

### 3.3 Barometer 2: TDK InvenSense `ICP-20100`
- **Symbol**: `custom:ICP-20100`
- **Footprint**: `custom:InvenSense_ICP-20100_LGA-10_2x2mm_P0.5mm` (LGA-10L, `2.0 × 2.0 × 0.80 mm`, `0.50 mm` pitch; `1.650 mm` center-to-center `±0.825 mm`, `0.425 × 0.26 mm` pads, vent hole at `(+0.24, +0.24)` when Pin 1 is top-left)
- **LCSC**: `C5343527` | **Datasheet**: TDK `DS-000416`
- **Supply & Decoupling**: `VDD = 1.62–3.63 V` (`3.3 V` nominal), `VDDIO = 1.08–3.63 V` (`3.3 V` nominal). Connect both to `+3V3_SENS` with `100 nF` at Pin 5 (`VDD`) and `100 nF` at Pin 10 (`VDDIO`) to `GND`.
- **4-Wire SPI Rules**: Supports **SPI Mode 0 and Mode 3** up to **12 MHz**. Driving `CSB` (Pin 1) low selects SPI mode; add `10 kΩ` pull-up on `~{CSB}` to `+3V3_SENS`.
- **CRITICAL `RESV` Pin Rule (Verified from TDK `DS-000416`)**: Unlike `ICM-45686`, **Pins 8 and 9 (`RESV`) on `ICP-20100` MUST be connected to `GND` (`VSS`)**! They are named `RESV_GND` (`power_in`) in `custom:ICP-20100` to enforce grounding in schematic capture.

| Pin | Datasheet Name | Symbol Pin Name | KiCad Type | Pad `(x, y)` mm | Pad Size `(w, h)` mm | 4-Wire SPI Wiring |
|---:|---|---|---|---|---|---|
| 1 | `CSB` | `~{CSB}` | `input` | `(-0.825, -0.25)` | `0.425 × 0.26` | `ICP20100_CS` + `10 kΩ` pull-up to `+3V3_SENS` |
| 2 | `SCL / SCLK` | `SCLK` | `input` | `(-0.825, +0.25)` | `0.425 × 0.26` | `BARO_SPI_SCK` |
| 3 | `VSS` | `VSS` | `power_in` | `(-0.50, +0.825)` | `0.26 × 0.425` | `GND` |
| 4 | `SDA / SDIO / SDI` | `SDI` | `bidirectional` | `(0.00, +0.825)` | `0.26 × 0.425` | `BARO_SPI_MOSI` |
| 5 | `VDD` | `VDD` | `power_in` | `(+0.50, +0.825)` | `0.26 × 0.425` | `+3V3_SENS` + `100 nF` to `GND` |
| 6 | `SDO / AD0` | `SDO` | `tri_state` | `(+0.825, +0.25)` | `0.425 × 0.26` | `BARO_SPI_MISO` |
| 7 | `INT` | `INT` | `output` | `(+0.825, -0.25)` | `0.425 × 0.26` | `ICP20100_INT` (Dedicated STM32 EXTI line) |
| 8 | `RESV` | `RESV_GND` | `power_in` | `(+0.50, -0.825)` | `0.26 × 0.425` | **MUST tie to `GND`** (per `DS-000416`) |
| 9 | `RESV` | `RESV_GND` | `power_in` | `(0.00, -0.825)` | `0.26 × 0.425` | **MUST tie to `GND`** (per `DS-000416`) |
| 10 | `VDDIO` | `VDDIO` | `power_in` | `(-0.50, -0.825)` | `0.26 × 0.425` | `+3V3_SENS` + `100 nF` to `GND` |

---

### 3.4 Magnetometer: MEMSIC `MMC5983MA`
- **Symbol**: `custom:MMC5983MA` *(Note: stock `Sensor_Magnetic:MMC5883MA` is I2C-only and marks Pins 4 & 5 as NC — do NOT use `MMC5883MA`!)*
- **Footprint**: `custom:MEMSIC_MMC5983MA_LGA-16_3x3mm_P0.5mm` (LGA-16, `3.0 × 3.0 × 1.0 mm`, `0.50 mm` pitch; verified against MEMSIC `MMC5983MA` Rev A Page 20: `2.550 mm` center-to-center `±1.275 mm`, `0.45 × 0.30 mm` pads; 100% pad-identical to stock `Package_LGA:LGA-16_3x3mm_P0.5mm`, with `+X/+Y` sensing axis lines added on `F.Fab`)
- **LCSC**: `C404329` | **Datasheet**: MEMSIC `MMC5983MA` Rev A (2019-04-03)
- **Supply & Decoupling**: `VDD = 2.8–3.6 V` (**Absolute Max `3.6 V`!**), `VDDIO = 2.8–3.6 V`. Place **`1 µF` + `100 nF`** ceramic caps at Pin 2 (`VDD`) to `GND`, and `100 nF` at Pin 13 (`VDDIO`) to `GND`.
- **CRITICAL `CAP` Pin (Pin 10)**: Supplies pulse current to the internal AMR `SET/RESET` degaussing strap. **Connect a dedicated `10 µF` (≥10V X5R/X7R 0603/0805 low-ESR) ceramic capacitor directly from Pin 10 (`CAP`) to `GND` (Pins 9/11)** right next to the package. **Do NOT wire Pin 10 externally to `+3V3_SENS`** (`VDD` and `CAP` are internally connected inside the ASIC).
- **4-Wire SPI Selection & Timing (Verified from Datasheet Pages 5, 8, 9, 11)**:
  - **Protocol Selection**: Determined dynamically by Pin 4 (`SPI_CS`). Tying `SPI_CS` permanently to `VDDIO` enables I2C (`0x30`); pulling `SPI_CS` **LOW** activates **SPI**. By default on power-up, Internal Control Register 3 (`0x0C`) bit 6 `spi_3w = 0`, so **4-wire SPI is active immediately without software register switching**. Add `10 kΩ` pull-up from `~{SPI_CS}` to `+3V3_SENS`.
  - **Clock Mode**: **SPI Mode 3 (`CPOL = 1, CPHA = 1`)** (`SPI_SCK` idles HIGH when `SPI_CS` is high; data shifted on falling edge, sampled on rising edge; MSB first; max clock **10 MHz**).
- **`NC` Pins**: Pins **3, 6, 7, 8, 12, 14** are strictly `NC` (`no_connect` in symbol — place KiCad `X` no-connect markers on all 6).
- **Magnetic Orientation & Keepout**: In `0°` footprint orientation (Pin 1 at top-left `(-1.275, -0.75)`), **`+X` points South (`+Y_kicad`, toward Pin 4)**, **`+Y` points East (`+X_kicad`, toward Pin 13)**, and **`+Z` points Down (into PCB)**. Place in a quiet PCB corner `≥15 mm` from the 5V BEC inductor, `VBAT` input traces/XT60, and steel screws.

| Pin | Datasheet Name | Symbol Pin Name | KiCad Type | Pad `(x, y)` mm | Pad Size `(w, h)` mm | 4-Wire SPI Wiring |
|---:|---|---|---|---|---|---|
| 1 | `SCL / SPI_SCK` | `SPI_SCK` | `input` | `(-1.275, -0.75)` | `0.45 × 0.30` | `MAG_SPI_SCK` (Mode 3, ≤10 MHz) |
| 2 | `VDD` | `VDD` | `power_in` | `(-1.275, -0.25)` | `0.45 × 0.30` | `+3V3_SENS` + `1 µF` + `100 nF` to `GND` |
| 3 | `NC` | `NC` | `no_connect` | `(-1.275, +0.25)` | `0.45 × 0.30` | **NC** (`no_connect` flag) |
| 4 | `SPI_CS` | `~{SPI_CS}` | `input` | `(-1.275, +0.75)` | `0.45 × 0.30` | `MAG_CS` + `10 kΩ` pull-up to `+3V3_SENS` |
| 5 | `SPI_SDO` | `SPI_SDO` | `tri_state` | `(-0.75, +1.275)` | `0.30 × 0.45` | `MAG_SPI_MISO` |
| 6 | `NC` | `NC` | `no_connect` | `(-0.25, +1.275)` | `0.30 × 0.45` | **NC** (`no_connect` flag) |
| 7 | `NC` | `NC` | `no_connect` | `(+0.25, +1.275)` | `0.30 × 0.45` | **NC** (`no_connect` flag) |
| 8 | `NC` | `NC` | `no_connect` | `(+0.75, +1.275)` | `0.30 × 0.45` | **NC** (`no_connect` flag) |
| 9 | `GND` | `GND` | `power_in` | `(+1.275, +0.75)` | `0.45 × 0.30` | `GND` |
| 10 | `CAP` | `CAP` | `passive` | `(+1.275, +0.25)` | `0.45 × 0.30` | **`10 µF` low-ESR ceramic cap to `GND` ONLY** |
| 11 | `GND` | `GND` | `power_in` | `(+1.275, -0.25)` | `0.45 × 0.30` | `GND` |
| 12 | `NC` | `NC` | `no_connect` | `(+1.275, -0.75)` | `0.45 × 0.30` | **NC** (`no_connect` flag) |
| 13 | `VDDIO` | `VDDIO` | `power_in` | `(+0.75, -1.275)` | `0.30 × 0.45` | `+3V3_SENS` + `100 nF` to `GND` |
| 14 | `NC` | `NC` | `no_connect` | `(+0.25, -1.275)` | `0.30 × 0.45` | **NC** (`no_connect` flag) |
| 15 | `INT` | `INT` | `output` | `(-0.25, -1.275)` | `0.30 × 0.45` | `MAG_INT` (Active-high EXTI Data-Ready) |
| 16 | `SDA / SPI_SDI` | `SPI_SDI` | `bidirectional` | `(-0.75, -1.275)` | `0.30 × 0.45` | `MAG_SPI_MOSI` |

---

## 4. External Rover & Companion Modules — Verified Electrical Specs

### 4.1 Waveshare Direct Drive Servo Motor Driver Board (B) for `DDSM400`
- **Hardware**: Onboard `ESP32-WROOM-32` + 6-channel DDSM400 single-wire/LIN transceiver + onboard 5V buck converter + 40-pin Raspberry Pi HAT header.
- **Motor Power Input**: `9 V – 28 V DC` (6S LiPo `22.2 V` nominal / `25.2 V` full charge connects directly to the Driver Board's XT60 or DC5525 input; our PCB does NOT pass motor phase current, though our E-Stop / Safety Watchdog MOSFET output can gate a high-current contactor/relay or enable signal).
- **Host MCU (`STM32H743`) Serial Link**:
  - **Logic Level**: **`3.3 V TTL` ONLY** (ESP32 GPIOs are 3.3 V and NOT 5 V tolerant; STM32H743 3.3 V UART drives ESP32 directly via `100 Ω` series damping resistors + `LESD5D5.0CT1G` ESD protection).
  - **Protocol & Baud Rate**: **`115200` bps, 8N1**, newline-terminated JSON commands & telemetry feedback (speed, current, position, temperature).
  - **Waveshare 40-Pin Header Wiring to Our Board's `JST XH2.54 4-Pin` (`DDSM_UART`)**:
    - Waveshare Pin 8 (`RPi GPIO14 / TXD` = input to ESP32 RX) $\leftarrow$ our **`DDSM_UART_TX`** (from STM32 TX)
    - Waveshare Pin 10 (`RPi GPIO15 / RXD` = output from ESP32 TX) $\rightarrow$ our **`DDSM_UART_RX`** (to STM32 RX)
    - Waveshare Pin 6 or 9 (`GND`) $\leftrightarrow$ our **`GND`** (mandatory twisted ground return!)
    - Waveshare Pin 2/4 (`5V`): **Leave unconnected in the cable** (or make Pin 1 on our `JST_XH_B4B-XH-A` optional `+5V_PERIPH` with DNP jumper / cable wire omitted when the Waveshare board is self-powered from 6S VBAT, preventing its onboard 5V buck from fighting our 5V rail!).
  - **Onboard Switch Setting**: Set the Waveshare physical **UART Control Switch** to **ESP32 Host Mode** (Position 1).

### 4.2 Nooploop `FMM-A02` UWB AoA Anchor (`LinkTrack AoA`)
- **Module Connector**: `GH1.25 4-pin` (`V G R T` / `T R G V`: `VCC, GND, RX, TX`), `40 × 40 mm` housing.
- **PCB Header**: `JST_XH_B4B-XH-A_1x04_P2.50mm_Vertical` (`C144395`), mated via a 4-wire `XH2.54 <-> GH1.25` harness:
  - Pin 1: `+5V_PERIPH` (`VCC` input range **`3.6 V – 5.5 V`**, powered at **`5.0 V`**)
  - Pin 2: `GND`
  - Pin 3: `UWB_UART_TX` (STM32 TX $\rightarrow$ Module `RX`, **`3.3 V TTL`**)
  - Pin 4: `UWB_UART_RX` (STM32 RX $\leftarrow$ Module `TX`, **`3.3 V TTL`**)
- **Current Draw**: **`300 mA` at `5.0 V` (`1.5 W` continuous/burst as AoA Anchor)** (`120 mA` / `0.6 W` as AoA Tag). Place a `22 µF` 10V X5R capacitor across `+5V_PERIPH` and `GND` adjacent to the UWB XH2.54 header for UWB TX bursts, and use a high-speed DMA-capable STM32 UART (supports up to `921600` bps NLink frames).

### 4.3 2D LiDAR (`YDLIDAR S2 Pro` — Verified from Repo `docs/lidar.md`)
- **PCB Header**: `JST_XH_B4B-XH-A_1x04_P2.50mm_Vertical` (`C144395`):
  - Pin 1: `+5V_PERIPH` (**`5.0 V`**, **`~300 mA`** motor startup surge)
  - Pin 2: `GND` (**Must run directly alongside `LIDAR_TX` as a twisted pair** — `docs/lidar.md` proved 87–100% packet corruption without direct signal `GND`, vs 95–100% clean with twisted `GND`!)
  - Pin 3: `LIDAR_RX_MCU` (LiDAR `TX` output $\rightarrow$ STM32 `UART_RX`, **`3.3 V TTL`**, `115200` 8N1; S2 Pro has no RX input, or optional 5th pin if supporting bidirectional LiDARs)
  - Pin 4: `LIDAR_MC_PWM` (STM32 `3.3 V` push-pull TIM PWM output + `100 Ω` series resistor $\rightarrow$ LiDAR `M-C` speed control; unlike Jetson's weak TXB0108 shifter in `docs/lidar.md`, STM32 true push-pull GPIO/TIM holds duty cleanly for 6 Hz or 10 Hz closed-loop scan speed!).

---

## 5. Power Tree & Protection ICs (2S–6S LiPo = 7.4 V – 25.2 V, 30 V+ Surge)

> **Reference Audit & Surge Clamping Lesson (`60 V / 65 V` Rating Required Above `SMBJ28A`)**: `4_layersV3` used `AO3407A` (`-30 V` P-FET) and `SMBJ20A` (`20 V` TVS), which short on 6S (`25.2 V`). Furthermore, because `SMBJ28A` (`Vrwm = 28.0 V`) clamps `13.3 A` peak motor/ESC regenerative surges at **`Vc = 45.4 V`**, 36V-class bucks like `SCT2450STER` (`38 V` abs max on `VIN/EN/SW` per SCT Rev 1.0 p.2) would fail during a clamped surge. Every VBAT-connected IC and MOSFET below is rated **`60 V` continuous / `60–65 V` abs max** (`+14.6 V` to `+19.6 V` margin above `45.4 V`).

### 5.1 Generous 5V / 5A 60V Synchronous BEC: `LM76005RNPR` (Primary — 100% Stock KiCad 10)
- **Symbol**: `Regulator_Switching:LM76005` | **Footprint**: `Package_DFN_QFN:Texas_RNP0030B_WQFN-30-1EP_4x6mm_P0.5mm_EP1.8x4.5mm_ThermalVias` *(or `Package_DFN_QFN:Texas_RNP0030B_WQFN-30-1EP_4x6mm_P0.5mm_EP1.8x4.5mm`, `31/31` pins & pads verified)* | **LCSC**: `C2866241` (`C470958`)
- **Ratings**: **`3.5 V – 60 V` continuous operating input (`65 V` absolute max)**, **`5.0 A` continuous** synchronous step-down converter (integrated high-side & low-side MOSFETs — **no external catch diode and no external loop compensation required**), `200 kHz – 500 kHz` programmable switching frequency.
- **Exact Design Values for `VOUT = 5.146 V` at `f_sw = 500 kHz` (or `400 kHz`)**:
  - **Feedback Formula (`V_FB = 1.006 V` typ)**:
    $$V_{OUT} = 1.006\text{ V} \times \left(1 + \frac{R_{FBT}}{R_{FBB}}\right)$$
    - **Recommended 1% Pair**: `R_FBT = 100 kΩ` (`C25804` Basic) + `R_FBB = 24.3 kΩ` (`C25995`) $\implies \mathbf{V_{OUT} = 5.146\text{ V}}$ (`41 µA` divider current, routed directly to quiet `AGND`).
  - **Bootstrap Cap (`BOOT` Pin 6 to `SW` Pins 1..5)**: **`470 nF` (`0.47 µF`) 25V/50V X7R** (`0603`).
  - **Internal LDO Bypass (`VCC` Pin 8 to `AGND`)**: **`2.2 µF` 16V/25V X7R** placed directly adjacent to Pin 8.
  - **External Bias Input (`BIAS` Pin 9)**: Connect directly to **`+5V_BEC`** (`V_OUT`) to power internal gate drivers from 5 V instead of 25 V `VBAT`, boosting efficiency and cutting IC heat!
  - **Switching Frequency (`RT` Pin 10 to `AGND`, per TI `SNVSBK5A` Eq. 13 `RT(kΩ) = 38400 / (f_kHz - 14.33)`)**: **`R_T = 78.7 kΩ` 1%** sets `f_sw = 502 kHz` (or JLCPCB Basic **`82.0 kΩ` 1% `C23254`** for `482.6 kHz`, or leave `RT` open/`no_connect` for default `400 kHz`).
  - **Soft-Start (`SS/TRK` Pin 11 to `AGND`)**: `22 nF` 50V X7R sets smooth `~3 ms` soft-start (or leave open for internal default soft-start).
  - **Enable (`EN` Pin 18)**: Precision UVLO divider from `+VBAT_PROT` (`100 kΩ` top / `22 kΩ` bottom sets `UVLO_ON ≈ 6.7 V`; `EN` is rated right up to `PVIN` `65 V` abs max).
  - **Mode (`SYNC/MODE` Pin 17)**: Tie to `VCC` (Pin 8) for constant-frequency FPWM (cleanest predictable spectrum for IMU/baro filtering) or `AGND` for Auto PFM/PWM light-load efficiency.
  - **Power Inductor (`SW` Pins 1..5 to `+5V_BEC`)**: `4.7 µH` (`500 kHz`) or `6.8 µH` (`400 kHz`), `Isat ≥ 8.5–10 A` (`YSPI0750T-4R7M` `C2915832`, `7.3 × 6.6 mm`).
  - **Input / Output Caps**: Input `4 × 10 µF 50V X7R 1206` + `2 × 100 nF 50V 0603` symmetrically right across `PVIN` (`20..22`) and `PGND` (`24..26`) + `100 µF 50V` electrolytic damper; Output `3 × 47 µF 16V X5R/X7R 1206` (`C607993`).

| Pin(s) | Symbol Pin Name | KiCad Type | Wiring |
|---|---|---|---|
| `1..5` | `SW` (`1` visible, `2..5` stacked) | `power_out` / `passive` | Switch node $\rightarrow$ `4.7 µH 10A` inductor to `+5V_BEC` & `470 nF` to `BOOT` |
| `6` | `BOOT` | `input` | `470 nF` ≥25V X7R bootstrap cap to `SW` |
| `7, 23` | `NC` (hidden in stock symbol) | `no_connect` | Leave unconnected internally/on PCB (high-voltage spacing gap) |
| `8` | `VCC` | `power_out` | `2.2 µF` X7R ceramic cap to `AGND` (`GND`) |
| `9` | `BIAS` | `power_in` | Tie to `+5V_BEC` (`100 nF` local decoupling to `AGND`) |
| `10` | `RT` | `input` | **`78.7 kΩ` 1% to `AGND`** (`502 kHz`; or Basic `82.0 kΩ` `C23254` for `482.6 kHz`, or open for `400 kHz`) |
| `11` | `SS/TRK` | `input` | `22 nF` to `AGND` (`~3 ms` soft-start) |
| `12` | `FB` | `input` | Midpoint of `R_FBT = 100 kΩ` (to `+5V_BEC`) and `R_FBB = 24.3 kΩ` (to `AGND`) |
| `13..15, 31` | `AGND` (`13` visible; `14,15,31` stacked) | `power_in` / `passive` | `GND` (Pin `31` exposed thermal pad stitched to `In1.Cu` `GND` plane) |
| `16` | `PGOOD` | `open_collector` | `100 kΩ` pull-up to `+3V3_MCU` (or `no_connect` flag if unused) |
| `17` | `SYNC/MODE` | `input` | Tie to `VCC` (Pin 8) for fixed-frequency FPWM (or `GND` for Auto PFM) |
| `18` | `EN` | `input` | `100 kΩ` to `+VBAT_PROT`, `22 kΩ` to `GND` |
| `19, 27..30` | `NC_{GND}` (5 visible pins) | `passive` | **Tie all 5 pins (`19, 27, 28, 29, 30`) to `GND`** (TI thermal/EMI ground anchors) |
| `20..22` | `PVIN` (`20` visible, `21..22` stacked) | `power_in` / `passive` | `+VBAT_PROT` + `4×10 µF 50V` + `2×100 nF 50V` to `PGND` |
| `24..26` | `PGND` (`24` visible, `25..26` stacked) | `power_in` / `passive` | `GND` |

*(Alternatives: 1) `Vishay SIC462ED-T1-GE3`, LCSC `C335617`, `4.5–60 V` 6 A synchronous microBUCK; 2) Stock `Regulator_Switching:TPS54560BDDA`, LCSC `C465738`, `4.5–60 V` / `65 V` abs-max 5 A async buck + `SS56` `C2848693` catch diode. Do **NOT** use `SCT2450STER` `C509400` on 6S because its `38 V` abs-max is below `SMBJ28A`'s `45.4 V` clamping ceiling.)*

---

### 5.2 Seamless Dual-Source Ideal-Diode OR-ing (`+5V_BEC` + `VBUS_USB` $\rightarrow$ `+5V_SYS`): `TPS2121RUXR` (Primary)
- **Symbol**: `custom:TPS2121RUXR` | **Footprint**: `Package_DFN_QFN:Texas_VQFN-HR-12_2x2.5mm_P0.5mm` (stock KiCad `RUX0012A`) | **LCSC**: `C485916`
- **Why `TPS2121RUXR`**: `2.8 V – 22 V` operating (`24 V` abs max — huge margin above `5.15 V` BEC, unlike `5.5 V`-max `LM66100`), **`4.5 A` continuous**, `56 mΩ` integrated FETs, **`5 µs` fast ideal-diode switchover**, **true reverse-current blocking** (zero backfeed from `5.15 V` BEC into laptop USB-C `VBUS`, and zero backfeed from USB-C into unpowered BEC/VBAT), and **zero brownout** when plugging/unplugging battery or USB-C in any order!
- **CRITICAL `5 µs` Fast Switchover Configuration (`XCOMP / XREF` Mode per TI `SLVSEA3F` Sec 6.5 & Table 9-3)**:
  - **Why `CP2` MUST NOT be grounded**: When `CP2 < V_REF (1.06 V)`, `TPS2121` operates in slow `100 µs` switchover mode (`t_SW = 100 µs`), which would droop `+5V_SYS` during unplug! Driving **`CP2 ≥ 1.06 V`** activates **`XCOMP` fast switchover (`t_FSW = 5 µs`)** where `PR1` is compared directly against `CP2`!
  - **`CP2` Reference Divider (Pin 3, from `VBUS_USB` `IN2`)**: **`R_CP2_TOP = 22.0 kΩ` 1%** (to `VBUS_USB`) + **`R_CP2_BOT = 10.0 kΩ` 1%** (to `GND`) $\implies V_{CP2} = V_{BUS} \times \frac{10}{32} = \mathbf{1.563\text{ V}}$ at `5.0 V` (`1.406 V > 1.06 V` even at `4.50 V` min USB VBUS!). When USB is unplugged (`V_CP2 = 0 V`), `IN2` is absent anyway and `PR1 > 1.06 V` keeps `IN1` (`+5V_BEC`) active seamlessly.
  - **`PR1` Priority Divider (Pin 6, from `+5V_BEC` `IN1`)**: **`R_PR1_TOP = 20.0 kΩ` 1%** (to `+5V_BEC`) + **`R_PR1_BOT = 10.0 kΩ` 1%** (to `GND`) $\implies V_{PR1} = V_{BEC} \times \frac{10}{30} = \mathbf{1.715\text{ V}}$ at `5.146 V` (`V_PR1 > V_CP2 = 1.563 V` whenever `+5V_BEC > 4.69 V` with `5.0 V` USB plugged in, and `V_PR1 > 1.06 V` whenever `+5V_BEC > 3.18 V` with USB unplugged!). The instant `+5V_BEC` falls below `4.69 V`, `TPS2121` switches cleanly to `VBUS_USB` in **`5 µs`**!
  - **Overvoltage Lockout (`OV1` Pin 5, `OV2` Pin 4; `1.06 V` threshold)**: `47.0 kΩ` 1% top / `10.0 kΩ` 1% bottom from `IN1`/`IN2` locks out above `6.04 V` (or tie to `GND` to disable OVLO).
  - **Current Limit (`ILIM` Pin 10, TI `SLVSEA3F` Eq. 2)**:
    $$I_{LM} = \frac{65.2}{R_{ILM}(\text{k}\Omega)^{0.861}}$$
    Use **`R_ILM = 24.9 kΩ` 1% (`C25996`)** to `GND` $\implies \mathbf{I_{LM} = 4.09\text{ A}}$ (safely inside `4.5 A` max rating; or `27.0 kΩ` 1% $\implies 3.82\text{ A}$).
  - **Soft-Start (`SS` Pin 11)** & **Output Hold-Up (`OUT` Pins 1 & 8)**: `C_SS = 22 nF` to `GND`, and place **`≥ 47 µF` (`47 µF 16V X5R 1206`, `C607993`)** + `100 nF` right on `+5V_SYS` (`OUT`) so even a `3 A` load droops `< 0.32 V` during the `5 µs` switchover!

| Pin | Name | Type | Wiring |
|---:|---|---|---|
| 1 | `OUT` | `power_out` | `+5V_SYS` (Tie together with Pin 8; **`≥ 47 µF 16V` `C607993` + `100 nF`** to `GND`) |
| 2 | `IN2` | `power_in` | `VBUS_USB` (from USB-C via `USBLC6-2SC6` + `4.7 µF` ceramic cap) |
| 3 | `CP2` | `input` | **`22.0 kΩ` 1% to `VBUS_USB` (`IN2`), `10.0 kΩ` 1% to `GND`** (`1.563 V ≥ 1.06 V` $\implies$ **`5 µs` `XCOMP` fast switchover**!) |
| 4 | `OV2` | `input` | `47.0 kΩ` to `VBUS_USB`, `10.0 kΩ` to `GND` (`6.04 V` OVLO; or `GND` to disable) |
| 5 | `OV1` | `input` | `47.0 kΩ` to `+5V_BEC`, `10.0 kΩ` to `GND` (`6.04 V` OVLO; or `GND` to disable) |
| 6 | `PR1` | `input` | **`20.0 kΩ` 1% to `+5V_BEC` (`IN1`), `10.0 kΩ` 1% to `GND`** (`1.715 V > V_CP2` when BEC `>4.69 V`) |
| 7 | `IN1` | `power_in` | `+5V_BEC` (`5.146 V` from `LM76005RNPR`) |
| 8 | `OUT` | `passive` | `+5V_SYS` (Internally & externally tied to Pin 1 `OUT`) |
| 9 | `ST` | `open_collector` | Optional status (`100 kΩ` pull-up to `+3V3_MCU` $\rightarrow$ MCU GPIO, or `no_connect`) |
| 10 | `ILIM` | `passive` | **`24.9 kΩ` 1% resistor to `GND`** (`I_LM = 4.09 A` per `SLVSEA3F` Eq. 2) |
| 11 | `SS` | `passive` | `22 nF` ceramic cap to `GND` |
| 12 | `GND` | `power_in` | `GND` |

*(Alternative Stock-Only Dual Ideal Diode for ≤1.5 A logic rail: `2 × LM66100DCKR`, LCSC `C2869734`, `Power_Management:LM66100DCK` + `Package_TO_SOT_SMD:SOT-363_SC-70-6`: Pin 1=`VIN`, Pin 2=`GND`, Pin 3=`~{CE}` tied directly to Pin 6=`VOUT` on both ICs, Pin 4=`NC`, Pin 5=`ST` tied to `GND`, Pin 6=`VOUT` tied together as `+5V_SYS`. Note `LM66100` max `VIN` is `5.5 V` and max current is `1.5 A`, so if used, feed high-current `+5V_JETSON` directly from `+5V_BEC` via the `3.0 A` polyfuse.)*

---

### 5.3 Battery Reverse-Polarity, Surge, Polyfuse, 2.5V-Gate 60V FETs, 3.3V Rails & CAN

1. **VBAT Reverse-Polarity Ideal Diode (`LM74700QDBVRQ1` + `NCE6050KA` — Recommended)**:
   - **Controller**: `Power_Management:LM74700` (`Package_TO_SOT_SMD:SOT-23-6`, LCSC `C2941042`, rated `-65 V` to `+60 V`).
     - Pin 1 (`VCAP`): `100 nF` 50V X7R charge-pump cap to Pin 6 (`ANODE`).
     - Pin 2 (`GND`): `GND`.
     - Pin 3 (`EN`): Tie to Pin 6 (`ANODE`) via `100 kΩ` resistor (always enabled when forward battery connected; safe to `-65 V` reverse!).
     - Pin 4 (`CATHODE`): `+VBAT_PROT` (Drain of `NCE6050KA`).
     - Pin 5 (`GATE`): Gate (Pin 1) of `NCE6050KA`.
     - Pin 6 (`ANODE`): `+VBAT_FUSED` (Source, Pin 3, of `NCE6050KA`, after `10 A` NANO2 fuse `0451010.MRL` `C90659`).
   - **External 60V N-MOSFET**: `NCE6050KA` (`Transistor_FET:Q_NMOS_GDS`, `Package_TO_SOT_SMD:TO-252-2`, LCSC `C96013`, `60 V`, `50 A`, `~8 mΩ`): **Source (Pin 3) = `+VBAT_FUSED` (input side, body diode points toward load!)**, **Gate (Pin 1) = `LM74700 GATE`**, **Drain (Pin 2 tab) = `+VBAT_PROT` (BEC side)**. Power loss at `5 A` is only `0.2 W` (vs `4 W` for a Schottky diode!).
   - **Unidirectional TVS Surge Protection (`SMBJ28A` — Polarity Verified)**: Place **`SMBJ28A`** using **unidirectional symbol `custom:SMBJ28A` or stock `Device:D_Zener`** (**`Pin 1 = K` (Cathode) $\rightarrow$ `+VBAT_PROT`**, **`Pin 2 = A` (Anode) $\rightarrow$ `GND`**) with footprint `Diode_SMD:D_SMB` (verified: `Pad 1` at `x=-2.15` has the cathode silkscreen bar, `Pad 2` at `x=+2.15` is Anode; LCSC `C10217` Basic). **Do NOT use stock `Device:D_TVS` (`1=A1, 2=A2` bidirectional) for unidirectional `SMBJ28A`!** Keep `Device:D_TVS` exclusively for bidirectional `LESD5D5.0CT1G` (`C5274290`).
   - **60 V, `2.5 V`-Gate-Rated SOT-23 N-MOSFETs (Watchdog Cutoff, Warning Lamp & Buzzer)**: Use **`NCE6003`** (`LCSC C112351`, `60 V`, `3.0 A`, `V_GS(th) = 1.0–2.0 V`, **rated for `V_GS = 2.5 V`**, SOT-23 `1=G, 2=S, 3=D`; stock symbol `Transistor_FET:2N7002` + `Package_TO_SOT_SMD:SOT-23`) or **`SQ2364EES-T1_GE3`** (`60 V`, `V_GS(th) = 0.46–1.0 V`, `245 mΩ @ V_GS = 1.5 V`), paired with `SS56` (`60 V` Schottky flyback diode across inductive lamp/buzzer loads). *(Do NOT use `SI2308` on AC-coupled `3.3 V` charge-pump watchdog gates where `V_GS ≈ 2.4–2.55 V`, as `SI2308` only specifies `R_DS(on)` at `V_GS ≥ 4.5 V`.)*
   - *(Discrete P-MOSFET Reverse-Polarity Alternative: `NCE60P50K` `C130104` in `TO-252-2`: Drain Pin 2 = `+VBAT_FUSED`, Source Pin 3 = `+VBAT_PROT`, Gate Pin 1 pulled to `GND` via `100 kΩ` with **`12 V` Zener `BZT52C12` `C282531`** from Gate Anode to Source Cathode to clamp `Vgs` to `-12 V` on 6S `25.2 V`!)*

2. **3.3 V Dual Rails (`+3V3_MCU` & `+3V3_SENS`)**:
   - **`+3V3_MCU` (`TLV62569DBVR`, LCSC `C141836`)**: `Regulator_Switching:TLV62569DBV` (`SOT-23-5`).
     - Pin 1 (`EN`): Tied to Pin 4 (`VIN` = `+5V_SYS`).
     - Pin 2 (`GND`): `GND`.
     - Pin 3 (`SW`): `2.2 µH` inductor (`TMPC0302H-2R2MG` `C305199`) to `+3V3_MCU` (`22 µF` output cap).
     - Pin 4 (`VIN`): `+5V_SYS` (`10 µF` input cap).
     - Pin 5 (`FB`, `Vref = 0.600 V`): **`R_TOP = 162 kΩ` 1%** (to `+3V3_MCU`) + **`R_BOT = 36.0 kΩ` 1%** (to `GND`) $\implies \mathbf{3.300\text{ V}}$ (`2.0 A` capacity for STM32H743 + MicroSD + LEDs).
   - **`+3V3_SENS` (`LP5907MFX-3.3/NOPB`, LCSC `C80670`)**: `Regulator_Linear:LP5907MFX-3.3` (`SOT-23-5`).
     - Pin 1 (`IN`): `+5V_SYS` (`1 µF` ceramic cap to `GND`).
     - Pin 2 (`GND`): `GND`.
     - Pin 3 (`EN`): Tied to Pin 1 (`IN`).
     - Pin 4 (`NC`): Leave unconnected (`no_connect` flag).
     - Pin 5 (`OUT`): `+3V3_SENS` (`1 µF` + `4.7 µF` low-ESR X7R to `GND`) — powers ONLY `ICM-45686`, `BMP581`, `ICP-20100`, `MMC5983MA`, and `STM32H743 VDDA/VREF+` (via ferrite bead).

3. **FDCAN1 Transceiver (`TJA1051T/3`, LCSC `C5342108`)**: `Interface_CAN_LIN:TJA1051T-3` (`Package_SO:SOIC-8_3.9x4.9mm_P1.27mm`).
   - Pin 1 (`TXD`): `FDCAN1_TX` (from STM32)
   - Pin 2 (`GND`): `GND`
   - Pin 3 (`VCC`): `+5V_SYS` + `100 nF` to `GND` (provides full 5 V differential CAN drive)
   - Pin 4 (`RXD`): `FDCAN1_RX` (3.3 V output to STM32)
   - Pin 5 (`VIO`): **`+3V3_MCU`** + `100 nF` to `GND` (shifts digital I/O to 3.3 V!)
   - Pin 6 (`CANL`): `CAN_L` (to DroneCAN XH2.54 header; optional `120 Ω` termination via solder jumper)
   - Pin 7 (`CANH`): `CAN_H`
   - Pin 8 (`S`): `GND` (via `0 Ω` or `10 kΩ` for Normal High-Speed mode; pulling high puts transceiver in Silent mode).

---

## 6. Stock Connectors & MCU Support Verification

### 6.1 USB Type-C 16-Pin (`TYPE-C-31-M-12`, LCSC `C165948`)
- **Symbol**: `Connector:USB_C_Receptacle_USB2.0_16P`
- **Footprint**: `Connector_USB:USB_C_Receptacle_HRO_TYPE-C-31-M-12` (100% pad-for-pin match verified!)
- **Pin Wiring**:
  - `A4, A9, B4, B9` (`VBUS`): Tie together $\rightarrow$ `VBUS_USB` (to `USBLC6-2SC6` Pin 5 & `TPS2121RUXR` `IN2` Pin 2).
  - **`A5` (`CC1`)**: **Independent `5.1 kΩ` 1% resistor to `GND`** (mandatory for USB-C DFP/laptop cables to supply 5 V!).
  - **`B5` (`CC2`)**: **Independent `5.1 kΩ` 1% resistor to `GND`** (never tie `CC1` and `CC2` to a single shared resistor!).
  - `A6, B6` (`D+`): Tie together $\rightarrow$ `USBLC6-2SC6` `I/O1` (Pin 1 $\rightarrow$ Pin 6) $\rightarrow$ `22 Ω` (optional) $\rightarrow$ `PA12 (USB_OTG_FS_DP)`.
  - `A7, B7` (`D-`): Tie together $\rightarrow$ `USBLC6-2SC6` `I/O2` (Pin 3 $\rightarrow$ Pin 4) $\rightarrow$ `22 Ω` (optional) $\rightarrow$ `PA11 (USB_OTG_FS_DM)`.
  - `A8` (`SBU1`), `B8` (`SBU2`): **NC** (`no_connect` flags).
  - `A1, A12, B1, B12` (`GND`) and `SH` (`SHIELD`): Tie to `GND` (or `SH` to `GND` via `0 Ω` / parallel `1 MΩ || 4.7 nF`).

### 6.2 MicroSD Push-Push Slot (`Hirose DM3AT-SF-PEJM5`, LCSC `C114218`)
- **Symbol**: `Connector:Micro_SD_Card_Det2` *(matches all 11 pad names `1..10, SH` of the footprint with zero extra/missing pad warnings!)*
- **Footprint**: `Connector_Card:microSD_HC_Hirose_DM3AT-SF-PEJM5`
- **4-Bit SDMMC1 Pin Wiring**:
  - Pin 1 (`DAT2`): `PC10 (SDMMC1_D2)` + `47 kΩ` pull-up to `+3V3_MCU`
  - Pin 2 (`DAT3/CD`): `PC11 (SDMMC1_D3)` + `47 kΩ` pull-up to `+3V3_MCU`
  - Pin 3 (`CMD`): `PD2 (SDMMC1_CMD)` + `47 kΩ` pull-up to `+3V3_MCU`
  - Pin 4 (`VDD`): `+3V3_MCU` + `10 µF` + `100 nF` decoupling right at slot
  - Pin 5 (`CLK`): `PC12 (SDMMC1_CK)` (`22–33 Ω` series damping resistor near MCU; NO pull-up on CLK!)
  - Pin 6 (`VSS`): `GND`
  - Pin 7 (`DAT0`): `PC8 (SDMMC1_D0)` + `47 kΩ` pull-up to `+3V3_MCU`
  - Pin 8 (`DAT1`): `PC9 (SDMMC1_D1)` + `47 kΩ` pull-up to `+3V3_MCU`
  - Pin 9 (`DET_B`): `GND`
  - Pin 10 (`DET_A`): `SD_DETECT` GPIO (`47 kΩ` pull-up to `+3V3_MCU`, closes to `GND` when card inserted)
  - Pad `SH` (`SHIELD`): `GND`

### 6.3 HSE 4-Pad SMD Crystal (`X322516MLB4SI` 16 MHz `C13738` / `25 MHz` `C9006`)
- **Symbol**: `Device:Crystal_GND24` | **Footprint**: `Crystal:Crystal_SMD_3225-4Pin_3.2x2.5mm`
- **Pins**: Pin 1 = `PH0 (OSC_IN)` + load cap (`12–18 pF` C0G to `GND`), Pin 2 = `GND`, Pin 3 = `PH1 (OSC_OUT)` + load cap (`12–18 pF` C0G to `GND`), Pin 4 = `GND`.

### 6.4 Battery Connector Polarity (`AMASS_XT60PW-M` / `XT30PW-M` — Verified from `.kicad_mod`)
- **Symbol**: `Connector_Generic:Conn_01x02`
- **Footprint**: `Connector_AMASS:AMASS_XT60PW-M_1x02_P7.20mm_Horizontal` (LCSC `C98732`) or `Connector_AMASS:AMASS_XT30PW-M_1x02_P2.50mm_Horizontal` (LCSC `C431092`).
- **CRITICAL Pad Polarity (Verified in `/usr/share/kicad/footprints/Connector_AMASS.pretty/`)**:
  - **Pad `1` = `-` (`GND`, chamfered housing end)** (`"-"` silkscreen at `(-2.8, 2.5)` adjacent to Pad 1 `(0, 0)` on `XT60PW-M`; `"-"` at `(3, 0)` adjacent to Pad 1 `(0, 0)` on `XT30PW-M`).
  - **Pad `2` = `+` (`+VBAT_RAW`, flat housing end)** (`"+"` silkscreen at `(9.5, 2.5)` adjacent to Pad 2 `(7.2, 0)` on `XT60PW-M`; `"+"` at `(-8, 0)` adjacent to Pad 2 `(-5, 0)` on `XT30PW-M`).

---

## 7. Verification Status (What Was & Was Not Verified)

- **Verified**:
  - Official Bosch `BST-BMP581-DS004-13` PDF (`76` pages) and MEMSIC `MMC5983MA` Rev A PDF (`20` pages) downloaded and visually inspected (`bmp581_pin-46.png`, `bmp581_pkg-68.png`, `bmp581_pkg-69.png`, `mmc_pin-10.png`, `mmc_pkg-20.png`).
  - `ICM-45686` (`DS-000577`) and `ICP-20100` (`DS-000416`) cross-verified across TDK specification tables, Antmicro Apache-2.0 KiCad 10 open-hardware models, and user's `6_layers_IOMU.epro` (`C22459454` `ICM-45686` design).
  - All 6 custom symbols in `libs/custom.kicad_sym` and all 4 custom LGA footprints in `libs/custom.pretty/` exported via `kicad-cli 10.0.8` (`sym export svg`, `fp export svg`, `sch export pdf`, `pcb export pdf`) and checked with `kicad-cli pcb drc --severity-all` (**`0` DRC violations, `0` unconnected pads, `0` footprint errors**).
  - All stock KiCad 10 symbol-to-footprint pin/pad numbers (`STM32H743VITx`, `USB_C_Receptacle_USB2.0_16P`, `Micro_SD_Card_Det2`, `LM74700`, `LM66100DCK`, `TLV62569DBV`, `LP5907MFX-3.3`, `USBLC6-2SC6`, `TJA1051T-3`, `TO-252-2`) verified directly against `/usr/share/kicad/`.
- **Not Verified Yet**:
  - Real-time daily JLCPCB SMT stock quantities (LCSC C-codes are verified catalog parts; check live feeder inventory before ordering PCBA).
  - Full board ERC/DRC on final schematics and routed 4-layer PCB (to be verified in Phase 2 after schematic & layout authoring).
