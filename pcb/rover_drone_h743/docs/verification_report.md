# Independent Verification Report (`rover_drone_h743`)

**Date:** 2026-12-06  
**Verifier:** `verifier` (Independent Swarm Auditor)  
**Target Project:** `/home/neifui/Desktop/jetson/pcb/rover_drone_h743/`  
**Phase 1 Status:** **PASS (`0` Open Defects — Signed Off for Schematic & PCB Authoring)**  
**Phase 2 Status:** *Pending schematic (`.kicad_sch`) and 4-layer PCB (`.kicad_pcb`) authoring*

---

## 1. Phase 1 Executive Summary

All Phase 1 deliverables — [reference_audit.md](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/docs/reference_audit.md), [parts_pinouts.md](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/docs/parts_pinouts.md), [custom.kicad_sym](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/libs/custom.kicad_sym), [custom.pretty](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/libs/custom.pretty), and [architecture_and_pinmap.md](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/docs/architecture_and_pinmap.md) — were independently audited against primary manufacturer PDF datasheets, `/usr/share/kicad/` stock libraries (`kicad-cli 10.0.8`), and ArduPilot `STM32H743xx.py`.

- **Custom Symbols & Footprints:** `7 / 7` custom symbols in [custom.kicad_sym](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/libs/custom.kicad_sym) and `4 / 4` custom LGA footprints in [custom.pretty](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/libs/custom.pretty) exported cleanly via `kicad-cli 10.0.8` (`0` syntax/export errors, `100%` pin-to-pad and datasheet land-pattern match).
- **Stock Library Pairs:** `22 / 22` stock KiCad 10 `Lib:Symbol` $\leftrightarrow$ `Lib:Footprint` pairs verified programmatically (`100%` pad-number and polarity match, including `AMASS_XT60PW-M` `Pad 1 = GND`, `Pad 2 = +VBAT_RAW` and `Diode_SMD:D_SMB` `Pad 1 = K`, `Pad 2 = A`).
- **`STM32H743VIT6` Pinmap:** `100 / 100` LQFP-100 pins, `54 / 54` alternate-function (`AF0..AF14`) assignments, `5 / 5` `ADC1`/`ADC3` inputs, `12 / 12` unique `EXTI` lines (`0` collisions), `4 / 4` `3.6 V`-max `TT_a` pins (`PA4, PA5, PC2_C, PC3_C`), and `8 / 8` Bi-directional DShot channels (`TIM1_CH1..4` + `TIM5_CH1..4`) verified with `0` conflicts.
- **Defects Caught & Resolved in Phase 1:** `5` critical electrical/datasheet defects + `1` frequency-resistor defect (`6` total) were caught during independent audit (board `#9`, `#11`) and verified fixed in `#10`, `#12`, and `#13` (`0` defects remaining).

---

## 2. Independent Datasheet & Library Audit (`libs/` & `parts_pinouts.md`)

| Component | Package & Pitch | Primary Datasheet Verified | Pinout & Special Pin Verification | Footprint Land-Pattern Verification | Result |
|---|---|---|---|---|---|
| **`ICM-45686`** (`U2`, `C22459454`) | `LGA-14` (`2.50 × 3.00 × 0.81 mm`, `P0.50 mm`) | TDK `AN-000484` Rev 1.1 (`EV_ICM-45686` Figs 2, 4) & `DS-000577` | `1=AP_SDO` (`tri_state`), `4=INT1`, `5=VDDIO`, `6=GND`, `8=VDD`, `9=INT2_CLKIN`, `12=~AP_CS`, `13=AP_SCLK`, `14=AP_SDI`; `RESV` pins `2, 3, 7, 10, 11` = `NC` | `3x4` border: Left `1..4` at `x = -1.1625 mm`, Bottom `5..7` at `y = +0.9125 mm`, Right `8..11` at `x = +1.1625 mm`, Top `12..14` at `y = -0.9125 mm`; `0.625 × 0.28 mm` pads | **PASS** |
| **`BMP581`** (`U3`, `C5362283`) | `LGA-10` (`2.00 × 2.00 × 0.75 mm`, `P0.50 mm`) | Bosch `BST-BMP581-DS004-13` (Sec 8 Figs 29, 30, 32) | `1=VDDIO`, `2=SCK`, `3=VSS`, `4=SDI`, `5=SDO` (`tri_state`), `6=~CSB`, `7=INT`, `8=VSS`, `9=VSS`, `10=VDD`; all `3` `VSS` pins grounded | `1.525 mm` span (`±0.7625 mm`), `0.325 × 0.30 mm` pads, CCW from top-left Pin 1 (`1..2` Left, `3..5` Bottom, `6..7` Right, `8..10` Top), central `F.Mask` opening | **PASS** |
| **`ICP-20100`** (`U4`, `C5343527`) | `LGA-10` (`2.00 × 2.00 × 0.80 mm`, `P0.50 mm`) | TDK `DS-000416` Sec 5.1, Renesas `CK-RA6M5` Table 24, TDK `AN-000140` Figs 8–9 | `1=~CSB`, `2=SCLK`, `3=VSS`, `4=SDI`, `5=VDD`, `6=SDO` (`tri_state`), `7=INT`, `8=RESV_GND`, `9=RESV_GND`, `10=VDDIO`; **Pins `8 & 9` tied to `GND`** | `1.650 mm` span (`±0.825 mm`), `0.425 × 0.26 mm` pads, CCW from top-left Pin 1 (`1..2` Left, `3..5` Bottom, `6..7` Right, `8..10` Top), central `F.Mask` opening | **PASS** |
| **`MMC5983MA`** (`U5`, `C404329`) | `LGA-16` (`3.00 × 3.00 × 1.00 mm`, `P0.50 mm`) | MEMSIC `MMC5983MA` Rev A (Pages 9, 10, 20) | 4-wire SPI Mode 3 (`10 MHz` max): `1=SPI_SCK`, `2=VDD`, `4=~SPI_CS`, `5=SPI_SDO` (`tri_state`), `9 & 11=GND`, **`10=CAP` (`10 µF` to `GND` ONLY)**, `13=VDDIO`, `15=INT`, `16=SPI_SDI`; `3,6,7,8,12,14=NC` | Symmetric `4x4` border (`2.550 mm` span = `±1.275 mm`), `0.45 × 0.30 mm` pads (`4_layersV3`/`6_layers_IOMU` `5-3-5-3` trap avoided) | **PASS** |
| **`LM76005RNPR`** (`U7`, `C2866241`) | `WQFN-30-1EP` (`4.0 × 6.0 mm`, `P0.50 mm`) | TI `SNVSBK5A` (Pages 1, 6, 13–24) | `3.5–60 V` op (**`65 V` abs max**), `5.0 A` sync buck; `V_FB = 1.006 V` (`100 kΩ / 24.3 kΩ` = `5.146 V`); `C_BOOT = 470 nF`; `C_VCC = 2.2 µF`; `BIAS = +5V_BEC`; `RT = 78.7 kΩ` (`502 kHz`); `NC_{GND}` `19,27..30 = GND` | Stock `Regulator_Switching:LM76005` + `Texas_RNP0030B_WQFN-30-1EP_4x6mm_P0.5mm_EP1.8x4.5mm_ThermalVias` (`31 / 31` pins & pads match) | **PASS** |
| **`TPS2121RUXR`** (`U9`, `C485916`) | `VQFN-HR-12` (`2.0 × 2.5 mm`, `P0.50 mm`) | TI `SLVSEA3F` (Fig 6-2, Sec 6.5, Eq. 2, Table 9-3) | `2.8–22 V`, `4.5 A`; `1,8=OUT`, `2=IN2`, `3=CP2` (`22 kΩ/10 kΩ = 1.563 V >= 1.06 V` $\implies$ **`5 µs` `XCOMP`**), `4=OV2`, `5=OV1`, `6=PR1` (`20 kΩ/10 kΩ = 1.715 V`), `7=IN1`, `9=ST`, `10=ILIM` (`24.9 kΩ = 4.09 A`), `11=SS`, `12=GND` | Stock `Package_DFN_QFN:Texas_VQFN-HR-12_2x2.5mm_P0.5mm` (`12 / 12` pads & large/small HR tabs verified against Fig 6-2) | **PASS** |
| **`LM74700QDBVRQ1` + `NCE6050KA`** (`U6 + Q1`) | `SOT-23-6` + `TO-252-2` | TI `SNVSAQ3` (`LM74700-Q1`) | `-65 V .. +60 V` reverse-polarity controller (`1=VCAP, 2=GND, 3=EN, 4=CATHODE, 5=GATE, 6=ANODE`) + `60 V / 50 A / 8 mΩ` N-FET (`3=S` input, `2=D` output) | Stock `Power_Management:LM74700` + `Transistor_FET:Q_NMOS_GDS` (`TO-252-2` `1=G, 2=D, 3=S` verified) | **PASS** |
| **`NCE6003`** (`Q2..Q5`, `C112351`) | `SOT-23` | NCE `NCE6003` V1.1 Page 1–2 | `60 V`, `3.0 A`, `V_GS(th) = 1.0–2.0 V`, **`2.5 V`-gate-rated** (`1=G, 2=S, 3=D`) for `2.77 V` `10 kHz` AC watchdog & `3.3 V` lamp/buzzer gates | Stock `Transistor_FET:2N7002` + `Package_TO_SOT_SMD:SOT-23` (`1=G, 2=S, 3=D` verified) | **PASS** |
| **`SMBJ28A`** (`D1`, `C10217`) | `DO-214AA` (`D_SMB`) | Littelfuse `SMBJ` Series | Unidirectional `600 W` TVS: `V_RWM = 28.0 V` (`> 25.2 V` 6S), `V_BR = 31.1–34.4 V`, `V_C = 45.4 V @ 13.3 A` (`19.6 V` below `LM76005` `65 V` abs max) | Unidirectional `custom:SMBJ28A` (`1=K, 2=A`) matches `Diode_SMD:D_SMB` (`Pad 1` cathode bar at `x = -2.15 mm`) | **PASS** |
| **USB-C, MicroSD, CAN, LDO, Buck** | SMD | HRO / Hirose / NXP / TI | `TYPE-C-31-M-12` (`CC1/CC2` independent `5.1 kΩ`), `DM3AT-SF-PEJM5` (`Micro_SD_Card_Det2` `1..10, SH`), `TJA1051T/3` (`5=VIO` at `3.3 V`), `TLV62569DBVR` (`3.300 V`), `LP5907MFX-3.3` (`<10 µVrms`) | `100%` pin-for-pad match across `/usr/share/kicad/` | **PASS** |

---

## 3. Architecture, `STM32H743VIT6` Pinmap & 6S Protection Audit (`architecture_and_pinmap.md`)

1. **`STM32H743VIT6` Alternate-Function & Resource Audit ([architecture_and_pinmap.md](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/docs/architecture_and_pinmap.md#L69-L216)):**
   - **All `100` Pins & `54` AFs Verified:** Checked programmatically against ST `DS12110` Rev 11 Tables 9–10 and ArduPilot `STM32H743xx.py` (`SPI1` `PA5..7 AF5`, `SPI2` `PB13..15 AF5`, `SPI3` `PB3/4 AF6 + PB2 AF7`, `USART1` `PA9/10 AF7`, `USART2` `PD3..6 AF7` w/ hardware `RTS/CTS`, `USART3` `PD8/9 AF7`, `UART5` `PB5/6 AF14`, `USART6` `PC6/7 AF7`, `UART7` `PE7/8 AF7`, `UART8` `PE0/1 AF8`, `FDCAN1` `PD0/1 AF9`, `SDMMC1` `PC8..12, PD2 AF12`, `USB_OTG_FS` `PA11/12 AF10`, `I2C1` `PB8/9 AF4`, `I2C2` `PB10/11 AF4`, `TIM1` `PE9/11/13/14 AF1`, `TIM2` `PA15 AF1`, `TIM4` `PD12..14 AF2`, `TIM5` `PA0..3 AF2`, `TIM15` `PE5 AF4`).
   - **Zero `EXTI` Collisions:** `12` interrupt pins occupy strictly disjoint lines `{0, 1, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15}` (`PB0`, `PB1`, `PC4`, `PE5`, `PB7`, `PA8`, `PE10`, `PD11`, `PE12`, `PC13`, `PC14`, `PE15`).
   - **8-Channel BDShot & OS Timers:** `M1..M4` on `TIM1_CH1..4` (`PE9/11/13/14`) and `M5..M8` on `TIM5_CH1..4` (`PA0..3`) avoid the STM32H743 `TIM4_CH4` missing-DMA erratum/limitation and keep `TIM12` (ChibiOS tick) and `TIM8` (PX4 HRT) completely free.
   - **`3.6 V`-Max `TT_a` Pins Protected:** `PA4/PA5` stay strictly onboard (`3.30 V` `SPI1`), and `PC2_C/PC3_C` (`ADC3_INP0/1`) are fed from current-limited `+3V3_JOY` (`100 Ω`) and clamped via `BAT54S` to sinking sync-buck `+3V3_MCU` (`< 3.55 V < 3.60 V`).
2. **6S Power Tree, OR-ing & Short-Circuit Isolation ([architecture_and_pinmap.md](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/docs/architecture_and_pinmap.md#L219-L324)):**
   - **6S Surge & Reverse Polarity:** `10 A` `125 V` fuse (`F1`) $\rightarrow$ `LM74700-Q1` (`-65..+60 V`) + `NCE6050KA` (`60 V`, `< 40 mV` forward drop at `5 A`) $\rightarrow$ unidirectional `SMBJ28A` (`V_RWM = 28.0 V`, `V_C = 45.4 V`) + `100 µF 50V` electrolytic damper $\rightarrow$ `LM76005RNPR` (`60 V` op / `65 V` abs max = `+19.6 V` headroom above `V_C`).
   - **Zero-Backfeed, Zero-Brownout USB+BEC OR-ing:** `TPS2121RUXR` (`U9`) runs in `XCOMP` fast-switchover mode (`CP2 = 1.563 V >= 1.06 V`, `PR1 = 1.715 V` at `5.146 V` BEC), switching in `5.0 µs` (`< 0.32 V` droop across `C116 = 47 µF` at `3 A`) with true reverse-current blocking (`0 µA` backfeed into USB-C `VBUS` or BEC).
   - **External Short Isolation:** Dedicated PPTC polyfuses isolate `+5V_JETSON` (`3.0 A` hold / `6.0 A` trip) and `+5V_PERIPH` (`1.5 A` hold / `3.0 A` trip `< 4.09 A` `TPS2121` `I_LM`), while `D2` (`SS56`) + `3 × 47 µF` reservoir isolates `+5V_AVIONICS` (`+3V3_MCU` & `+3V3_SENS`) against external dead shorts.
3. **Dual-Use Rover + Drone Completeness ([architecture_and_pinmap.md](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/docs/architecture_and_pinmap.md#L17-L33), [J1..J20](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/docs/architecture_and_pinmap.md#L327-L353)):**
   - **Rover Mode A:** Waveshare `DDSM400` Driver Board (B) UART (`J11` w/ open `5V` jumper `JP1`), Nooploop `FMM-A02` UWB AoA (`J9`), `YDLIDAR S2 Pro` UART + `M-C` PWM (`J10`), MicroSD (`J3`), 2-axis Joystick (`J14`), `4x` Pushbuttons (`J15`), NC Hardware E-Stop + `10 kHz` AC-coupled Watchdog (`47.9 ms` fail-safe release) driving series `60 V` `NCE6003` cutoff FETs (`J16`), `6S` Warning Lamp (`J17`), and Buzzer (`J18`).
   - **Drone Mode B:** `8x` BDShot motor outputs + ESC telemetry + `CURR`/`VBAT` sense (`J4, J5`), Jetson Companion `3 Mbps` UART w/ `RTS/CTS` + `3 A` `5 V` BEC (`J6`), `ELRS/CRSF/SBUS` RC (`J8`), GNSS + `I2C1` (`J7`), `FDCAN1` (`J12`), `I2C2` (`J13`), `WS2812` RGB (`J19`), `30.50 × 30.50 mm` M3 inner flight-controller holes (`H1..H4`), and `52.00 × 52.00 mm` M3 outer rover holes (`H5..H8`) on a `60.00 × 60.00 mm` 4-layer `JLC04161H-7628` stackup (`58.2 mm` BEC-to-`MMC5983MA` separation).

---

## 4. Defects Found & Resolved Log (Phase 1)

| ID | Defect Found During Independent Audit (`#9`, `#11`) | Resolution Verified (`#10`, `#12`, `#13`) | Status |
|---|---|---|---|
| **D1** | `SCT2450STER` (`C509400`) documented as `45 V` abs max, whereas SCT Rev 1.0 p.2 specifies **`38.0 V` abs max** (`VIN/EN/SW`) — below `SMBJ28A` `V_C = 45.4 V` clamp | Upgraded primary 5V/5A BEC (`U7`) to `60 V` op / **`65 V` abs-max** synchronous buck **`LM76005RNPR`** (`C2866241`, stock `Regulator_Switching:LM76005`); `custom.kicad_sym` updated | **CLOSED** |
| **D2** | `TPS2121RUXR` (`U9`) had `CP2 = GND` (`< 1.06 V`), which forces **`100 µs` slow switchover** (`+5V_SYS` brownout) instead of `5 µs`, plus used `89/R_ILM` instead of TI Eq. 2 `65.2/R_ILM^0.861` | Biased `CP2` via `22.0 kΩ / 10.0 kΩ` (`1.563 V >= 1.06 V` $\implies$ **`t_FSW = 5.0 µs`**), `PR1` via `20.0 kΩ / 10.0 kΩ` (`1.715 V`), `R_ILM = 24.9 kΩ` (`4.09 A`), `C116 = 47 µF` | **CLOSED** |
| **D3** | External `CURR_ADC` (`J4.3`) and `JOY_X/Y_ADC` (`J14.2/3`) `BAT54S` clamps tied to non-sinking `LP5907` `+3V3_SENS` (`~5 mA` load), risking `>3.6 V` rail lift destroying all 4 SPI sensors | Moved `BAT54S` Pin 2 (`K`) clamps (`D13..D15`) strictly to sinking sync-buck **`+3V3_MCU`** (`< 3.55 V`), keeping `+3V3_SENS` & `VDDA_3V3` isolated | **CLOSED** |
| **D4** | `SI2308` (`V_GS(th)` up to `2.0–3.0 V`, rated only `@ V_GS >= 4.5 V`) driven at `V_GS ≈ 2.40 V` on `1 kHz` AC watchdog FET `Q2` (`94 ms` decay `> 80 ms`) | Replaced `Q2..Q5` with `60 V`, **`2.5 V`-gate-rated `NCE6003`** (`C112351`, `V_GS(th) = 1.0–2.0 V`) + `10 kHz` pump & `C417 = 470 nF` (`V_GATE ≈ 2.77 V`, `47.9 ms` decay) | **CLOSED** |
| **D5** | Bidirectional `Device:D_TVS` (`1=A1, 2=A2`, no cathode bar) specified for unidirectional `SMBJ28A` (`D1`) | Added unidirectional `custom:SMBJ28A` (`1=K, 2=A`) matching `Diode_SMD:D_SMB` `Pad 1 = K` | **CLOSED** |
| **D6** | `LM76005RNPR` `RT` (`Pin 10`) initially listed as `39.2 kΩ` (`994 kHz > 500 kHz` max per TI `SNVSBK5A` Eq. 13 `RT = 38400 / (f_kHz - 14.33)`) | Corrected to **`78.7 kΩ` 1%** (`502 kHz`), Basic **`82.0 kΩ` (`C23254`)** (`482.6 kHz`), or `Open` (`400 kHz`) in both docs | **CLOSED** |

---

## 5. Phase 2a — Schematic Audit (2026-12-06, PASSED after fixes)

How it was checked (all done again by the verifier, not copied from the author's numbers):

| Check | Command / method | Result |
|---|---|---|
| ERC, all 5 sheets | `kicad-cli sch erc --severity-all` on [rover_drone_h743.kicad_sch](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/rover_drone_h743.kicad_sch) | **`0`** errors, **`0`** warnings (after fixes; `drc_exclusions: []`, no ERC rules turned off in `.kicad_pro`) |
| Netlist | `kicad-cli sch export netlist` + my own Python S-expression parser | `321` components, `210` nets, `894` pin nodes, `0` unexpected 1-pin nets, `16` intended NC/RESV pins |
| `U1` STM32H743VIT6 | all `100/100` pins traced to their far end through series R | match the pinmap in `architecture_and_pinmap.md`; UART TX→connector TX pin direction is correct on all `7` UARTs; `RTS/CTS`, `FDCAN1`, `SDMMC1` 4-bit (47 kΩ pull-ups on D0–D3/CMD, none on CLK), USB 22 Ω + `USBLC6`, `VCAP1/2` 2 × 2.2 µF + `R225 = 0 Ω` |
| Sensors | pin by pin vs datasheets | `U3`/`U4` pins 8 & 9 → GND; `U5` pin 10 → only `C310 = 10 µF`; all CS have 10 kΩ pull-ups to `+3V3_SENS` |
| Values that set voltage/current | divider nets read from the netlist | `R105/R106 = 100k/24.3k` → **5.12 V** BEC; `R104 = 82k` → **482.6 kHz**; `R124/R125 = 162k/36k` → **3.30 V**; `CP2 = 22k/10k` (**1.56 V**), `PR1 = 20k/10k`, `R118 = 24.9k` (**4.09 A**); `VBAT_ADC = 100k/10k` (30 V → **2.73 V**); `VBUS_SENSE = 22k/33k` (**3.0 V**) |
| Polarity | netlist | `J1` pad 1 = GND, pad 2 = `+VBAT_RAW`; `Q1` pin 3 (S) = `VBAT_FUSED`, pin 2 (D) = `+VBAT_PROT`; `D1` pin 1 (K) = `+VBAT_PROT`; `D13..D15` K = `+3V3_MCU` |
| LCSC codes | every code (`78` unique) opened at `lcsc.com/product-detail/<code>.html` and the title MPN/value compared with the symbol value | **`78/78`** match after fixes |
| New inductor footprints | pads compared with datasheets (LCSC PDFs) | `L2` TMPC0302H: L = 4.10 mm, G = 1.90 mm, H = 1.45 mm ✓; `L1` YSPI0750T-4R7M: G = 8.40 mm, H = 3.70 mm, F = 3.50 mm ✓ (Isat 10 A, Irms 6.5 A, DCR ≤ 30.8 mΩ) |
| Renders | `outputs/schematic/page-1..5.png` viewed | readable, no overlapping labels |

### Defects found in Phase 2a (`#25`) and fixes checked (`#29`)

| ID | Defect | Fix (re-checked by me) | Status |
|---|---|---|---|
| **S1** | 7 LCSC codes pointed to the wrong part: `R104` C23247 = 8.2 Ω, `R106` C25995 = 3.3 kΩ (BEC would put out ~31 V on the 5 V rail), `R118` C25996 = 3.6 kΩ, `R124` C25759 = 16 kΩ (+3V3_MCU at 0.87 V), `R125` C25782 = 390 kΩ, `C132` C1603 = 220 pF, `J4` C158017 = JST 20-pin PHD | `C23254` 82k, `C23348` 24.3k, `C25962` 24.9k, `C54068` 162k, `C517690` 36k, `C21122` 22 nF, `C157972` B8B-XH-A — all titles match | **CLOSED** |
| **S2** | 6 LCSC codes had no product page: `FB1`, `D1`, `C101`, `D13..D16`, `F1`, `L1` | `C14709`, `C2848703` (SMBJ28A, Vc 45.4 V), `C72480` (100 µF 50 V, footprint `CP_Elec_8x10.5`), `C83935`, `C44479`, `C49140857` | **CLOSED** |
| **S3** | `L2` footprint `L_1210_3225Metric` was too small for the 3.5 × 3.2 mm TMPC0302H | `custom:L_TAI-TECH_TMPC0302H_3.5x3.2mm`; also `L1` → `custom:L_YJYCOIN_YSPI0750T_7.3x6.6mm` | **CLOSED** |
| **S4** | Power-up order: `U11` LP5907 (`+3V3_SENS` → `VDDA_3V3`) came up in ~80 µs, while `U10` TLV62569DBV (`+3V3_MCU` = VDD) needs 800 µs typ soft start (TI SLVSDK0 tSS). That breaks DS12110 Rev 11 §3.5.1 (VDDA ≤ VDD + 0.3 V while VDD < 1 V), and the SPI sensors could back-power the MCU through its IO pins | `U11` pin 3 (EN) moved to `+3V3_MCU` (LP5907 VIH = 1.2 V, so the LDO starts only after VDD > 1 V; VEN abs max 6 V). Netlist diff: this is the **only** net change | **CLOSED** |

Advisories (no change made, user decision): `J4.1 = +VBAT_RAW` goes through one XH contact (rated 3 A). If the board is powered only from the ESC harness at 2S, that is ~3.7 A. `U7` PGOOD is not routed to the MCU. Low LCSC stock on 2026-12-06: `C607993` 47 µF = 190 pcs (8 per board), `C80670` LP5907 = 375 pcs, `C49140857` = 525 pcs. Out of stock: `C114409` STM32H743VIT6, `C404329` MMC5983MA, `C112351` NCE6003, `C72041`/`C72043` LEDs.

---

## 6. Phase 2b — PCB Audit

Pending: `@pcb-author` has not handed off the routed board yet.

---

## 7. What Was NOT Verified

1. **The routed PCB** (DRC, parity, keepouts, Gerbers): see section 6.
2. **Crystal load:** `Y1` X322516MLB4SI is used with 12 pF load caps. I did not read the crystal's CL from its datasheet, so the frequency offset was not checked (USB FS allows ±2500 ppm, so the risk is low).
3. **LCSC stock** was read on 2026-12-06 and changes daily. Out-of-stock parts must be pre-ordered or swapped before the JLCPCB order.
4. **No hardware tests:** 6S hot-plug, USB+BEC switchover, E-Stop/watchdog timing, and flight have not been tested. Nothing has been built.
