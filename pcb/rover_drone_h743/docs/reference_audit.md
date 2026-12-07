# Reference Hardware Audit: `4_layersV3` & `6_layers_IOMU`

**Audit Date:** 2026-12-06  
**Source Archives Inspected:**
- [4_layersV3.epro](file:///home/neifui/Desktop/jetson/pcb/4_layersV3/4_layersV3.epro) + [4_layersV3.kicad_pcb](file:///home/neifui/Desktop/jetson/pcb/4_layersV3/4_layersV3.kicad_pcb) + [4_layersV3-easyedapro.pretty](file:///home/neifui/Desktop/jetson/pcb/4_layersV3/4_layersV3-easyedapro.pretty)
- [6_layers_IOMU.epro](file:///home/neifui/Desktop/jetson/pcb/6_layers_IOMU/6_layers_IOMU.epro) + [6_layers_IOMU.kicad_pcb](file:///home/neifui/Desktop/jetson/pcb/6_layers_IOMU/6_layers_IOMU.kicad_pcb) + [6_layers_I-easyedapro.pretty](file:///home/neifui/Desktop/jetson/pcb/6_layers_IOMU/6_layers_I-easyedapro.pretty)

**Verification Method:** Automated extraction (`/tmp/parse_epro.py`) of `project.json`, all `.esym` symbols, and all `.esch` schematic sheets, geometrically resolving every wire, netport, power flag, and `Short-Symbol` net-tie, then cross-checking 100% of component pin nets against the KiCad 10 `.kicad_pcb` pad netlists (`551/551` non-net-tie pins matched identically in `4_layersV3`).

---

## 1. Executive Summary of Both Reference Boards

| Metric | `4_layersV3` (Updated 2026-10-25) | `6_layers_IOMU` (Updated 2026-11-21) |
|---|---|---|
| **PCB Copper Layers** | 4 layers (`F.Cu`, `In1.Cu`, `In2.Cu`, `B.Cu`), `1.6 mm` thick | **4 layers** in exported `.kicad_pcb` (`F.Cu`, `In1.Cu`, `In2.Cu`, `B.Cu`, `1.6 mm`) despite archive name |
| **Board Dimensions** | `37.73 mm × 37.76 mm` | `48.52 mm × 40.00 mm` |
| **Mounting Holes** | `30.50 mm × 30.50 mm` square (`4.0 mm` drills for M3 grommets) | `38.88 mm × 32.64 mm` (`32.76 mm` right edge; `4.0 mm` drills) |
| **Schematic Sheets** | 3 sheets: `1.esch` (P1 MCU/USB/3V3), `2.esch` (P2 Sensors/SD/LED), `3.esch` (P3 BECs/VBAT/Connectors) | 4 sheets: `1.esch` (P1), `2.esch` (P2), `3.esch` (P3), `5.esch` (P4 `GD32F103C8T6` IOMCU) |
| **Component Count** | 158 placed PCB footprints + 2 net-ties (`182` schematic nets) | 187 placed PCB footprints + 3 net-ties (`233` schematic nets) |
| **Primary MCU** | `STM32H743VIT6` (`U1`, LQFP-100) + `8 MHz` crystal (`X2`) | `STM32H743VIT6` (`U1`) + unfinished `GD32F103C8T6` (`U32`, TQFP-48) |
| **IMUs (SPI)** | `ICM-20602` (`U10`, SPI2) + `MPU-6500` (`U12`, SPI3) | `ICM-20602` (`U10`, SPI2) + `ICM-45686` (`U36`, SPI2) + `BMI088` (`U34`, SPI3) |
| **Barometer (I2C1)** | `MS561101BA03-50` (`U7`, I2C1 `PB8/PB9`) | `SPL06-001` (`U38`, I2C1 `PB8/PB9`) |
| **Magnetometer / CAN** | **None onboard** (external I2C2 only; **no CAN transceiver**) | **None onboard** (external I2C2 only; **no CAN transceiver**) |
| **Design Completeness** | Complete, routable 4S/5S drone FC | **Incomplete WIP** — contains floating CS/INT nets and cross-sheet net shorts (see below) |

### Critical Unfinished Wiring Defects Found in `6_layers_IOMU` (Do NOT Copy Blindly)
1. **Floating `ICM-45686` Chip Select (`U36.12`):** Net `SPI2_CS_45686P` on `U36` Pin 12 (`AP_CS`) is a 1-pin stub — it is **never connected to any `STM32H743VIT6` pin**.
2. **Incomplete `BMI088` Wiring (`U34`):** Only gyro CS `SPI3_CS_GYRO` (`U34.5` -> `PD4` Pin 85) is wired to `U1`. Accel CS `SPI3_CS_ACCEL` (`U34.14` + `R90` `10 kΩ` pull-up) and accel interrupt `IMU2_SPI3_ACCEL` (`U34.12` + `U34.16`) have **zero connection to `U1`**, while `PA15` (`SPI3_CS1`) was left dangling after removing `MPU-6500`.
3. **Cross-Sheet Crystal Net Collision (`OSC_IN` / `OSC_OUT`):** Sheet P1 (`X2` `8 MHz` on `U1` `PH0/PH1`) and Sheet P4 (`X3` `8 MHz` on `U32` `PD0/PD1`) both use global net names `OSC_IN` and `OSC_OUT`, **shorting both crystals and both MCUs' oscillator pins together**.
4. **Disconnected `GD32F103C8T6` IOMCU (`U32`) & `FPC1`:** Nets `USART6_RX_UART2_TX` (`U32.12`), `USART6_TX_UART2_RX` (`U32.13`), `SAFETY_LED` (`U32.26`), `SAFETY_SWITCH` (`U32.43`), and all 12 signal pins of `FPC1` (`AFC11-S12ICA-00`) are unconnected 1-pin stubs (`U1`'s `USART6` still goes only to `CN13`).

---

## 2. Full BOM & Key Components Catalog (Both Boards)

> **JLCPCB Feeder Note:** Every part in both `project.json` files is flagged as `Extended Part` (including generic `0402`/`0603` resistors `C3016465` and capacitors `C6119867`/`C2691406`). Using JLCPCB Basic Parts for standard passives on `rover_drone_h743` will eliminate ~$45–$75 in extended feeder setup fees per assembly batch.

### 2.1 Active ICs, Power Semiconductors, Protection & Timing

| Category | Designator(s) | MPN | Value / Spec | Package / Footprint | LCSC Part | Board(s) | Role & Notes |
|---|---|---|---|---|---|---|---|
| **Main MCU** | `U1` | `STM32H743VIT6` | 480 MHz Cortex-M7, 2 MB Flash, 1 MB RAM | `LQFP-100` (`14×14 mm`, `P0.50 mm`) | `C114409` | Both | LDO VCAP mode (`C2, C10 = 2.2 µF`) |
| **IO Co-MCU** | `U32` | `GD32F103C8T6` | 108 MHz Cortex-M3, 64 KB Flash | `TQFP-48` (`7×7 mm`, `P0.50 mm`) | `C77994` | `6_layers_IOMU` | WIP IOMCU (`M1IO..M8IO`), not needed on single-MCU board |
| **IMU (Target)** | `U36` | `ICM-45686` | 6-axis MEMS IMU (SPI/I2C/I3C) | `LGA-14` (`2.5×3.0 mm`, `P0.50 mm`) | `C22459454` | `6_layers_IOMU` | Wired on `SPI2` (`3V3_IMU1`), `AP_CS` left floating |
| **IMU (Legacy)** | `U10` | `ICM-20602` | 6-axis IMU | `LGA-16` (`3.0×3.0 mm`, `5-3-5-3`) | `C97633` | Both | Wired on `SPI2` (`PD10` CS, `PD11` EXTI) |
| **IMU (Legacy)** | `U12` | `MPU-6500` | 6-axis IMU | `QFN-24` (`3.0×3.0 mm`, `P0.40 mm`) | `C50278` | `4_layersV3` | Wired on `SPI3` (`PA15` CS, `PA8` EXTI) |
| **IMU (Legacy)** | `U34` | `BMI088` | 6-axis Dual-CS IMU | `LGA-16` (`3.0×4.5 mm`, `P0.50 mm`) | `C194919` | `6_layers_IOMU` | Wired on `SPI3` (incomplete accel CS/INT) |
| **Barometer** | `U7` | `MS561101BA03-50` | Barometer (wired in I2C mode) | `MS5611` (`5.0×3.0 mm` 8-pad) | `C15639` | `4_layersV3` | `PS` pulled high (`3V3_IMU`), `CSB` grounded (`0x77`) |
| **Barometer** | `U38` | `SPL06-001` | Barometer (wired in I2C mode) | `LGA-8` (`2.5×2.0 mm`) | `C2684428` | `6_layers_IOMU` | `CSB` tied to `3V3_IMU1`, `SDO` grounded (`0x76`) |
| **5V Sync Buck** | `U4, U9` | `MP9943GQ(TOKMAS)` | `4–36 V` in, **`3 A` max** sync buck | `QFN-8` (`3.0×3.0 mm`, `P0.65 mm`) | `C51889390` | Both | Dual 3 A bucks set to `~5.05 V` (`40.2 kΩ / 7.5 kΩ`) |
| **3.3V Sync Buck** | `U3` | `TLV62569DBVR` | `2.5–5.5 V` in, `2 A` sync buck | `SOT-23-5` | `C141836` | Both | Steps `+5V` down to `3.32 V` (`680 kΩ / 150 kΩ`) for `3V3` / `VDD_MCU` |
| **Sensor 3.3V LDO** | `U11` (+ `U37`) | `RT9193-33GB-MS` | `3.3 V`, `300 mA` low-noise LDO | `SOT-23-5` | `C7528825` | Both (`U37` in 6L) | Uses `22 nF` bypass cap (`C50`/`C99`) on Pin 4 (`BP`) for `<30 µVrms` noise |
| **Rev-Pol P-FET** | `Q1` | `AO3407A` | **`-30 V` Vds**, `±20 V` Vgs, `-4.1 A`, `52 mΩ` | `SOT-23-3` | `C5224209` | Both | High-side ideal P-FET (`D=VLIPO`, `S=VBAT`); **unsafe for 6S** (`-30 V` limit!) |
| **Gate Zener** | `D4` | `BZT52H-C12,115` | `12 V` Zener (`500 mW`) | `SOD-123` | `C282531` | Both | Clamps `Q1` `Vgs` (`K=VBAT`, `A=Q1.G`) with `R27 = 100 kΩ` to `GND` |
| **Battery TVS** | `D5` | `SMBJ20A` | **`20.0 V` VRWM** (`22.2 V` min VBR, `600 W`) | `SMB` (`DO-214AA`) | `C3012512` | Both | Across `VLIPO`–`GND`; **BURNS ON 6S (`25.2 V`)!** Must replace with `SMBJ28A`/`SMBJ30A` |
| **5V OR-ing Diode** | `D3, D7` | `BAT54C` | Dual common-cathode Schottky, `30 V`, **`200 mA` max** | `SOT-23-3` | `C53373700` | Both | ORs `5V_USB` + `5VBEC` -> `+5V` (`D3`) and `5V_USB` + `5VBEC2` -> `+5VLED` (`D7`) |
| **USB ESD Array** | `D6` | `USBLC6-2SC6` | Rail-to-rail USB 2.0 ESD clamp (`3.5 pF`) | `SOT-23-6` | `C2687116` | Both | Protects `Dp`, `Dn`, and `5V_USB` (`VBUS` on Pin 5) |
| **5V / 3V3 TVS** | `D1, D2` | `LESD5D5.0CT1G` | `5.0 V` bidirectional ESD diode | `SOD-523` | `C5274290` | Both | Clamps `+5V` (`D1`) and `3V3` (`D2`) rails to `GND` |
| **HSE Crystal** | `X2` (+ `X3`) | `Y32258MEBCX` | **`8 MHz`** SMD crystal, 4-pad | `3.2×2.5 mm` 4P SMD | `C49158085` | Both (`X3` in 6L) | Paired with `C11, C12 = 12 pF` (`0603`) to `GND`; Pins 2 & 4 grounded |

### 2.2 Inductors, Connectors, Switches, LEDs & Unplaced Library Parts

| Category | Designator(s) | MPN | Value / Spec | Package / Footprint | LCSC Part | Notes |
|---|---|---|---|---|---|---|
| **5V Buck Inductors** | `L2, L3` | `CXP0420-6R8M-AG(6.8UH)` | `6.8 µH` molded power inductor | `4.4×4.2×2.0 mm` SMD | `C7461340` | Used with `MP9943GQ` (`U4, U9`) |
| **3.3V Buck Inductor** | `L1` | `TMPC0302H-2R2MG` | `2.2 µH` shielded inductor | `3.5×3.2 mm` SMD | `C305199` | Used with `TLV62569DBVR` (`U3`) |
| **USB Type-C** | `USB1` | `TYPE-C 16PIN 2MD(073)` | USB 2.0 16-pin receptacle | Mid/top SMD + 4x THT shield | `C2765186` | `5.1 kΩ` `CC1/CC2` (`R2, R3`) to `GND` |
| **MicroSD Socket** | `U6` | `1051620001` | Molex push-push MicroSD | `CONN-SMD_1051620101` | `C3177046` | 4-bit `SDMMC1`, `DET` Pin 9 left NC |
| **BOOT0 Button** | `SW2` | `TS36CA-0.6 250gf 031` | Ultrathin SMD tactile switch | `3.6×3.6×0.6 mm` 4P | `C2906288` | Pulls `BOOT0` (`Pin 94`) to `VDD_MCU` |
| **IOMCU Button** | `U33` | `HX 3x6x2.5A-2.5N` | Side/2-pin SMD tactile switch | `3.0×6.0×2.5 mm` 2P | `C36498960` | Only in `6_layers_IOMU` |
| **RGB Status LED** | `LED3` | `UHD111A-FKA-C3K23E1L3VG5ZB3Z3` | Common-anode RGB LED (`1×1 mm`) | `1.0×1.0 mm` 4-pad SMD | `C5333730` | Anode=`VDD_MCU`; R/G/B via `1 kΩ` to `PE2/PE3/PE4` |
| **Power LEDs** | `LED4..LED12` | `E6Q0603QBAC1UDA` | Blue SMD indicator LEDs | `0402` (`LED8` = `0603`) | `C375575` | `LED8` on `3V3`; `LED4..7,9..12` (8x) on `+5VLED` via `1 kΩ` |
| **SH1.0 Headers** | `CN8..CN22` | `SH1.0mm-4P/6P/8P-WT` | `1.0 mm` SMD horizontal headers | `SH1.0` 4P / 6P / 8P | `C53055320` / `22` / `23` | **Replace with JST XH2.54** on new board |
| **GH1.25 Header** | `CN23` | `XY-SM04B-GHS-TB` | `1.25 mm` locking SMD 4P | `GH1.25` 4P SMD | `C51940118` | Only in `6_layers_IOMU` (`USART1`) |
| **FPC-12** | `FPC1` | `AFC11-S12ICA-00` | `0.5 mm` 12-pin FPC | `CONN-SMD-12P` | `C262499` | Unconnected in `6_layers_IOMU` |
| **Unplaced Lib Parts** | *(in `project.json`)* | `ICM-42688P-HXY`, `AT7456E`, `A5KP58CA-G`, `C1206B476M016T` | LGA-14 IMU, Analog OSD, 5 kW 58V axial TVS, 47 µF 16V 1206 | `LGA-14`, `TSSOP-28`, `P600`, `1206` | `C46550687`, `C82351`, `C2624990`, `C607993` | Present in `project.json` device table, not placed on sheets |

---

## 3. Exact `STM32H743VIT6` (`U1`) Pin Mapping in Both Boards

### 3.1 Subsystem Summary & Alternate-Function Notes for `@arch-spec`
- **Clock (`HSE`):** **`8 MHz`** passive crystal `X2` on `PH0-OSC_IN` (Pin 12) and `PH1-OSC_OUT` (Pin 13) with `12 pF` load caps (`C11, C12`) and **no series damping resistor** on `OSC_OUT`. `PC14/PC15` (`LSE`) are `NC`. *(Note: ArduPilot/PX4 H7 targets support `8 MHz`, `16 MHz`, or `25 MHz` HSE via `STM32_HSECLK`; `8 MHz` `Y32258MEBCX` `C49158085` is proven here, or `16/25 MHz` 3225 4-pad uses the exact same footprint.)*
- **Core Power (`VCAP`, `VDD`, `VDDA`, `VREF+`):**
  - **LDO Regulator Mode:** Pin 48 (`VCAP1`) -> `C2` (`2.2 µF` `0402`) to `GND`; Pin 73 (`VCAP2`) -> `C10` (`2.2 µF` `0402`) to `GND`.
  - **Supply Pins:** Pins `6 (VBAT)`, `11`, `27`, `50`, `75`, `100` (`VDD`), and `21 (VDDA)` all tie directly to `VDD_MCU` (`3V3` via schematic `Short-Symbol` net-tie), decoupled by `C80` (`4.7 µF`), `C70` (`1 µF`), and `6 × 100 nF` (`C3, C4, C39, C71, C81, C82`).
  - **Analog Reference:** Pin `20 (VREF+)` ties to `VDD_MCU`/`3V3` via a `Short-Symbol` net-tie with `C18` (`100 nF`) to `GND`; Pin `19 (VSSA)` = `GND`. *(Weakness: zero ferrite-bead/LC isolation between noisy digital `3V3` SD-card rail and `VDDA`/`VREF+`.)*
- **Reset & Boot:** Pin `14 (NRST)` has `C1` (`100 nF`) to `GND` (internal pull-up relied upon; no reset button). Pin `94 (BOOT0)` has `R1` (`10 kΩ`) pull-down to `GND` + button `SW2` to `VDD_MCU`.
- **SWD & USB:** `PA13` (`SWDIO`, Pin 72) & `PA14` (`SWCLK`, Pin 76) -> `CN9` (`SH1.0-4P` with `3V3` + `GND`). `PA11` (`USB_DM`, Pin 70) & `PA12` (`USB_DP`, Pin 71) -> `22 Ω` series (`R5, R4`) -> `USBLC6-2SC6` (`D6`) -> `USB1`. *(Note: `PA9` is used as `USART1_TX`, NOT `OTG_FS_VBUS` sense!)*
- **SPI Buses:**
  - **`SPI1` (`PA5/PA6/PA7`) & `SPI4` (`PE12/PE13/PE14`):** **Unused for SPI** in both boards (`PA5/PA6/PA7` are `NC`; `PE13/PE14` used for Motor PWM `M2/M1`). On `rover_drone_h743`, **`PA5/PA6/PA7` (`SPI1`) is completely free** for dedicated `24 MHz` `ICM-45686`!
  - **`SPI2`:** `PB13` (`SCK`, Pin 52), `PB14` (`MISO`, Pin 53), `PB15` (`MOSI`, Pin 54) with `10 kΩ` pull-ups (`R14, R49, R47, R48`) to `3V3_IMU`. CS = `PD10` (Pin 57), EXTI = `PD11` (`EXTI11`, Pin 58) + `PA8` (`EXTI8`, Pin 67).
  - **`SPI3`:** `PB3` (`SCK`, Pin 89), `PB4` (`MISO`, Pin 90), `PD6` (`MOSI`, AF5, Pin 87). CS = `PA15` (Pin 77) + `PD4` (Pin 85 in `6_layers_IOMU`).
- **UARTs (7.5 Ports Used — No Hardware RTS/CTS Wired, No CAN Transceiver):**
  - `USART1`: `PA9` (TX, Pin 68) / `PA10` (RX, Pin 69) -> `CN20` (4V3) / `CN23` (6L).
  - `USART2`: `PA2` (TX, Pin 24) / `PA3` (RX, Pin 25) -> `CN10` (with `12V` VTX rail).
  - `USART3`: `PD8` (TX, Pin 55) / `PD9` (RX, Pin 56) -> `CN16` (GPS + `I2C2`). *(Note: `PD11/PD12` or `PB14/PB15` are `USART3_CTS/RTS` if needed, or `USART2` `PD3/PD4` `CTS/RTS` are completely free in `4_layersV3`!)*
  - `UART4`: `PD1` (TX, Pin 82) / `PD0` (RX, Pin 81) -> `CN8`. **Important for `rover_drone_h743`:** `PD0/PD1` are the primary LQFP-100 **`FDCAN1_RX` / `FDCAN1_TX` (AF9)** pins (since `PA11/PA12` are USB and `PB8/PB9` are `I2C1`). Reclaiming `PD0/PD1` for `FDCAN1` (`TJA1051T/3` / `SN65HVD230`) is strongly recommended!
  - `UART5` (net named `USART5_TX/RX`): `PB6` (TX, AF14, Pin 92) / `PB5` (RX, AF14, Pin 91) -> `CN18`. *(Clever STM32H7-specific AF14 mapping that avoids `PC12/PD2` `SDMMC1` conflict!)*
  - `USART6`: `PC6` (TX, Pin 63) / `PC7` (RX, Pin 64) -> `CN13`.
  - `UART7`: `PE7` (RX only, Pin 37) -> `CN12.7` (4-in-1 ESC telemetry input; `PE8` TX left `NC`).
  - `UART8`: `PE1` (TX, Pin 98) / `PE0` (RX, Pin 97) -> `CN14`.
- **I2C Buses:**
  - `I2C1`: `PB8` (`SCL`, Pin 95) / `PB9` (`SDA`, Pin 96) with `2.2 kΩ` pull-ups (`R30, R31` to `VDD_MCU`) -> internal barometer (`MS5611` / `SPL06`).
  - `I2C2`: `PB10` (`SCL`, Pin 46) / `PB11` (`SDA`, Pin 47) -> external compass/peripherals (`CN15, CN16`), **missing onboard pull-ups**.
- **MicroSD (`SDMMC1` 4-Bit):** `PC8` (`D0`, Pin 65), `PC9` (`D1`, Pin 66), `PC10` (`D2`, Pin 78), `PC11` (`D3`, Pin 79), `PD2` (`CMD`, Pin 83) each through **`22 Ω` series damping resistors** (`R24, R23, R16, R21, R22`) + **`47 kΩ` pull-ups to `3V3`** (`R20, R19, R15, R17, R18`) at socket `U6`; `PC12` (`CK`, Pin 80) routed directly to `U6.5`.
- **Motor PWM Outputs (`M1..M10` via `100 Ω` series resistors):**
  - `M1 = PE14` (`TIM1_CH4`), `M2 = PE13` (`TIM1_CH3`), `M3 = PE11` (`TIM1_CH2`), `M4 = PE9` (`TIM1_CH1`) -> `CN12` (`TIM1` 4-ch BDShot group).
  - `M5 = PA1` (`TIM2_CH2`/`TIM5_CH2`), `M6 = PA0` (`TIM2_CH1`/`TIM5_CH1`), `M7 = PE6` (`TIM15_CH2` — **poor BDShot DMA support!**), `M8 = PE5` (`TIM15_CH1`), `M9 = PB0` (`TIM3_CH3`), `M10 = PB1` (`TIM3_CH4`) -> `CN17`.
  - *(Recommendation for `rover_drone_h743`: `PD12..PD15` (`TIM4_CH1..4`) are 100% unused in both boards — pairing `TIM1` (`PE9/11/13/14`) + `TIM4` (`PD12/13/14/15`) or `TIM3`/`TIM5`/`TIM8` gives two clean 4-channel BDShot DMA timer groups for M1–M8!)*
- **ADC Battery Sense:**
  - `PC0` (Pin 15, `ADC123_INP10`) = `ADC_VBAT`: `R25 = 100 kΩ` to `VBAT`, `R26 = 10 kΩ` to `GND` (`11.0:1` divider -> `2.291 V` at `25.2 V` 6S, `36.3 V` full-scale at `3.30 V`), filtered by `C28 = 100 nF` (`f_c = 175.1 Hz`).
  - `PC1` (Pin 16, `ADC123_INP11`) -> `R38 = 100 Ω` series -> `CURR_VBAT` (`CN12.8`, external ESC current sensor `0–3.3 V`, no shunt/clamp capacitor!).

### 3.2 Complete 100-Pin `STM32H743VIT6` (`U1`) Reference Table

| Pin | Pin Name | `4_layersV3` Net / Connection | `6_layers_IOMU` Net / Connection | STM32H7 AF / Function Used |
|---:|---|---|---|---|
| 1 | `PE2` | `RED` (`R40 1kΩ` -> `LED3.3`) | Same | GPIO Out (Active-Low RGB Red) |
| 2 | `PE3` | `GREEN` (`R39 1kΩ` -> `LED3.2`) | Same (`LED3.1/2` swapped) | GPIO Out (Active-Low RGB Green) |
| 3 | `PE4` | `BLUE` (`R32 1kΩ` -> `LED3.1`) | Same (`LED3.1/2` swapped) | GPIO Out (Active-Low RGB Blue) |
| 4 | `PE5` | `R54 (100Ω)` -> `M8` (`CN17.3`) | Same | `TIM15_CH1` Motor 8 |
| 5 | `PE6` | `R55 (100Ω)` -> `M7` (`CN17.4`) | Same | `TIM15_CH2` Motor 7 |
| 6 | `VBAT` | `VDD_MCU` (`= 3V3` via net-tie) | Same | Backup domain power |
| 7 | `PC13` | `NC` | `NC` | Unused |
| 8 | `PC14-OSC32_IN` | `NC` | `NC` | Unused |
| 9 | `PC15-OSC32_OUT` | `NC` | `NC` | Unused |
| 10 | `VSS` | `GND` | `GND` | Ground |
| 11 | `VDD` | `VDD_MCU` (`3V3`) | `VDD_MCU` (`3V3`) | Digital `3.32 V` supply |
| 12 | `PH0-OSC_IN` | `OSC_IN` (`X2.1 8MHz`, `C11 12pF`) | `OSC_IN` *(shorted to `X3`!)* | `HSE` `8 MHz` Input |
| 13 | `PH1-OSC_OUT` | `OSC_OUT` (`X2.3 8MHz`, `C12 12pF`) | `OSC_OUT` *(shorted to `X3`!)* | `HSE` `8 MHz` Output |
| 14 | `NRST` | `C1 (100nF)` to `GND` | Same | MCU Reset |
| 15 | `PC0` | `ADC_VBAT` (`100kΩ/10kΩ` + `100nF`) | Same | `ADC123_INP10` (`11:1` VBAT) |
| 16 | `PC1` | `R38 (100Ω)` -> `CURR_VBAT` (`CN12.8`) | Same | `ADC123_INP11` Current Sense |
| 17 | `PC2_C` | `NC` | `NC` | Unused |
| 18 | `PC3_C` | `NC` | `NC` | Unused |
| 19 | `VSSA` | `GND` | `GND` | Analog Ground |
| 20 | `VREF+` | `VREF+` (`C18 100nF` + net-tie to `3V3`) | Same | ADC Voltage Reference (`3.32 V`) |
| 21 | `VDDA` | `VDD_MCU` (`3V3`) | Same | Analog Supply (`3.32 V`) |
| 22 | `PA0` | `R34 (100Ω)` -> `M6` (`CN17.5`) | Same | `TIM2_CH1` / `TIM5_CH1` Motor 6 |
| 23 | `PA1` | `R35 (100Ω)` -> `M5` (`CN17.6`) | Same | `TIM2_CH2` / `TIM5_CH2` Motor 5 |
| 24 | `PA2` | `USART2_TX` (`CN10.3`) | Same | `USART2_TX` (AF7) |
| 25 | `PA3` | `USART2_RX` (`CN10.4`) | Same | `USART2_RX` (AF7) |
| 26 | `VSS` | `GND` | `GND` | Ground |
| 27 | `VDD` | `VDD_MCU` (`3V3`) | `VDD_MCU` (`3V3`) | Digital Supply |
| 28–33 | `PA4..PA7, PC4, PC5` | `NC` (all 6 pins unused) | `NC` (all 6 pins unused) | Free! (`PA5/6/7` = `SPI1`!) |
| 34 | `PB0` | `R37 (100Ω)` -> `M9` (`CN17.2`) | Same | `TIM3_CH3` Motor 9 |
| 35 | `PB1` | `R36 (100Ω)` -> `M10` (`CN17.1`) | Same | `TIM3_CH4` Motor 10 |
| 36 | `PB2` | `NC` | `NC` | Unused |
| 37 | `PE7` | `UART7_RX` (`CN12.7`) | Same | `UART7_RX` (AF7, ESC Telem) |
| 38 | `PE8` | `NC` | `NC` | Unused (`UART7_TX` free) |
| 39 | `PE9` | `R59 (100Ω)` -> `M4` (`CN12.6`) | Same | `TIM1_CH1` Motor 4 |
| 40 | `PE10` | `NC` | `NC` | Unused |
| 41 | `PE11` | `R58 (100Ω)` -> `M3` (`CN12.5`) | Same | `TIM1_CH2` Motor 3 |
| 42 | `PE12` | `NC` | `NC` | Unused (`SPI4_SCK` free) |
| 43 | `PE13` | `R57 (100Ω)` -> `M2` (`CN12.4`) | Same | `TIM1_CH3` Motor 2 |
| 44 | `PE14` | `R56 (100Ω)` -> `M1` (`CN12.3`) | Same | `TIM1_CH4` Motor 1 |
| 45 | `PE15` | `NC` | `NC` | Unused |
| 46 | `PB10` | `I2C2_SCL` (`CN15.3, CN16.5`) | Same | `I2C2_SCL` (AF4, no pull-up!) |
| 47 | `PB11` | `I2C2_SDA` (`CN15.4, CN16.6`) | Same | `I2C2_SDA` (AF4, no pull-up!) |
| 48 | `VCAP` | `C2 (2.2µF)` to `GND` | Same | Core LDO `VCAP1` |
| 49 | `VSS` | `GND` | `GND` | Ground |
| 50 | `VDD` | `VDD_MCU` (`3V3`) | `VDD_MCU` (`3V3`) | Digital Supply |
| 51 | `PB12` | `NC` | `NC` | Unused |
| 52 | `PB13` | `SPI2_SCK` (`U10.2`, `R14 10kΩ` PU) | `SPI2_SCK` (`U10.2` + `U36.13`) | `SPI2_SCK` (AF5) |
| 53 | `PB14` | `SPI2_MISO` (`U10.4`, `R49 10kΩ` PU) | `SPI2_MISO` (`U10.4` + `U36.1`) | `SPI2_MISO` (AF5) |
| 54 | `PB15` | `SPI2_MOSI` (`U10.3`, `R47 10kΩ` PU) | `SPI2_MOSI` (`U10.3` + `U36.14`) | `SPI2_MOSI` (AF5) |
| 55 | `PD8` | `USART3_TX` (`CN16.3`) | Same | `USART3_TX` (AF7) |
| 56 | `PD9` | `USART3_RX` (`CN16.4`) | Same | `USART3_RX` (AF7) |
| 57 | `PD10` | `SPI2_CS` (`U10.5`, `R48 10kΩ` PU) | `SPI2_CS_20602` (`U10.5`) | GPIO CS (`ICM-20602`) |
| 58 | `PD11` | `IMU1_SPI2_EXTI2` (`U10.6`) | Same (`U10.6`) | `EXTI11` (`ICM-20602` INT) |
| 59–62 | `PD12..PD15` | `NC` (all 4 pins unused) | `NC` (all 4 pins unused) | Free! (`TIM4_CH1..4`!) |
| 63 | `PC6` | `USART6_TX` (`CN13.3`) | Same | `USART6_TX` (AF7) |
| 64 | `PC7` | `USART6_RX` (`CN13.4`) | Same | `USART6_RX` (AF7) |
| 65 | `PC8` | `SDMMC1_D0` (`R24 22Ω` -> `U6.7`) | Same | `SDMMC1_D0` (AF12) |
| 66 | `PC9` | `SDMMC1_D1` (`R23 22Ω` -> `U6.8`) | Same | `SDMMC1_D1` (AF12) |
| 67 | `PA8` | `IMU2_SPI2_EXTI2` (`U12.12`) | `IMU2_SPI2_EXTI2` (`U36.4`) | `EXTI8` (`MPU-6500` / `ICM-45686` INT1) |
| 68 | `PA9` | `USART1_TX` (`CN20.2`) | `USART1_TX` (`CN23.3`) | `USART1_TX` (AF7) |
| 69 | `PA10` | `USART1_RX` (`CN20.3`) | `USART1_RX` (`CN23.4`) | `USART1_RX` (AF7) |
| 70 | `PA11` | `USB_DM` (`R5 22Ω` -> `D6` -> `USB1`) | Same | `OTG_FS_DM` (AF10) |
| 71 | `PA12` | `USB_DP` (`R4 22Ω` -> `D6` -> `USB1`) | Same | `OTG_FS_DP` (AF10) |
| 72 | `PA13` | `SWDIO` (`CN9.2`) | Same | `JTMS-SWDIO` (AF0) |
| 73 | `VCAP` | `C10 (2.2µF)` to `GND` | Same | Core LDO `VCAP2` |
| 74 | `VSS` | `GND` | `GND` | Ground |
| 75 | `VDD` | `VDD_MCU` (`3V3`) | `VDD_MCU` (`3V3`) | Digital Supply |
| 76 | `PA14` | `SWCLK` (`CN9.3`) | Same | `JTCK-SWCLK` (AF0) |
| 77 | `PA15` | `SPI3_CS1` (`U12.22`, `R51 10kΩ` PU) | `SPI3_CS1` *(dangling stub!)* | GPIO CS (`MPU-6500`) |
| 78 | `PC10` | `SDMMC1_D2` (`R16 22Ω` -> `U6.1`) | Same | `SDMMC1_D2` (AF12) |
| 79 | `PC11` | `SDMMC1_D3` (`R21 22Ω` -> `U6.2`) | Same | `SDMMC1_D3` (AF12) |
| 80 | `PC12` | `SDMMC1_CK` (`U6.5` direct) | Same | `SDMMC1_CK` (AF12) |
| 81 | `PD0` | `UART4_RX` (`CN8.4`) | Same | `UART4_RX` (AF8) / **`FDCAN1_RX` (AF9)** |
| 82 | `PD1` | `UART4_TX` (`CN8.5`) | Same | `UART4_TX` (AF8) / **`FDCAN1_TX` (AF9)** |
| 83 | `PD2` | `SDMMC1_CMD` (`R22 22Ω` -> `U6.3`) | Same | `SDMMC1_CMD` (AF12) |
| 84 | `PD3` | `NC` | `NC` | Unused (`USART2_CTS` free) |
| 85 | `PD4` | `NC` | `SPI3_CS_GYRO` (`U34.5 BMI088`) | GPIO CS (`USART2_RTS` in 4V3) |
| 86 | `PD5` | `NC` | `NC` | Unused |
| 87 | `PD6` | `SPI3_MOSI` (`U12.24`) | `SPI3_MOSI` (`U34.9`) | `SPI3_MOSI` (AF5) |
| 88 | `PD7` | `NC` | `NC` | Unused (`SPI1_MOSI` alt) |
| 89 | `PB3` | `SPI3_SCK` (`U12.23`) | `SPI3_SCK` (`U34.8`) | `SPI3_SCK` (AF6) |
| 90 | `PB4` | `SPI3_MISO` (`U12.9`) | `SPI3_MISO` (`U34.10, U34.15`) | `SPI3_MISO` (AF6) |
| 91 | `PB5` | `USART5_RX` (`CN18.4`) | Same | `UART5_RX` (**AF14** on H7!) |
| 92 | `PB6` | `USART5_TX` (`CN18.3`) | Same | `UART5_TX` (**AF14** on H7!) |
| 93 | `PB7` | `NC` | `NC` | Unused |
| 94 | `BOOT0` | `R1 (10kΩ)` to `GND` + `SW2` to `VDD_MCU` | Same | Boot Mode Select |
| 95 | `PB8` | `I2C1_SCL` (`U7.8`, `R30 2.2kΩ` PU) | `I2C1_SCL` (`U38.4`, `R30 2.2kΩ` PU) | `I2C1_SCL` (AF4) |
| 96 | `PB9` | `I2C1_SDA` (`U7.7`, `R31 2.2kΩ` PU) | `I2C1_SDA` (`U38.3`, `R31 2.2kΩ` PU) | `I2C1_SDA` (AF4) |
| 97 | `PE0` | `UART8_RX` (`CN14.3`) | `UART8_RX` (`CN14.4`) | `UART8_RX` (AF8) |
| 98 | `PE1` | `UART8_TX` (`CN14.4`) | `UART8_TX` (`CN14.3`) | `UART8_TX` (AF8) |
| 99 | `VSS` | `GND` | `GND` | Ground |
| 100 | `VDD` | `VDD_MCU` (`3V3`) | `VDD_MCU` (`3V3`) | Digital Supply |

---

## 4. Power Tree, OR-ing & Protection Wiring Audit + 6S Weaknesses to Fix

### 4.1 How Power Was Wired in `4_layersV3` and `6_layers_IOMU`

```
CN12.2 / CN17.8 (SH1.0mm ESC Battery Pins)
   │
   ├───[ D5: SMBJ20A TVS ]───► GND   (!! BREAKS DOWN AT 22.2V -> BURNS ON 6S 25.2V !!)
   ▼
 VLIPO ──► Drain [ Q1: AO3407A P-FET (-30V) ] Source ──► VBAT ──┬── C72..C75 (4x 10µF 25V 0805 !!) + C57,C61 (2x 1µF 16V !!)
                    │        ▲                                  ├── R25 (100kΩ) / R26 (10kΩ) + C28 (100nF) ──► ADC_VBAT (PC0)
                    ├─[D4 12V Zener]─┘                          ├──► U4 (MP9943GQ 3A Buck, L2 6.8µH, 40.2k/7.5k) ──► 5VBEC (~5.05V)
                    └─[R27 100kΩ]──► GND                        └──► U9 (MP9943GQ 3A Buck, L3 6.8µH, 40.2k/7.5k) ──► 5VBECA (~5.05V) ──[R69 0Ω]──► "12V" (CN10.1)
                                                                                                                          │
                                                                             [3-Pad PCB Solder Bridge: 5VBEC ◄─► 5VBEC2 ◄─► 5VBECA]

USB1 VBUS ──[D6 USBLC6-2SC6]──► 5V_USB ──┬──► D3.1 (BAT54C, 200mA!) ──┐
5VBEC (also feeds CN13,15,16,19,20!) ────┴──► D3.2 (BAT54C, 200mA!) ──┴──► +5V ──┬──[D1 LESD5D5.0]──► GND
                                                                                 ├──► U3 (TLV62569 2A Buck, L1 2.2µH, 680k/150k) ──► 3V3 (3.32V) ═[Net-Tie]═► VDD_MCU & VREF+
                                                                                 ├──► U11 (RT9193-33GB 300mA LDO + C50 22nF BP) ──► 3V3_IMU (ICM-20602 / MPU-6500 / BMI088)
                                                                                 └──► U37 (RT9193-33GB 300mA LDO + C99 22nF BP) ──► 3V3_IMU1 (ICM-45686 + SPL06 in 6_layers_IOMU)
```

### 4.2 Ten Concrete Weaknesses We MUST Fix for Our New 6S Rover + Drone Board

1. **TVS Standoff Too Low for 6S (`SMBJ20A` -> `SMBJ28A` / `SMBJ30A`):** `D5` (`SMBJ20A`, `V_RWM = 20.0 V`, `V_BR = 22.2–24.5 V`) conducts continuously on a charged 6S LiPo (`25.2 V`). Use **`SMBJ28A`** (`V_RWM = 28.0 V`, `V_BR = 31.1–34.4 V`, `V_C = 45.4 V`) or **`SMBJ30A`** (`V_RWM = 30.0 V`, `V_C = 48.4 V`) paired with `>= 40–60 V` input MOSFET and buck regulator.
2. **Reverse-Polarity P-MOSFET Undersized (`AO3407A` `-30 V` SOT-23):** `-30 V` `V_DS` has only `4.8 V` headroom above `25.2 V` DC and will avalanche on battery plug-in LC ringing; its `52 mΩ` SOT-23 package also overheats above `2 A` input current. Upgrade to a **`>= 40–60 V`, `< 15 mΩ` P-MOSFET** (with the same proven `12 V` Zener `V_GS` clamp + `100 kΩ` pull-down) or `LM74700-Q1` ideal-diode controller + `60 V` N-MOSFET, **preceded by a dedicated input fuse** (missing in both reference boards!).
3. **Over-Voltaged `VBAT` Input Capacitors (`16 V` & `25 V` MLCCs on 6S):** `C72..C75` (`25 V` `0805`) and `C57, C61` (`16 V` `0603`) exceed rated voltage at `25.2 V` 6S. Every `VBAT` ceramic capacitor **must be `50 V` X7R** (`0805`/`1206`), supplemented by a damped bulk electrolytic/polymer capacitor (`35–50 V`, `47–100 µF`) to suppress ceramic plug-in voltage doubling (`2 × 25.2 V = 50.4 V`).
4. **`BAT54C` (`200 mA` max, `~0.55 V` drop) Used for Main `+5V` OR-ing (`D3`):** `BAT54C` is a small-signal diode (`I_F = 200 mA` abs max), yet `D3` carries the entire `STM32H743` (`480 MHz`), MicroSD card write bursts (`> 100 mA`), all sensors, and `SWD` `3V3`. Furthermore, `5VBEC` peripherals get zero USB power on the bench unless backfed. Replace with **seamless Ideal-Diode / Power-Path OR-ing** (e.g., dual `LM66100DCKR` or `TPS2121`, `< 50 mΩ`, zero reverse backfeed into USB-C `VBUS` or BEC).
5. **No Short-Circuit Isolation Between External `5V` Connectors and MCU `+5V`:** In both boards, `5VBEC` directly feeds external connectors `CN13, CN15, CN16, CN19, CN20` AND feeds `D3` (`+5V` -> `3V3` MCU). Shorting any external peripheral cable immediately collapses `5VBEC` and **resets the STM32H743**. Add **PPTC polyfuses** isolating external XH2.54 `5V_PERIPH` groups from internal `5V_SYS`.
6. **Insufficient Single-Rail BEC Current (`3 A` `MP9943GQ`) & Mislabelled `12V` Net:** `MP9943GQ` is limited to `3 A` (`36 V` abs max) and `22 µF 0603` output caps lose `>70%` capacitance at `5 V` bias; also `R69 (0 Ω)` tied `5.05 V` (`5VBECA`) onto the `12V` net. Upgrade to a **generous `>= 5 A–8 A`, `>= 38–60 V` synchronous buck** (`5.15 V` nominal) with `0805`/`1206` `16–25 V` X5R/X7R output capacitors.
7. **Fragile `SH1.0mm` Connectors & No Heavy Battery Connector:** Battery `VLIPO` entered through tiny `SH1.0mm` pins (`1 A` rating!). Use **`XT30`/`XT60`** (plus heavy solder pads) for `6S` battery input and rugged **JST XH2.54** connectors for all Rover/Drone peripherals.
8. **Zero Series Damping or ESD Clamps on External UART / I2C Lines:** All external UARTs and `I2C2` connect directly to `STM32H743VIT6` balls with `0 Ω` protection. Add `22–100 Ω` series protection resistors and ESD arrays on external rover/drone interfaces, plus **`2.2–4.7 kΩ` pull-ups on external `I2C`** (missing on `I2C2` in both reference boards!).
9. **No `VDDA` / `VREF+` Analog Filtering & Unclamped `CURR_VBAT`:** Isolate `VDDA`/`VREF+` from digital `3V3` using a ferrite bead + `1 µF + 100 nF` decoupling, and add an RC filter (`1 kΩ + 100 nF`) + `3.3 V` clamp protection on external ADC inputs (Current, Joystick).
10. **`ICM-45686` Pin Wiring Check (`U36` in `6_layers_IOMU`):** Verify `U36` (`ICM-45686`) datasheet rules for Pins `2, 3, 7, 10, 11` (`RESV` / `AUX1_*` — left floating in `6_layers_IOMU`), wire `AP_CS` (Pin 12) to a dedicated MCU GPIO, and wire `INT2/CLKIN` (Pin 9) to an MCU timer output if hardware gyro clock sync (`CLKIN`) is desired alongside `INT1` (Pin 4) EXTI.

---

## 5. Reusable vs. Non-Reusable Footprints in `.pretty` Libraries

### 5.1 Directly Reusable Footprints
| Footprint File | Library Folder(s) | Pad Count & Geometry Verified | Target Part / Reuse Guidance |
|---|---|---|---|
| [LGA-14_L3.0-W2.5-P0.50-TL.kicad_mod](file:///home/neifui/Desktop/jetson/pcb/6_layers_IOMU/6_layers_I-easyedapro.pretty/LGA-14_L3.0-W2.5-P0.50-TL.kicad_mod) | `6_layers_I-easyedapro.pretty` | 14 SMD pads (`0.675×0.28 mm`, `P=0.50 mm`): Pads 1–4 left (`x=-1.262, y=-0.75..+0.75`), Pads 5–7 bottom (`y=+1.0125, x=-0.5..+0.5`), Pads 8–11 right (`x=+1.262, y=+0.75..-0.75`), Pads 12–14 top (`y=-1.0125, x=+0.5..-0.5`) | **`ICM-45686`** (`2.5×3.0 mm` LGA-14, `C22459454`). Geometry matches CCW 4-3-4-3 LGA-14; cross-check Pin 1 dot vs datasheet top view! |
| [CONN-SMD_1051620101.kicad_mod](file:///home/neifui/Desktop/jetson/pcb/6_layers_IOMU/6_layers_I-easyedapro.pretty/CONN-SMD_1051620101.kicad_mod) | Both `.pretty` | 15 SMD pads (`1..9` signal/DET, `2× pad 0` + `G1..G4` shield) | **Molex `105162-0001` MicroSD** (`C3177046`). Note two pads share number `"0"` (tie symbol Pin `0` to `GND`). |
| [USB-C-SMD_TYPE-C-16PIN-2MD-073.kicad_mod](file:///home/neifui/Desktop/jetson/pcb/6_layers_IOMU/6_layers_I-easyedapro.pretty/USB-C-SMD_TYPE-C-16PIN-2MD-073.kicad_mod) | Both `.pretty` | 12 SMD pads (`A1B12, A4B9, A5..A8, B8..B5, B4A9, B1A12`) + 4 oval THT shield slots (`2× pad 13, 2× pad 14`) | **16-Pin USB-C (`2MD(073)` `C2765186`)**. Directly reusable if symbol uses merged `A1B12`/`A4B9` pin names (or use stock KiCad `USB_C_Receptacle_HRO_TYPE-C-31-M-12`). |
| [CRYSTAL-SMD_4P-L3.2-W2.5-BL.kicad_mod](file:///home/neifui/Desktop/jetson/pcb/6_layers_IOMU/6_layers_I-easyedapro.pretty/CRYSTAL-SMD_4P-L3.2-W2.5-BL.kicad_mod) | Both `.pretty` | 4 SMD pads (`3.2×2.5 mm`, Pads 1 & 3 crystal, Pads 2 & 4 case GND) | **HSE Crystal** (`8/16/25 MHz` 3225 4-pad, e.g. `Y32258MEBCX` `C49158085`). |
| [SW-SMD_SHOU_TS36CA-0.6.kicad_mod](file:///home/neifui/Desktop/jetson/pcb/6_layers_IOMU/6_layers_I-easyedapro.pretty/SW-SMD_SHOU_TS36CA-0.6.kicad_mod) & [SW-SMD_HX-TS-1101-C-W.kicad_mod](file:///home/neifui/Desktop/jetson/pcb/6_layers_IOMU/6_layers_I-easyedapro.pretty/SW-SMD_HX-TS-1101-C-W.kicad_mod) | Both / `6_layers` | 4-pad `3.6×3.6 mm` / 2-pad `3×6 mm` SMD switches | **`BOOT0` / `NRST` Tactile Buttons** (`C2906288` / `C36498960`). |
| [LED-SMD_4P-L1.0-W1.0_UHD1110-FKA-CL1A13R3Q1BBQFMF3.kicad_mod](file:///home/neifui/Desktop/jetson/pcb/6_layers_IOMU/6_layers_I-easyedapro.pretty/LED-SMD_4P-L1.0-W1.0_UHD1110-FKA-CL1A13R3Q1BBQFMF3.kicad_mod) | Both `.pretty` | 4-pad `1.0×1.0 mm` RGB LED | **RGB Status LED** (`C5333730`). |
| `SOT-23-6_*`, `SOT-23-5_*`, `SOT-23-3_*`, `SMB_*`, `SOD-123_*`, `SOD-523_*`, `IND-SMD_*`, `LQFP-100_*`, `C0402..C1206`, `R0402..R0603` | Both `.pretty` | Standard SMD packages | Reusable, though **stock KiCad 10 IPC footprints** (`Package_QFP`, `Package_TO_SOT_SMD`, `Diode_SMD`, `Resistor_SMD`, `Capacitor_SMD`) have cleaner courtyards (`F.CrtYd`) and fab layers. |

### 5.2 Footprints That MUST NOT Be Reused / Are Missing
> [!CAUTION]
> **DO NOT REUSE `LGA-16_L3.0-W3.0-P0.50-BL.kicad_mod` FOR `MMC5983MA`!**
> Inspection of [LGA-16_L3.0-W3.0-P0.50-BL.kicad_mod](file:///home/neifui/Desktop/jetson/pcb/6_layers_IOMU/6_layers_I-easyedapro.pretty/LGA-16_L3.0-W3.0-P0.50-BL.kicad_mod) shows an **asymmetric `5 + 3 + 5 + 3` pad layout** (5 pads bottom/top at `y=±1.3425`, 3 pads left/right at `x=±1.3425`) specific to InvenSense `ICM-20602`. **`MMC5983MA` uses a symmetric `4 + 4 + 4 + 4` 16-pad LGA (`3.0×3.0 mm`, `0.50 mm` pitch)** — reusing the `ICM-20602` footprint will short pads and fail assembly!

- **Missing from both `.pretty` folders (must come from `libs/custom.pretty` or stock KiCad 10):**
  1. `MMC5983MA` (`LGA-16` `3.0×3.0 mm`, **symmetric `4-4-4-4`**, `0.50 mm` pitch).
  2. `BMP581` (`LGA-10` `2.0×2.0 mm`, `0.50 mm` pitch).
  3. `ICP-20100` (`LGA-10` `2.0×2.0 mm`, `0.50 mm` pitch).
  4. **JST XH2.54** vertical/horizontal THT headers (use stock KiCad 10 `Connector_JST:JST_XH_B*B-XH-A_1x*_P2.50mm_Vertical`).
  5. `XT30` / `XT60` battery input connector, CAN transceiver (`SOIC-8`), new `>=5 A` 6S synchronous buck IC, and Ideal-Diode OR-ing ICs.
