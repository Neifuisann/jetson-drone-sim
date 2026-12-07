# Architecture, Power Tree, and 100-Pin Master Specification (`rover_drone_h743`)

**Date:** 2026-12-06  
**Target Project:** `/home/neifui/Desktop/jetson/pcb/rover_drone_h743/`  
**Companion Specifications:**
- [reference_audit.md](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/docs/reference_audit.md) — Reference board extraction & 6S hazard audit (`4_layersV3` & `6_layers_IOMU`)
- [parts_pinouts.md](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/docs/parts_pinouts.md) — Verified datasheets, LCSC part numbers, [custom.kicad_sym](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/libs/custom.kicad_sym), and [custom.pretty](file:///home/neifui/Desktop/jetson/pcb/rover_drone_h743/libs/custom.pretty)

**Automated Pre-Verification Completed:**
- `100 / 100` pins of `MCU_ST_STM32H7:STM32H743VITx` verified against ST `DS12110` (`LQFP-100`), ArduPilot `STM32H743xx.py`, and PX4 NuttX `stm32h7x3xx_pinmap.h` (`0` AF mismatches).
- `16 / 16` `DMA1`/`DMA2` (`DMAMUX1`) streams + `BDMA` (`DMAMUX2`) + `SDMMC1 IDMA` compiled and verified through ArduPilot's `chibios_hwdef.py` (`HAL_WITH_BIDIR_DSHOT` active on all `8` motors, `0` DMA conflicts, `0` unassigned streams).
- `12 / 12` `EXTI` interrupt inputs assigned to strictly unique pin indices (`EXTI0, 1, 4, 5, 7, 8, 10, 11, 12, 13, 14, 15` — `0` EXTI line collisions).
- All `4` non-5V-tolerant `TT_a` pins (`PA4, PA5, PC2_C, PC3_C`) verified strictly `<= 3.30 V` (`PA4/PA5` onboard `3.30 V` SPI1; `PC2_C/PC3_C` powered from current-limited `+3V3_JOY` + `BAT54S` rail-clamped to sinking sync-buck `+3V3_MCU`, never to LDO `+3V3_SENS`).

---

## 1. System Architecture & Dual-Use Capability Summary

A single hardware assembly (`rover_drone_h743`) supports **both** target vehicles with **zero hardware rework** and **zero shared-UART compromises**:

| Subsystem | Mode A: Autonomous Warehouse Person-Following Rover (`6S` `22.2 V` `6000 mAh`) | Mode B: Quadcopter / Octocopter Flight Controller (`2S–6S` `7.4–25.2 V`) | Hardware Interface |
|---|---|---|---|
| **Primary Propulsion** | `4x` Waveshare `DDSM400` hub motors via Waveshare Direct Drive Servo Motor Driver Board (B) (`ESP32`, `115200` 8N1 JSON) | Spare Telem3 / MSP DisplayPort VTX UART | `UART5` (`PB6/PB5`, `J11`) |
| **Rotor / Servo PWM** | Optional pan-tilt gimbal / payload actuator servos (`50–400 Hz` PWM) | `8x` Bi-directional DShot (`600/1200 kHz`) + ESC Telemetry | `TIM1` (`M1..M4`, `J4`) + `TIM5` (`M5..M8`, `J5`) + `UART7` (`PE7/PE8`) |
| **Companion Computer** | Jetson Nano / RPi high-level person-tracking & route planner (`3.0 A` 5V BEC) | Jetson Nano + RealSense D430 OpenVINS VIO / Micro-XRCE-DDS (`up to 3 Mbps` w/ `RTS/CTS`) | `USART2` (`PD5/PD6/PD4/PD3` + `+5V_JETSON`, `J6`) |
| **UWB / Optical Flow** | Nooploop `FMM-A02` UWB AoA Anchor (`5.0 V` `300 mA` + `3.3 V` UART up to `921600` bps) | MicoAir `MTF-01P` Optical Flow + Rangefinder (`UART1` native) | `USART1` (`PA9/PA10` + `+5V_PERIPH`, `J9`) |
| **2D LiDAR** | `YDLIDAR S2 Pro` (`5.0 V` `300 mA`, twisted `GND`+`TX` `115200`, `M-C` push-pull TIM PWM) | Airborne 2D LiDAR (`scan_loc.py` ICP localization & obstacle avoidance) | `UART8` (`PE1/PE0`) + `TIM4_CH1` (`PD12`, `J10`) |
| **GNSS + Ext Compass** | Outdoor RTK/GNSS + external compass | Primary Drone GNSS + external compass | `USART3` (`PD8/PD9`) + `I2C1` (`PB8/PB9`, `J7`) |
| **RC Receiver** | Manual RC override /无线 E-Stop (`ELRS / CRSF / SBUS`) | Primary `ELRS / CRSF / FPort / SBUS` (HW inversion on `USART6`) | `USART6` (`PC6/PC7`, `J8`) |
| **CAN & Aux I2C** | DroneCAN smart battery / industrial CAN peripherals | DroneCAN GPS / ESC / Airspeed + `I2C2` sensor bus | `FDCAN1` (`PD1/PD0` + `TJA1051T/3`, `J12`) + `I2C2` (`PB10/PB11`, `J13`) |
| **Storage** | LiDAR route-graph & mission log storage (`20–25 MHz` 4-bit IDMA) | High-rate `8 kHz` raw gyro Blackbox / `.ulg` flight logging | `SDMMC1` 4-bit (`PC8..PC12, PD2` + `PC13` `SD_DETECT`, `J3`) |
| **Human & Safety I/O** | `2-axis` Analog Joystick (`J14`), `4x` Pushbuttons (`J15`), NC Hardware `E-Stop` + AC-Watchdog `60 V` Motor Cutoff (`J16`), `6S` Warning Lamp (`J17`), Buzzer (`J18`) | Battery `VBAT` & `CURR` sense, `5V` rail monitor, Pre-arm tone alarm (`J18`), `WS2812` RGB LED (`J19`) | `ADC1` (`PC0/PC1/PC5`), `ADC3` (`PC2_C/PC3_C`), `TIM2`, `TIM4`, `EXTI` |

---

## 2. Hierarchical Schematic Sheet Breakdown

All schematic files reside in `/home/neifui/Desktop/jetson/pcb/rover_drone_h743/` and use **KiCad 10 hierarchical sheets** with explicit sheet pins for signal buses and global power symbols (`+VBAT_RAW`, `+VBAT_PROT`, `+VBAT_SAFE`, `VBUS_USB`, `+5V_BEC`, `+5V_SYS`, `+5V_AVIONICS`, `+5V_PERIPH`, `+5V_JETSON`, `+3V3_MCU`, `+3V3_SENS`, `VDDA_3V3`, `+3V3_JOY`, `GND`).

```mermaid
flowchart TD
    ROOT["Sheet 1 (Root): rover_drone_h743.kicad_sch<br/>Top-Level Interconnect + Mounting Holes H1..H8 + Fiducials FID1..FID3"]
    S2["Sheet 2: power_protection.kicad_sch<br/>6S Fuse + LM74700/NCE6050KA Ideal Diode + SMBJ28A + LM76005 60V/5A BEC<br/>USB-C + TPS2121 5µs XCOMP MUX + PPTCs + 3V3_MCU Buck + 3V3_SENS LDO"]
    S3["Sheet 3: mcu_core_sd_usb.kicad_sch<br/>STM32H743VIT6 (U1) + 16 MHz HSE (Y1) + VCAP/VDDA Decoupling<br/>NRST/BOOT0 Buttons + MicroSD (J3) + SWD XH2.54 (J20) + Status RGB LED"]
    S4["Sheet 4: sensors_spi.kicad_sch<br/>SPI1: ICM-45686 (U2, 24 MHz + 32 kHz CLKIN)<br/>SPI2: BMP581 (U3) + ICP-20100 (U4) | SPI3: MMC5983MA (U5)"]
    S5["Sheet 5: peripherals_connectors_drivers.kicad_sch<br/>TJA1051T/3 CAN (U12) + JST XH2.54 Headers J4..J19 + Series R & ESD<br/>Joystick/Curr Clamps (+3V3_MCU) + NC E-Stop + 10kHz AC Watchdog + 4x NCE6003 60V FETs"]

    ROOT --> S2
    ROOT --> S3
    ROOT --> S4
    ROOT --> S5
    S2 -- "VBAT_ADC, 5V_SYS_ADC, VBUS_SENSE, PWR_MUX_ST, USB_D+/D-" --> S3
    S3 -- "SPI1, SPI2, SPI3, CSx, EXTIx, IMU_CLKIN" --> S4
    S3 -- "7x UART, FDCAN1, I2C1/2, TIM1/2/4/5, ADC, BTN1..4, ESTOP, WDG" --> S5
```

### Designator Allocation Across Sheets (Zero Overlap)

| Sheet File | Active ICs (`U`) | Discrete Semiconductors (`Q, D`) | Magnetics / Protection (`F, FB, L, Y`) | Connectors / Switches (`J, JP, SW, H, FID`) | Passives (`R, C`) |
|---|---|---|---|---|---|
| `rover_drone_h743.kicad_sch` | — | — | — | `H1..H8`, `FID1..FID3`, `PWR_FLAG`s | — |
| `power_protection.kicad_sch` | `U6` (`LM74700`), `U7` (`LM76005RNPR`), `U8` (`USBLC6-2SC6`), `U9` (`TPS2121RUXR`), `U10` (`TLV62569DBV`), `U11` (`LP5907MFX-3.3`) | `Q1` (`NCE6050KA`), `D1` (`custom:SMBJ28A` `1=K, 2=A`), `D2` (`SS56`), `D3, D4` (`LESD5D5.0`), `D5, D6` (Power LEDs) | `F1` (`10A`), `F2` (`1.5A PPTC`), `F3` (`3.0A PPTC`), `F4` (`5A`), `L1` (`4.7µH`), `L2` (`2.2µH`), `FB1` (`120Ω`) | `J1` (`XT60PW-M`), `J2` (`USB-C`) | `R101..R129`, `C101..C135` |
| `mcu_core_sd_usb.kicad_sch` | `U1` (`STM32H743VITx`) | `D7..D9` (Status R/G/B LEDs), `D10..D12` (`LESD5D5.0` SWD) | `Y1` (`16 MHz` 3225 4P) | `J3` (`MicroSD`), `J20` (`SWD` XH-5P), `SW1` (`NRST`), `SW2` (`BOOT0`) | `R201..R225`, `C201..C220` |
| `sensors_spi.kicad_sch` | `U2` (`ICM-45686`), `U3` (`BMP581`), `U4` (`ICP-20100`), `U5` (`MMC5983MA`) | — | — | — | `R301..R306`, `C301..C312` |
| `peripherals_connectors_drivers.kicad_sch` | `U12` (`TJA1051T-3`) | `Q2, Q3` (`NCE6003` Safety Cutoff Series Pair), `Q4` (`NCE6003` Lamp), `Q5` (`NCE6003` Buzzer), `D13..D16` (`BAT54S` clamps & WDG), `D17..D19` (`SS56` flybacks), `D20..D42` (`LESD5D5.0` ESD) | — | `J4..J19` (JST XH2.54), `JP1` (`DDSM 5V`), `JP2` (`CAN 120Ω`) | `R401..R465`, `C401..C430` |

---

## 3. Complete 100-Pin `STM32H743VIT6` (`U1`) Pin-by-Pin Table

**Symbol:** `MCU_ST_STM32H7:STM32H743VITx` | **Footprint:** `Package_QFP:LQFP-100_14x14mm_P0.5mm` | **LCSC:** `C114409`

> [!IMPORTANT]
> **5V-Tolerance & Analog Switch Rules Verified Against ST `DS12110`:**
> 1. **`PA4` (Pin 28) & `PA5` (Pin 29)** are **`TT_a` (`3.6 V` max, NOT 5V-tolerant)**: Assigned strictly to onboard `3.30 V` `ICM-45686` `IMU_CS` and `SPI1_SCK` — never routed off-board.
> 2. **`PC2_C` (Pin 17) & `PC3_C` (Pin 18)** are **`TT_a` (`3.6 V` max, `1 mA` analog-switch limit in digital mode)**: Assigned strictly to `ADC3_INP0` / `ADC3_INP1` (`JOY_X_ADC`, `JOY_Y_ADC`), powered from short-proof `+3V3_JOY` (`<= 3.24 V`) with `1 kΩ + 100 nF` RC filter + `BAT54S` clamp to **`+3V3_MCU`** (sinking sync buck — **never** tie external clamps to LDO `+3V3_SENS`!).
> 3. **All external UART / I2C / GPIO / TIM pins** use **`FT` / `FT_a` (5V-tolerant)** structures in digital mode (`PUPDR = 00` when 5V tolerance is required) protected by `22–100 Ω` series resistors and `LESD5D5.0CT1G` ESD diodes.

| Pin | KiCad Pin Name | KiCad Type | ST I/O | Schematic Net Name | Mode / STM32H7 AF | EXTI / DMA / ADC | Rover Role (Mode A) & Drone Role (Mode B) + Protection |
|---:|---|---|---|---|---|---|---|
| 1 | `PE2` | `bidirectional` | `FT` | `LED_STAT_R` | `GPIO_Output` | — | Active-low Status Red LED `D7` (`1 kΩ` to `+3V3_MCU`) |
| 2 | `PE3` | `bidirectional` | `FT` | `LED_STAT_G` | `GPIO_Output` | — | Active-low Status Green LED `D8` (`1 kΩ` to `+3V3_MCU`) |
| 3 | `PE4` | `bidirectional` | `FT` | `LED_STAT_B` | `GPIO_Output` | — | Active-low Status Blue LED `D9` (`1 kΩ` to `+3V3_MCU`) |
| 4 | `PE5` | `bidirectional` | `FT` | `IMU_CLKIN` | `TIM15_CH1` (`AF4`) / `GPIO_In` | **`EXTI5`** | `ICM-45686` Pin 9 `INT2_CLKIN`: `32.000 kHz` hardware RTC sync clock (or `EXTI5` `INT2`) |
| 5 | `PE6` | `bidirectional` | `FT` | `CAN1_SILENT` | `GPIO_Output` | — | `TJA1051T/3` Pin 8 `S` (`10 kΩ` pull-down to `GND` = Normal High-Speed mode) |
| 6 | `VBAT` | `power_in` | `PWR` | `+3V3_MCU` | Backup Power | — | Tied to `+3V3_MCU` + dedicated `100 nF` (`C201`) to `GND` |
| 7 | `PC13` | `bidirectional` | `FT` | `SD_DETECT` | `GPIO_Input` | **`EXTI13`** | MicroSD `J3.10` card-detect switch (`47 kΩ` pull-up to `+3V3_MCU`; `LOW` = inserted) |
| 8 | `PC14` | `bidirectional` | `FT` | `BTN3_IN` | `GPIO_Input` | **`EXTI14`** | **Rover:** User Button 3 (`J15.3`, active-low, `10 kΩ` PU + `1 kΩ`/`100 nF` + ESD) |
| 9 | `PC15` | `bidirectional` | `FT` | `PWR_MUX_ST` | `GPIO_Input` | Polled | `TPS2121RUXR` Pin 9 `ST` (`100 kΩ` PU to `+3V3_MCU`; `HIGH` = `IN1` BEC active, `LOW` = USB) |
| 10 | `VSS` | `power_in` | `PWR` | `GND` | Ground | — | Direct via to `In1.Cu` solid `GND` plane |
| 11 | `VDD` | `power_in` | `PWR` | `+3V3_MCU` | Digital Supply | — | `+3V3_MCU` + `100 nF` (`C202`) right at pin |
| 12 | `PH0` | `bidirectional` | `FT` | `HSE_IN` | `RCC_OSC_IN` | — | `16 MHz` SMD crystal `Y1` Pin 1 + `12 pF` C0G (`C209`) to `GND` |
| 13 | `PH1` | `bidirectional` | `FT` | `HSE_OUT` | `RCC_OSC_OUT` | — | `16 MHz` SMD crystal `Y1` Pin 3 + `12 pF` C0G (`C210`) to `GND` |
| 14 | `NRST` | `input` | `RST` | `MCU_NRST` | System Reset | — | `10 kΩ` PU to `+3V3_MCU` + `100 nF` to `GND` + `SW1` tactile reset + `22 Ω` to `J20.4` |
| 15 | `PC0` | `bidirectional` | `FT_a` | `VBAT_ADC` | `Analog` | **`ADC1_INP10`** | **Both:** `11.0 : 1` `VBAT` divider (`100 kΩ / 10.0 kΩ` 1% + `100 nF`; `0–36.30 V` range) |
| 16 | `PC1` | `bidirectional` | `FT_a` | `CURR_ADC` | `Analog` | **`ADC1_INP11`** | **Both:** Current sense (`J4.3` -> `1.0 kΩ` + `100 nF` + `BAT54S` clamp to **`+3V3_MCU`**/`GND`) |
| 17 | `PC2_C` | `bidirectional` | **`TT_a`** | `JOY_X_ADC` | `Analog` | **`ADC3_INP0`** (`BDMA`) | **Rover:** Analog Joystick X (`J14.2` -> `1.0 kΩ` + `100 nF` + `BAT54S` clamp to **`+3V3_MCU`**/`GND`) |
| 18 | `PC3_C` | `bidirectional` | **`TT_a`** | `JOY_Y_ADC` | `Analog` | **`ADC3_INP1`** (`BDMA`) | **Rover:** Analog Joystick Y (`J14.3` -> `1.0 kΩ` + `100 nF` + `BAT54S` clamp to **`+3V3_MCU`**/`GND`) |
| 19 | `VSSA` | `power_in` | `PWR` | `GND` | Analog Ground | — | Clean Kelvin return to `In1.Cu` `GND` directly under `C211..C214` |
| 20 | `VREF+` | `input` | `PWR` | `VDDA_3V3` | ADC Reference | — | `+3V3_SENS` via ferrite bead `FB1` + `1 µF` + `100 nF` to `VSSA` (`3.300 V` `<10 µVrms`) |
| 21 | `VDDA` | `power_in` | `PWR` | `VDDA_3V3` | Analog Supply | — | `+3V3_SENS` via ferrite bead `FB1` + `1 µF` + `100 nF` to `VSSA` |
| 22 | `PA0` | `bidirectional` | `FT_a` | `PWM_M5_MCU` | `TIM5_CH1` (`AF2`) | `DMA1_S1` (`BIDIR`) | **Drone:** Motor 5 / **Rover:** Aux Servo 1 (`100 Ω` series + `47 kΩ` PD -> `J5.3`) |
| 23 | `PA1` | `bidirectional` | `FT_a` | `PWM_M6_MCU` | `TIM5_CH2` (`AF2`) | `DMA1_S1` (`BIDIR`) | **Drone:** Motor 6 / **Rover:** Aux Servo 2 (`100 Ω` series + `47 kΩ` PD -> `J5.4`) |
| 24 | `PA2` | `bidirectional` | `FT_a` | `PWM_M7_MCU` | `TIM5_CH3` (`AF2`) | `DMA1_S1` (`BIDIR`) | **Drone:** Motor 7 / **Rover:** Aux Servo 3 (`100 Ω` series + `47 kΩ` PD -> `J5.5`) |
| 25 | `PA3` | `bidirectional` | `FT_a` | `PWM_M8_MCU` | `TIM5_CH4` (`AF2`) | `DMA1_S1` (`BIDIR`) | **Drone:** Motor 8 / **Rover:** Aux Servo 4 (`100 Ω` series + `47 kΩ` PD -> `J5.6`) |
| 26 | `VSS` | `passive` | `PWR` | `GND` | Ground | — | Direct via to `In1.Cu` `GND` |
| 27 | `VDD` | `power_in` | `PWR` | `+3V3_MCU` | Digital Supply | — | `+3V3_MCU` + `100 nF` (`C203`) right at pin |
| 28 | `PA4` | `bidirectional` | **`TT_a`** | `IMU_CS` | `GPIO_Output` | — | Onboard `ICM-45686` Pin 12 `~{AP_CS}` (`10 kΩ` pull-up to `+3V3_SENS`) |
| 29 | `PA5` | `bidirectional` | **`TT_a`** | `SPI1_SCK` | `SPI1_SCK` (`AF5`) | — | Onboard dedicated `24 MHz` `ICM-45686` Pin 13 `AP_SCLK` |
| 30 | `PA6` | `bidirectional` | `FT_a` | `SPI1_MISO` | `SPI1_MISO` (`AF5`) | `DMA1_S2` (Dedicated) | Onboard dedicated `24 MHz` `ICM-45686` Pin 1 `AP_SDO` |
| 31 | `PA7` | `bidirectional` | `FT_a` | `SPI1_MOSI` | `SPI1_MOSI` (`AF5`) | `DMA1_S3` (Dedicated) | Onboard dedicated `24 MHz` `ICM-45686` Pin 14 `AP_SDI` |
| 32 | `PC4` | `bidirectional` | `FT_a` | `IMU_INT1` | `GPIO_Input` | **`EXTI4`** | Onboard `ICM-45686` Pin 4 `INT1` primary gyro/accel Data-Ready interrupt |
| 33 | `PC5` | `bidirectional` | `FT_a` | `5V_SYS_ADC` | `Analog` | **`ADC1_INP8`** | **Both:** `2.0 : 1` `+5V_SYS` rail monitor (`10.0 kΩ / 10.0 kΩ` 1% + `100 nF`) |
| 34 | `PB0` | `bidirectional` | `FT_a` | `BMP581_INT` | `GPIO_Input` | **`EXTI0`** | Onboard `BMP581` (`U3` Pin 7) Data-Ready interrupt |
| 35 | `PB1` | `bidirectional` | `FT_a` | `ICP20100_INT` | `GPIO_Input` | **`EXTI1`** | Onboard `ICP-20100` (`U4` Pin 7) Data-Ready interrupt |
| 36 | `PB2` | `bidirectional` | `FT` | `SPI3_MOSI` | `SPI3_MOSI` (`AF7`) | `DMA2_S3` | Onboard `MMC5983MA` (`U5` Pin 16) `10 MHz` SPI Mode 3 MOSI |
| 37 | `PE7` | `bidirectional` | `FT` | `UART7_RX_MCU` | `UART7_RX` (`AF7`) | `DMA2_S1` | **Drone:** 4-in-1 ESC Telemetry RX (`100 Ω` + ESD from `J4.4`) |
| 38 | `PE8` | `bidirectional` | `FT` | `UART7_TX_MCU` | `UART7_TX` (`AF7`) | — | Spare ESC / Debug UART7 TX (`TP_U7TX` test pad) |
| 39 | `PE9` | `bidirectional` | `FT` | `PWM_M1_MCU` | `TIM1_CH1` (`AF1`) | `DMA1_S0` (`BIDIR`) | **Drone:** Motor 1 (`100 Ω` series + `47 kΩ` PD -> `J4.5`) |
| 40 | `PE10` | `bidirectional` | `FT` | `BTN1_IN` | `GPIO_Input` | **`EXTI10`** | **Rover:** User Button 1 (`J15.1`, active-low, `10 kΩ` PU + `1 kΩ`/`100 nF` + ESD) |
| 41 | `PE11` | `bidirectional` | `FT` | `PWM_M2_MCU` | `TIM1_CH2` (`AF1`) | `DMA1_S0` (`BIDIR`) | **Drone:** Motor 2 (`100 Ω` series + `47 kΩ` PD -> `J4.6`) |
| 42 | `PE12` | `bidirectional` | `FT` | `BTN2_IN` | `GPIO_Input` | **`EXTI12`** | **Rover:** User Button 2 (`J15.2`, active-low, `10 kΩ` PU + `1 kΩ`/`100 nF` + ESD) |
| 43 | `PE13` | `bidirectional` | `FT` | `PWM_M3_MCU` | `TIM1_CH3` (`AF1`) | `DMA1_S0` (`BIDIR`) | **Drone:** Motor 3 (`100 Ω` series + `47 kΩ` PD -> `J4.7`) |
| 44 | `PE14` | `bidirectional` | `FT` | `PWM_M4_MCU` | `TIM1_CH4` (`AF1`) | `DMA1_S0` (`BIDIR`) | **Drone:** Motor 4 (`100 Ω` series + `47 kΩ` PD -> `J4.8`) |
| 45 | `PE15` | `bidirectional` | `FT` | `BTN4_IN` | `GPIO_Input` | **`EXTI15`** | **Rover:** User Button 4 (`J15.4`, active-low, `10 kΩ` PU + `1 kΩ`/`100 nF` + ESD) |
| 46 | `PB10` | `bidirectional` | `FT` | `I2C2_SCL_MCU` | `I2C2_SCL` (`AF4`) | — | **Both:** External `I2C2` SCL (`2.2 kΩ` PU to `+3V3_MCU` + `22 Ω` + ESD -> `J13.3`) |
| 47 | `PB11` | `bidirectional` | `FT` | `I2C2_SDA_MCU` | `I2C2_SDA` (`AF4`) | — | **Both:** External `I2C2` SDA (`2.2 kΩ` PU to `+3V3_MCU` + `22 Ω` + ESD -> `J13.4`) |
| 48 | `VCAP` | `power_out` | `PWR` | `VCAP` | Core LDO Out 1 | — | `2.2 µF` 10V X7R (`<100 mΩ` ESR, `C207`) to `GND`; tied externally to Pin 73 |
| 49 | `VSS` | `passive` | `PWR` | `GND` | Ground | — | Direct via to `In1.Cu` `GND` |
| 50 | `VDD` | `power_in` | `PWR` | `+3V3_MCU` | `VDD` / `VDDLDO` | — | `+3V3_MCU` + **`4.7 µF`** (`C206`, per `AN4938`) + `100 nF` (`C204`) right at pin |
| 51 | `PB12` | `bidirectional` | `FT` | `BMP581_CS` | `GPIO_Output` | — | Onboard `BMP581` (`U3` Pin 6) `~{CSB}` (`10 kΩ` pull-up to `+3V3_SENS`) |
| 52 | `PB13` | `bidirectional` | `FT` | `SPI2_SCK` | `SPI2_SCK` (`AF5`) | — | Onboard Dual-Baro (`BMP581` + `ICP-20100`) `12 MHz` SPI2 SCK |
| 53 | `PB14` | `bidirectional` | `FT` | `SPI2_MISO` | `SPI2_MISO` (`AF5`) | `DMA2_S7` (Dedicated) | Onboard Dual-Baro (`BMP581` + `ICP-20100`) `12 MHz` SPI2 MISO |
| 54 | `PB15` | `bidirectional` | `FT` | `SPI2_MOSI` | `SPI2_MOSI` (`AF5`) | `DMA2_S3` | Onboard Dual-Baro (`BMP581` + `ICP-20100`) `12 MHz` SPI2 MOSI |
| 55 | `PD8` | `bidirectional` | `FT` | `USART3_TX_MCU` | `USART3_TX` (`AF7`) | `DMA2_S6` | **Both:** GNSS TX (`100 Ω` + ESD -> `J7.3`) |
| 56 | `PD9` | `bidirectional` | `FT` | `USART3_RX_MCU` | `USART3_RX` (`AF7`) | `DMA1_S5` (Dedicated) | **Both:** GNSS RX (`100 Ω` + ESD <- `J7.4`) |
| 57 | `PD10` | `bidirectional` | `FT` | `ICP20100_CS` | `GPIO_Output` | — | Onboard `ICP-20100` (`U4` Pin 1) `~{CSB}` (`10 kΩ` pull-up to `+3V3_SENS`) |
| 58 | `PD11` | `bidirectional` | `FT` | `ESTOP_SENSE` | `GPIO_Input` | **`EXTI11`** | **Rover:** Fail-safe NC E-Stop loop sense (`HIGH 3.02 V` = closed/safe, `LOW 0 V` = E-Stop) |
| 59 | `PD12` | `bidirectional` | `FT` | `LIDAR_PWM_MCU` | `TIM4_CH1` (`AF2`) | `DMA2_S4` | **Rover/Drone:** `YDLIDAR S2 Pro` `M-C` push-pull PWM (`100 Ω` + ESD -> `J10.5`) |
| 60 | `PD13` | `bidirectional` | `FT` | `LAMP_PWM_MCU` | `TIM4_CH2` (`AF2`) | `DMA2_S4` | **Rover:** `60 V` `NCE6003` Lamp MOSFET `Q4` gate drive (`100 Ω` + `100 kΩ` PD -> `J17`) |
| 61 | `PD14` | `bidirectional` | `FT` | `WS2812_LED_MCU` | `TIM4_CH3` (`AF2`) | `DMA2_S4` | **Both:** Addressable `WS2812` RGB LED strip DMA output (`100 Ω` + ESD -> `J19.2`) |
| 62 | `PD15` | `bidirectional` | `FT` | `WDG_KICK` | `GPIO_Output` | — | **Rover:** AC-coupled `10 kHz` charge-pump watchdog toggle driving `2.5V`-gate `NCE6003` `Q2` |
| 63 | `PC6` | `bidirectional` | `FT` | `USART6_TX_MCU` | `USART6_TX` (`AF7`) | — | **Drone/Rover:** RC Receiver `ELRS/CRSF/FPort` TX (`100 Ω` + ESD -> `J8.3`, HW invert) |
| 64 | `PC7` | `bidirectional` | `FT` | `USART6_RX_MCU` | `USART6_RX` (`AF7`) | `TIM3_CH2` alt | **Drone/Rover:** RC Receiver `ELRS/CRSF/SBUS` RX (`100 Ω` + ESD <- `J8.4`, HW invert) |
| 65 | `PC8` | `bidirectional` | `FT` | `SDMMC1_D0_MCU` | `SDMMC1_D0` (`AF12`) | `SDMMC1 IDMA` | MicroSD `DAT0` (`22 Ω` series + `47 kΩ` PU to `+3V3_MCU` -> `J3.7`) |
| 66 | `PC9` | `bidirectional` | `FT` | `SDMMC1_D1_MCU` | `SDMMC1_D1` (`AF12`) | `SDMMC1 IDMA` | MicroSD `DAT1` (`22 Ω` series + `47 kΩ` PU to `+3V3_MCU` -> `J3.8`) |
| 67 | `PA8` | `bidirectional` | `FT` | `VBUS_SENSE` | `GPIO_Input` | **`EXTI8`** | USB `VBUS_USB` presence sense (`22 kΩ / 33 kΩ` divider = `3.00 V` @ `5.0 V` + `100 nF`) |
| 68 | `PA9` | `bidirectional` | `FT` | `USART1_TX_MCU` | `USART1_TX` (`AF7`) | `DMA2_S6` | **Rover:** `FMM-A02` UWB TX / **Drone:** `MTF-01P` Flow TX (`100 Ω` + ESD -> `J9.3`) |
| 69 | `PA10` | `bidirectional` | `FT` | `USART1_RX_MCU` | `USART1_RX` (`AF7`) | `DMA1_S6` (Dedicated) | **Rover:** `FMM-A02` UWB RX / **Drone:** `MTF-01P` Flow RX (`100 Ω` + ESD <- `J9.4`) |
| 70 | `PA11` | `bidirectional` | `FT_u` | `USB_DM_MCU` | `OTG_FS_DM` (`AF10`) | USB FIFO | USB 2.0 FS `D-` (`22 Ω` -> `USBLC6-2SC6` -> `J2`, `90 Ω` diff pair) |
| 71 | `PA12` | `bidirectional` | `FT_u` | `USB_DP_MCU` | `OTG_FS_DP` (`AF10`) | USB FIFO | USB 2.0 FS `D+` (`22 Ω` -> `USBLC6-2SC6` -> `J2`, `90 Ω` diff pair) |
| 72 | `PA13` | `bidirectional` | `FT` | `SWDIO_MCU` | `JTMS-SWDIO` (`AF0`) | — | SWD Data I/O (`22 Ω` + `LESD5D5.0` -> `J20.2`) |
| 73 | `VCAP` | `power_out` | `PWR` | `VCAP` | Core LDO Out 2 | — | `2.2 µF` 10V X7R (`<100 mΩ` ESR, `C208`) to `GND`; tied externally to Pin 48 |
| 74 | `VSS` | `passive` | `PWR` | `GND` | Ground | — | Direct via to `In1.Cu` `GND` |
| 75 | `VDD` | `power_in` | `PWR` | `+3V3_MCU` | `VDD` / `VDD33USB` | — | `+3V3_MCU` + `1 µF` (`C215`) + `100 nF` (`C205`) right at pin |
| 76 | `PA14` | `bidirectional` | `FT` | `SWCLK_MCU` | `JTCK-SWCLK` (`AF0`) | — | SWD Clock (`22 Ω` + `LESD5D5.0` -> `J20.3`) |
| 77 | `PA15` | `bidirectional` | `FT` | `BUZZER_PWM_MCU` | `TIM2_CH1` (`AF1`) | Dedicated `TIM2` | **Both:** Tone Alarm / Buzzer `60 V` MOSFET `Q5` gate (`100 Ω` + `100 kΩ` PD -> `J18`) |
| 78 | `PC10` | `bidirectional` | `FT` | `SDMMC1_D2_MCU` | `SDMMC1_D2` (`AF12`) | `SDMMC1 IDMA` | MicroSD `DAT2` (`22 Ω` series + `47 kΩ` PU to `+3V3_MCU` -> `J3.1`) |
| 79 | `PC11` | `bidirectional` | `FT` | `SDMMC1_D3_MCU` | `SDMMC1_D3` (`AF12`) | `SDMMC1 IDMA` | MicroSD `DAT3` (`22 Ω` series + `47 kΩ` PU to `+3V3_MCU` -> `J3.2`) |
| 80 | `PC12` | `bidirectional` | `FT` | `SDMMC1_CK_MCU` | `SDMMC1_CK` (`AF12`) | `SDMMC1 IDMA` | MicroSD `CLK` (`22 Ω` series near Pin 80 -> `J3.5`; **NO pull-up on CLK**) |
| 81 | `PD0` | `bidirectional` | `FT` | `FDCAN1_RX` | `FDCAN1_RX` (`AF9`) | CAN Message RAM | Onboard `TJA1051T/3` (`U12` Pin 4 `RXD`, `3.3 V` `VIO` shifted) |
| 82 | `PD1` | `bidirectional` | `FT` | `FDCAN1_TX` | `FDCAN1_TX` (`AF9`) | CAN Message RAM | Onboard `TJA1051T/3` (`U12` Pin 1 `TXD`) |
| 83 | `PD2` | `bidirectional` | `FT` | `SDMMC1_CMD_MCU` | `SDMMC1_CMD` (`AF12`) | `SDMMC1 IDMA` | MicroSD `CMD` (`22 Ω` series + `47 kΩ` PU to `+3V3_MCU` -> `J3.3`) |
| 84 | `PD3` | `bidirectional` | `FT` | `USART2_CTS_MCU` | `USART2_CTS` (`AF7`) | HW Flow Ctrl | **Both:** Jetson Companion CTS (`100 Ω` + ESD <- `J6.6`) |
| 85 | `PD4` | `bidirectional` | `FT` | `USART2_RTS_MCU` | `USART2_RTS` (`AF7`) | HW Flow Ctrl | **Both:** Jetson Companion RTS (`100 Ω` + ESD -> `J6.5`) |
| 86 | `PD5` | `bidirectional` | `FT` | `USART2_TX_MCU` | `USART2_TX` (`AF7`) | `DMA2_S5` (Dedicated) | **Both:** Jetson Companion TX up to `3 Mbps` (`100 Ω` + ESD -> `J6.3`) |
| 87 | `PD6` | `bidirectional` | `FT` | `USART2_RX_MCU` | `USART2_RX` (`AF7`) | `DMA1_S4` (Dedicated) | **Both:** Jetson Companion RX up to `3 Mbps` (`100 Ω` + ESD <- `J6.4`) |
| 88 | `PD7` | `bidirectional` | `FT` | `MAG_CS` | `GPIO_Output` | — | Onboard `MMC5983MA` (`U5` Pin 4) `~{SPI_CS}` (`10 kΩ` pull-up to `+3V3_SENS`) |
| 89 | `PB3` | `bidirectional` | `FT` | `SPI3_SCK` | `SPI3_SCK` (`AF6`) | — | Onboard `MMC5983MA` (`U5` Pin 1) `10 MHz` SPI Mode 3 SCK |
| 90 | `PB4` | `bidirectional` | `FT` | `SPI3_MISO` | `SPI3_MISO` (`AF6`) | `DMA2_S6` | Onboard `MMC5983MA` (`U5` Pin 5) `10 MHz` SPI Mode 3 MISO |
| 91 | `PB5` | `bidirectional` | `FT` | `UART5_RX_MCU` | `UART5_RX` (`AF14`) | `DMA1_S7` (Dedicated) | **Rover:** `DDSM400` Driver Board (B) ESP32 RX (`100 Ω` + ESD <- `J11.4`) |
| 92 | `PB6` | `bidirectional` | `FT` | `UART5_TX_MCU` | `UART5_TX` (`AF14`) | `DMA2_S6` | **Rover:** `DDSM400` Driver Board (B) ESP32 TX (`100 Ω` + ESD -> `J11.3`) |
| 93 | `PB7` | `bidirectional` | `FT` | `MAG_INT` | `GPIO_Input` | **`EXTI7`** | Onboard `MMC5983MA` (`U5` Pin 15) Data-Ready interrupt |
| 94 | `BOOT0` | `input` | `B` | `MCU_BOOT0` | Boot Select | — | `10 kΩ` pull-down to `GND` + `1 kΩ` series via tactile `SW2` to `+3V3_MCU` |
| 95 | `PB8` | `bidirectional` | `FT` | `I2C1_SCL_MCU` | `I2C1_SCL` (`AF4`) | — | **Both:** External GPS Compass `I2C1` SCL (`2.2 kΩ` PU to `+3V3_MCU` + `22 Ω` + ESD -> `J7.5`) |
| 96 | `PB9` | `bidirectional` | `FT` | `I2C1_SDA_MCU` | `I2C1_SDA` (`AF4`) | — | **Both:** External GPS Compass `I2C1` SDA (`2.2 kΩ` PU to `+3V3_MCU` + `22 Ω` + ESD -> `J7.6`) |
| 97 | `PE0` | `bidirectional` | `FT` | `UART8_RX_MCU` | `UART8_RX` (`AF8`) | `DMA2_S0` (Dedicated) | **Rover/Drone:** `YDLIDAR S2 Pro` UART RX (`100 Ω` + ESD <- `J10.3`) |
| 98 | `PE1` | `bidirectional` | `FT` | `UART8_TX_MCU` | `UART8_TX` (`AF8`) | `DMA2_S6` | **Rover/Drone:** 2D LiDAR UART TX (`100 Ω` + ESD -> `J10.4`) |
| 99 | `VSS` | `passive` | `PWR` | `GND` | Ground | — | Direct via to `In1.Cu` `GND` |
| 100 | `VDD` | `power_in` | `PWR` | `+3V3_MCU` | Digital Supply | — | `+3V3_MCU` + `100 nF` (`C216`) right at pin |

### 3.1 Timer, Bi-Directional DShot & OS Clock Separation Audit

> [!NOTE]
> **Critical STM32H743 Silicon Trap Avoided (`TIM4_CH4`):** In STM32H743 `RM0433` Table 121 and PX4 `hw_description.h` (`dma_map_ch[3] = 0`), **`TIM4_CH4` (`PD15`/`PB9`) has NO `DMAMUX1` channel DMA request** and cannot perform per-channel input-capture Bi-directional DShot. By placing **`M1..M4` on `TIM1_CH1..4` (`PE9, PE11, PE13, PE14`)** and **`M5..M8` on `TIM5_CH1..4` (`PA0, PA1, PA2, PA3`)**, **all `8` motor outputs are non-complementary `CH1..4` channels with 100% hardware `TIMx_UP` + `TIMx_CH1..4` DMAMUX1 support** in both ArduPilot and PX4.

| Timer | Clock (`480 MHz` CPU) | Assigned Pins | Function | Firmware Conflict Check |
|---|---|---|---|---|
| **`TIM1`** | `240 MHz` (`APB2`) | `PE9, PE11, PE13, PE14` (`CH1..4`) | **Motors 1–4** (`M1..M4`) Bi-directional DShot / ESC PWM | Dedicated `DMA1_S0` (`TIM1_UP` + `CH1..4`) |
| **`TIM5`** | `240 MHz` (`APB1`, 32-bit) | `PA0, PA1, PA2, PA3` (`CH1..4`) | **Motors 5–8** (`M5..M8`) Bi-directional DShot / Aux Servo PWM | Separate from `TIM1`: allows `600 kHz` BDShot on `M1..M4` + `50 Hz` servos on `M5..M8` simultaneously |
| **`TIM4`** | `240 MHz` (`APB1`) | `PD12` (`CH1`), `PD13` (`CH2`), `PD14` (`CH3`) | `LIDAR_PWM` (`M-C`), `LAMP_PWM`, `WS2812_LED` (`TIM4_CH3` DMA) | Uses `CH1..3` only (`CH4` avoided) |
| **`TIM15`** | `240 MHz` (`APB2`) | `PE5` (`CH1`) | `ICM-45686` `CLKIN` exact `32.000 kHz` (`240 MHz / 7500`) RTC sync | Standalone timer — never disturbed by motor or buzzer rates |
| **`TIM2`** | `240 MHz` (`APB1`, 32-bit) | `PA15` (`CH1`) | Variable-frequency Buzzer / Tone Alarm (`500 Hz – 4 kHz`) | Matches `MatekH743` ArduPilot `ALARM` & PX4 `TONE_ALARM` |
| **`TIM12`** | `240 MHz` (`APB1`) | *Internal only (0 pins)* | **Reserved for ArduPilot ChibiOS System Tick (`STM32_ST_USE_TIMER 12`)** | `0` pin conflicts |
| **`TIM8`** | `240 MHz` (`APB2`) | *Internal only (0 pins)* | **Reserved for PX4 High-Resolution Timer (`HRT_TIMER`)** | `0` pin conflicts |

### 3.2 `EXTI0..EXTI15` Collision Audit (`0` Collisions)

| EXTI Line | Pin | Signal | Source | Trigger Rate / Priority |
|---:|---|---|---|---|
| `EXTI0` | `PB0` | `BMP581_INT` | Bosch `BMP581` Baro 1 DRDY | `50–240 Hz` |
| `EXTI1` | `PB1` | `ICP20100_INT` | TDK `ICP-20100` Baro 2 DRDY | `50–200 Hz` |
| `EXTI2, 3` | — | *Unused* | — | Free |
| `EXTI4` | `PC4` | `IMU_INT1` | TDK `ICM-45686` Primary FIFO/DRDY | **`1.6 – 8.0 kHz` (Highest)** |
| `EXTI5` | `PE5` | `IMU_CLKIN` | `ICM-45686` `INT2` (when not in `TIM15_CH1` `CLKIN` mode) | Optional |
| `EXTI6` | — | *Unused* | — | Free |
| `EXTI7` | `PB7` | `MAG_INT` | MEMSIC `MMC5983MA` Mag DRDY | `100–200 Hz` |
| `EXTI8` | `PA8` | `VBUS_SENSE` | USB-C VBUS plug/unplug detect | Edge |
| `EXTI9` | — | *Unused* | — | Free |
| `EXTI10` | `PE10` | `BTN1_IN` | Rover User Pushbutton 1 | Human edge (`1 ms` RC debounced) |
| `EXTI11` | `PD11` | `ESTOP_SENSE` | **Rover Fail-Safe NC Hardware E-Stop** | **Immediate falling-edge E-Stop IRQ** |
| `EXTI12` | `PE12` | `BTN2_IN` | Rover User Pushbutton 2 | Human edge (`1 ms` RC debounced) |
| `EXTI13` | `PC13` | `SD_DETECT` | MicroSD insertion switch | Edge / Polled |
| `EXTI14` | `PC14` | `BTN3_IN` | Rover User Pushbutton 3 | Human edge (`1 ms` RC debounced) |
| `EXTI15` | `PE15` | `BTN4_IN` | Rover User Pushbutton 4 | Human edge (`1 ms` RC debounced) |

---

## 4. Power Tree & Protection Schematic Design (Exact Values & Equations)

### 4.1 Complete Power & Fault-Isolation Architecture

```
 [J1: XT60PW-M] (Pad 1=GND, Pad 2=+VBAT_RAW: 2S-6S 7.4V-25.2V) ◄── also tied to J4.1 (4-in-1 ESC VBAT)
        │
        ▼
 [F1: 0451010.MRL 10A/125V NANO2 Fuse]
        │ (+VBAT_FUSED)
        ▼
 [U6: LM74700QDBVRQ1 (-65V..+60V)] + [Q1: NCE6050KA 60V/50A/8mΩ N-MOSFET (S=In, D=Out)]
        │ (+VBAT_PROT: Reverse-polarity blocked, <40mV drop @ 5A, 0.20W loss)
        ├───► [D1: custom:SMBJ28A Unidirectional TVS (Pin 1 K=+VBAT_PROT, Pin 2 A=GND; Vrwm=28.0V, Vc=45.4V)]
        ├───► [C101: 100µF 50V Low-ESR Electrolytic (ESR~0.15Ω hot-plug LC damper)] + [C102..105: 4x 10µF 50V X7R 1206]
        ├───► [R120 100kΩ / R121 10.0kΩ 1% + C125 100nF] ──► VBAT_ADC (PC0: 11.0:1, 2.291V @ 25.2V)
        ├───► [F4: 0451005.MRL 5A/125V NANO2 Fuse] ──► +VBAT_SAFE ──► J16.3 (Safety Contactor+) & J17.1 (6S Warning Lamp+)
        │
        ▼
 [U7: LM76005RNPR Sync Buck (3.5-60V op / 65V abs max >> 45.4V Vc, 5.0A, fsw=500kHz)] + [L1: 4.7µH 10A YSPI0750T-4R7M]
   (FB: R105=100kΩ / R106=24.3kΩ 1% => +5V_BEC = 5.146V; BIAS=+5V_BEC; UVLO: 100kΩ/22kΩ => ON @ 6.7V)
        │ (+5V_BEC = 5.146V, 5.0A)
        ├───► [F3: TLC-MSMD300 PPTC (Ihold=3.0A, Itrip=6.0A)] ──► +5V_JETSON ──► J6.1 (Jetson Companion 5V)
        │
        ▼ (Pin 7 IN1; PR1=20kΩ/10kΩ=1.715V > CP2 when BEC > 4.69V)
 [U9: TPS2121RUXR Seamless Power-Path MUX (2.8-22V, 4.5A, 56mΩ, 5µs XCOMP switchover, ZERO reverse backfeed)]
        ▲ (Pin 2 IN2; CP2=22kΩ/10kΩ=1.563V >= 1.06V => tFSW=5µs; ILIM = 4.09A via R118=24.9kΩ)
        │
 [J2: USB-C 16P (CC1=5.1kΩ, CC2=5.1kΩ)] ──► [U8: USBLC6-2SC6] ──► VBUS_USB ──► [22kΩ/33kΩ] ──► VBUS_SENSE (PA8)
        │
        ▼ (U9 Pins 1&8 OUT = +5V_SYS: 5.14V on Battery / 4.95V on USB, C116=47µF 16V 1206 + D3 LESD5D5.0)
        ├───► [R122 10.0kΩ / R123 10.0kΩ 1% + C126 100nF] ──► 5V_SYS_ADC (PC5: 2.0:1)
        ├───► [U12: TJA1051T/3 Pin 3 VCC (5V CAN Bus Driver)]
        ├───► [F2: SMD1812P150TF/24 PPTC (Ihold=1.5A, Itrip=3.0A < U9 4.09A ILIM)] ──► +5V_PERIPH (External XH2.54 5V)
        │
        ▼
 [D2: SS56 Schottky Hold-Up Isolator (A=+5V_SYS, K=+5V_AVIONICS)] + [C118..120: 3x 47µF 16V X5R 1206 Reservoir]
   (Blocks reverse discharge in <10ns if +5V_PERIPH is dead-shorted while F2 heats up -> ZERO MCU brownout!)
        │ (+5V_AVIONICS = 4.82V on Battery / 4.63V on USB)
        ├───► [U10: TLV62569DBVR 2.0A Sync Buck + L2 2.2µH (162kΩ/36.0kΩ 1%)] ──► +3V3_MCU (3.300V: U1, MicroSD, CAN VIO, I2C PU, ADC BAT54S Clamps)
        │                                                                               └──► [R401: 100Ω 1206 0.25W] ──► +3V3_JOY (33mA short-proof!)
        └───► [U11: LP5907MFX-3.3 250mA Ultra-Low-Noise (<10µVrms, 82dB PSRR) LDO] ──► +3V3_SENS (3.300V: ICM-45686, BMP581, ICP-20100, MMC5983MA ONLY!)
                                                                                        └──► [FB1: 120Ω@100MHz] ──► VDDA_3V3 (U1 VDDA & VREF+)
```

### 4.2 Exact Subcircuit Pin Wiring & Component Values (`Sheet 2` & `Sheet 5`)

1. **Battery Connector (`J1`), Fuse (`F1`), Ideal Diode (`U6, Q1`) & Unidirectional Surge Clamp (`D1`)**:
   - **`J1` (`AMASS_XT60PW-M`, `C98732`)**: **Pad `1` = `GND` (`-` chamfered end)**, **Pad `2` = `+VBAT_RAW` (`+` flat end)**. *(Verified against KiCad `.kicad_mod` — never swap Pads 1 & 2!)* Add `4.0 × 3.0 mm` exposed solder pads on `+VBAT_RAW` and `GND` adjacent to `J1` for optional direct wire soldering.
   - **`F1` (`0451010.MRL` `10 A / 125 V` NANO2, `C90659`)**: Pin 1 = `+VBAT_RAW`, Pin 2 = `+VBAT_FUSED`.
   - **`U6` (`Power_Management:LM74700`, `C2941042`) + `Q1` (`Transistor_FET:Q_NMOS_GDS` `NCE6050KA` `60 V`, `50 A`, `~8 mΩ`, `TO-252-2`, `C96013`)**:
     - `Q1` Pin 3 (`S`) = `+VBAT_FUSED` (body diode anode on input, cathode toward load — mandatory orientation for reverse-battery blocking!), `Q1` Pin 1 (`G`) = `VBAT_ID_GATE`, `Q1` Pin 2 (`D`, tab) = `+VBAT_PROT`.
     - `U6` Pin 6 (`ANODE`) = `+VBAT_FUSED`; Pin 1 (`VCAP`) -> `C133` (`100 nF` 50V X7R `0603`) to Pin 6 (`ANODE`); Pin 3 (`EN`) -> `R101` (`100 kΩ` `0603`) to Pin 6 (`ANODE`); Pin 2 (`GND`) = `GND`; Pin 5 (`GATE`) = `VBAT_ID_GATE`; Pin 4 (`CATHODE`) = `+VBAT_PROT`.
     - Reverse-polarity behavior: At `-25.2 V` reversed 6S LiPo, `U6` holds `V_GS(Q1) = 0 V` and `Q1` blocks `-25.2 V` (`60 V` `V_DS` rating = `2.38x` safety margin; `U6` rated `-65 V`).
   - **`D1` (`SMBJ28A` `600 W` Unidirectional TVS, symbol `custom:SMBJ28A` or stock `Device:D_Zener`, footprint `Diode_SMD:D_SMB`, `C10217` Basic)**: **Pin `1` (`K`, banded cathode pad on `D_SMB`) = `+VBAT_PROT`**, **Pin `2` (`A`, anode) = `GND`**. (`V_RWM = 28.0 V > 25.2 V` 6S; `V_BR = 31.1–34.4 V`; max surge clamp `V_C = 45.4 V @ 13.3 A`, safely **`19.6 V` below** `LM76005RNPR`'s `65 V` abs max!). *(Never use bidirectional symbol `Device:D_TVS` `1=A1, 2=A2` for unidirectional `SMBJ28A`; keep `Device:D_TVS` strictly for bidirectional `LESD5D5.0CT1G`.)*
   - **Hot-Plug Damping & Input Decoupling**: `C101 = 100 µF 50V` SMD aluminum electrolytic (`8 × 10.2 mm`, `ESR ≈ 0.15 Ω` damps cable inductance $L_{cable}$ so plug-in overshoot stays `< 28.5 V`) + `C102..C105 = 4 × 10 µF 50V X7R 1206` + `C106, C131 = 2 × 100 nF 50V X7R 0603` placed symmetrically across `U7` `PVIN` (`20..22`) and `PGND` (`24..26`).

2. **5.146 V / 5.0 A 60V Synchronous Buck BEC (`U7 = Regulator_Switching:LM76005`, `LM76005RNPR`, `C2866241` / `C470958`)**:
   - **Footprint**: `Package_DFN_QFN:Texas_RNP0030B_WQFN-30-1EP_4x6mm_P0.5mm_EP1.8x4.5mm_ThermalVias` (`3.5–60 V` continuous op / **`65 V` abs max**, integrated synchronous FETs & internal loop compensation).
   - `PVIN` (`Pins 20, 21, 22`) = `+VBAT_PROT`.
   - `PGND` (`Pins 24, 25, 26`), `AGND` (`Pins 13, 14, 15, 31` EP), and all 5 `NC_{GND}` anchor pins (`Pins 19, 27, 28, 29, 30`) = `GND` (thermal vias in `EP` Pin 31 to `In1.Cu` & `B.Cu` `GND`; hidden spacing `NC` Pins `7, 23` left unconnected).
   - `EN` (`Pin 18`) = precision UVLO midpoint: `R102 = 100 kΩ` 1% to `+VBAT_PROT`, `R103 = 22.0 kΩ` 1% to `GND` (`V_UVLO_ON ≈ 6.7 V`; `EN` rated to `65 V` abs max).
   - `BOOT` (`Pin 6`) -> **`C107 = 470 nF` (`0.47 µF`) 25V/50V X7R `0603`** to `SW` (`Pins 1..5`).
   - `SW` (`Pins 1, 2, 3, 4, 5`) -> `L1 = 4.7 µH` (`YSPI0750T-4R7M`, `I_sat = 10 A`, `C2915832`) -> `+5V_BEC`.
   - `VCC` (`Pin 8`) -> **`C108 = 2.2 µF` 16V/25V X7R `0603`** to `AGND` (`GND`).
   - `BIAS` (`Pin 9`) -> tied to **`+5V_BEC`** (`+ C109 = 100 nF` to `AGND`), powering internal gate drivers from `5.15 V` instead of `25.2 V` to cut IC thermal dissipation.
   - `SYNC/MODE` (`Pin 17`) -> tied to `VCC` (`Pin 8`) for fixed-frequency FPWM (`500 kHz` deterministic spectrum away from IMU/baro bands).
   - `RT` (`Pin 10`, TI `SNVSBK5A` Eq. 13 `RT = 38400 / (f_kHz - 14.33)`) -> **`R104 = 78.7 kΩ` 1%** (`502 kHz`; or JLCPCB Basic **`82.0 kΩ` 1% `C23254`** = `482.6 kHz`; or leave open for `400 kHz`).
   - `SS/TRK` (`Pin 11`) -> `C132 = 22 nF` 50V X7R to `AGND` (`~3 ms` soft-start).
   - `PGOOD` (`Pin 16`) -> `R107 = 100 kΩ` pull-up to `+3V3_MCU` (or `no_connect` flag).
   - `FB` (`Pin 12`, `V_FB = 1.006 V` typ): **`R105 = 100 kΩ` 1%** (`C25804` Basic) to `+5V_BEC`, **`R106 = 24.3 kΩ` 1%** (`C25995`) to quiet `AGND`:
     $$V_{5V\_BEC} = 1.006\text{ V} \times \left(1 + \frac{100}{24.3}\right) = \mathbf{5.146\text{ V}}$$
   - Output bank on `+5V_BEC`: `C110, C111, C112 = 3 × 47 µF 16V X5R 1206` (`C607993`) + `C113 = 100 nF 50V 0402`.

3. **USB-C (`J2`), ESD (`U8`) & `5 µs` `XCOMP` Seamless Power-Path Ideal-Diode MUX (`U9 = custom:TPS2121RUXR`, `C485916`)**:
   - `J2` (`TYPE-C-31-M-12`, `C165948`): `A4, A9, B4, B9` = `VBUS_RAW` -> `VBUS_USB` (`C114 = 4.7 µF 16V 0603` + `C115 = 100 nF`); **`A5 (CC1)` -> `R108 = 5.1 kΩ` 1% to `GND`**; **`B5 (CC2)` -> `R109 = 5.1 kΩ` 1% to `GND`**; `A8 (SBU1)` & `B8 (SBU2)` = `NC`; `A1, A12, B1, B12, SH` = `GND`.
   - `U8` (`Power_Protection:USBLC6-2SC6`, `C2687116`): Pin 5 (`VBUS`) = `VBUS_USB`, Pin 2 (`GND`) = `GND`, Pin 1 (`I/O1`) = `J2` `D+` (`A6/B6`), Pin 6 (`I/O1`) -> `R201 = 22 Ω` -> `PA12 (USB_DP_MCU)`, Pin 3 (`I/O2`) = `J2` `D-` (`A7/B7`), Pin 4 (`I/O2`) -> `R202 = 22 Ω` -> `PA11 (USB_DM_MCU)`.
   - `VBUS_SENSE` divider: `R110 = 22.0 kΩ` 1% from `VBUS_USB` to `VBUS_SENSE` (`PA8`), `R111 = 33.0 kΩ` 1% to `GND` + `C127 = 100 nF` (`3.00 V` @ `5.0 V`, `3.30 V` @ `5.5 V`).
   - `U9` (`TPS2121RUXR`, verified against TI `SLVSEA3F` Sec 6.5, Table 9-3 & Eq. 2):
     - Pin 7 (`IN1`) = `+5V_BEC` (`5.146 V`); Pin 2 (`IN2`) = `VBUS_USB` (`5.0 V`).
     - **Pin 3 (`CP2`) — Mandatory `XCOMP` Fast-Switchover Bias (`>= 1.06 V` for `t_FSW = 5 µs`, NOT grounded!)**: `R126 = 22.0 kΩ` 1% to `VBUS_USB` (`IN2`), `R127 = 10.0 kΩ` 1% to `GND` $\implies V_{CP2} = 1.563\text{ V}$ at `5.0 V` (`1.406 V >= 1.06 V` even at `4.50 V` min USB `VBUS`), enabling **`5 µs` `XCOMP` fast switchover** (`CP2 < 1.06 V` would force slow `100 µs` switchover!).
     - **Pin 6 (`PR1`) — BEC Priority Divider**: `R112 = 20.0 kΩ` 1% to `+5V_BEC` (`IN1`), `R113 = 10.0 kΩ` 1% to `GND` $\implies V_{PR1} = 1.715\text{ V}$ at `5.146 V` (`V_PR1 > V_CP2 = 1.563 V` whenever `+5V_BEC > 4.69 V` with `5.0 V` USB connected, and `V_PR1 > 1.06 V` whenever `+5V_BEC > 3.18 V` with USB unplugged). Switches to `VBUS_USB` in **`5 µs`** on battery unplug with **true reverse-current blocking (`0 µA` backfeed into laptop USB-C or BEC)**.
     - Pin 5 (`OV1`) & Pin 4 (`OV2`): Overvoltage lockout dividers (`R114, R116 = 47.0 kΩ` 1% to `IN1`/`IN2`; `R115, R117 = 10.0 kΩ` 1% to `GND` $\implies V_{OVLO} = 6.04\text{ V}$).
     - **Pin 10 (`ILIM`, TI `SLVSEA3F` Eq. 2 `I_LM = 65.2 / R_ILM^0.861`)**: **`R118 = 24.9 kΩ` 1% (`C25996`)** to `GND` $\implies I_{LM} = \mathbf{4.09\text{ A}}$ (`< 4.5 A` IC max, `> 3.0 A` `F2` `I_trip`).
     - Pin 11 (`SS`) -> `C117 = 22 nF` 25V X7R to `GND`.
     - Pin 9 (`ST`) -> `PWR_MUX_ST` (`PC15`, `R119 = 100 kΩ` pull-up to `+3V3_MCU`).
     - Pins 1 & 8 (`OUT`) = **`+5V_SYS`** (**`C116 = 47 µF 16V X5R 1206` (`C607993`)** + `C134 = 100 nF` + `D3 = LESD5D5.0CT1G` to `GND`; `< 0.32 V` droop during `5 µs` switchover at `3 A`!).

4. **PPTC Polyfuses, Hold-Up Isolation, Dual `3.30 V` Rails & External ADC Clamp Rule**:
   - **`+5V_JETSON`**: `+5V_BEC` -> `F3` (`TLC-MSMD300`, `I_hold = 3.0 A`, `I_trip = 6.0 A`, `C262035`) -> `+5V_JETSON` (`C128 = 47 µF 16V 1206` at `J6.1`).
   - **`+5V_PERIPH`**: `+5V_SYS` -> `F2` (`SMD1812P150TF/24`, `I_hold = 1.5 A`, `I_trip = 3.0 A`, `C32404`) -> `+5V_PERIPH` (`C129 = 22 µF 16V 0805` + `22 µF` local at `J9` UWB & `J10` LiDAR).
   - **`+5V_AVIONICS` Hold-Up Reservoir**: `+5V_SYS` -> `D2` (`SS56` Schottky `C2848693`, `A = +5V_SYS`, `K = +5V_AVIONICS`) -> `C118, C119, C120 = 3 × 47 µF 16V X5R 1206` (`C607993`). Even if an external `5V_PERIPH` cable is dead-shorted to `GND`, `D2` blocks reverse discharge in `<10 ns` while `U9` caps current at `4.09 A` (`< 5.0 A` BEC rating) until `F2` trips, holding `+3V3_MCU` & `+3V3_SENS` 100% glitch-free.
   - **`+3V3_MCU` (`U10 = TLV62569DBVR`, `2.0 A` Sync Buck, `C141836`)**: Pin 4 (`VIN`) & Pin 1 (`EN`) = `+5V_AVIONICS` (`C121 = 10 µF 16V 0805`), Pin 2 (`GND`) = `GND`, Pin 3 (`SW`) -> `L2 = 2.2 µH` (`TMPC0302H-2R2MG`, `C305199`) -> `+3V3_MCU` (`C122 = 22 µF 10V 0805` + `D4 = LESD5D5.0CT1G`), Pin 5 (`FB`, `0.600 V` ref): `R124 = 162 kΩ` 1% to `+3V3_MCU`, `R125 = 36.0 kΩ` 1% to `GND` $\implies V_{3V3\_MCU} = \mathbf{3.300\text{ V}}$.
   - **External ADC Rail Clamps (`D13..D15 = Diode:BAT54S`)**: On `CURR_ADC` (`PC1`), `JOY_X_ADC` (`PC2_C`), and `JOY_Y_ADC` (`PC3_C`), wire `BAT54S` `Pin 1 (A) = GND`, `Pin 3 (COM) = ADC pin` (after `1.0 kΩ` series resistor), and **`Pin 2 (K) = +3V3_MCU` (NEVER `+3V3_SENS`!)**. Because `TLV62569DBVR` is a synchronous buck (actively sinks reverse current) with `>100 mA` MCU load + `D4` clamp, an accidental `25.2 V` short onto `CURR_IN` (`21.6 mA` through `1 kΩ`) is safely absorbed by `+3V3_MCU` (`V_pin < 3.55 V < 3.60 V` `TT_a` limit) without ever touching the non-sinking `LP5907` `+3V3_SENS` sensor rail!
   - **`+3V3_SENS` (`U11 = LP5907MFX-3.3`, `250 mA`, `<10 µVrms`, `C80670`)**: Pin 1 (`IN`) & Pin 3 (`EN`) = `+5V_AVIONICS` (`C123 = 1 µF 16V 0402`), Pin 2 (`GND`) = `GND`, Pin 4 (`NC`) = `no_connect`, Pin 5 (`OUT`) = **`+3V3_SENS`** (`C124 = 4.7 µF 10V X7R 0603` + `C130 = 1 µF 0402`) — strictly isolated to onboard SPI sensors (`U2..U5`) and `VDDA_3V3` (`FB1 = 120 Ω @ 100 MHz`).

5. **Rover Fail-Safe NC E-Stop + `10 kHz` AC-Coupled Watchdog + `2.5V`-Gate `60 V` `NCE6003` Drivers (`Sheet 5`)**:
   - **NC E-Stop Loop (`J16.1 -> J16.2`)**: `+5V_PERIPH` -> `R430 = 470 Ω` -> `J16.1 (ESTOP_OUT)`. Return `J16.2 (ESTOP_IN)` -> `D35 (LESD5D5.0)` to `GND` + divider `R431 = 10.0 kΩ` (to `ESTOP_SENSE` `PD11`) / `R432 = 15.0 kΩ` (to `GND`) + `C415 = 100 nF` (`3.02 V` when NC switch closed; `0.00 V` immediately if pressed or unplugged).
   - **Dual-Series Fail-Safe Motor-Cutoff (`Q2, Q3 = 2x NCE6003` `60 V / 3.0 A`, `V_GS(th) = 1.0–2.0 V`, **`2.5 V`-gate-rated**, SOT-23 `1=G, 2=S, 3=D`, `C112351`; `SQ2364EES-T1_GE3` alt)**:
     - Bottom FET `Q3` (Hardware E-Stop Interlock): Pin 2 (`S`) = `GND`, Pin 1 (`G`) = `ESTOP_SENSE` (`3.02 V`) via `R433 = 100 Ω` (`0 µs` firmware-independent hardware cutoff when E-Stop opens!), Pin 3 (`D`) = `CUT_MID`.
     - Top FET `Q2` (AC-Coupled MCU Watchdog): Pin 2 (`S`) = `CUT_MID`, Pin 3 (`D`) = `CUTOFF_DRAIN` (`J16.4`, protected by flyback `D17 = SS56` `Anode = J16.4`, `Cathode = J16.3 +VBAT_SAFE`), Pin 1 (`G`) = `WDG_GATE`.
     - **`10 kHz` AC Watchdog Pump (`< 50 ms` Fail-Safe Release)**: `PD15 (WDG_KICK)` (`10 kHz` toggle) -> series `C416 = 100 nF` (`R_pump = 1 / (10 kHz × 100 nF) = 1.0 kΩ`; blocks both stuck-LOW `0 V` and stuck-HIGH `3.3 V` MCU hangs!) -> `D16 (Diode:BAT54S)` **Pin 3 (`COM`)**; `D16` **Pin 1 (`A`) = `GND`**; `D16` **Pin 2 (`K`) = `WDG_GATE`** with **`C417 = 470 nF`** || `R434 = 100 kΩ` bleed to `GND` ($V_{GATE} \approx \mathbf{2.77\text{ V}} > 2.50\text{ V}$ rated gate drive when toggling at `10 kHz`; $\tau = 47.0\text{ ms} \implies$ decays below `1.00 V` in **`47.9 ms < 80 ms`** if MCU stops toggling!).
   - **Warning Lamp (`Q4 = NCE6003`) & Buzzer (`Q5 = NCE6003`)**:
     - `Q4`: `S = GND`, `G` = `PD13 (LAMP_PWM_MCU)` via `100 Ω` + `100 kΩ` PD, `D = LAMP_DRAIN` (`J17.2`) + `D18 = SS56` flyback to `J17.1 (+VBAT_SAFE)`.
     - `Q5`: `S = GND`, `G` = `PA15 (BUZZER_PWM_MCU)` via `100 Ω` + `100 kΩ` PD, `D = BUZZ_DRAIN` (`J18.2`) + `D19 = SS56` flyback to `J18.1 (+5V_PERIPH)`.

---

## 5. Complete External Connector & JST XH2.54 Pinout Table (`J1..J20`)

All peripheral connectors use **vertical shrouded `JST XH` (`2.50 mm` / XH2.54 family)** stock KiCad 10 footprints (`Connector_JST:JST_XH_B*B-XH-A_1x*_P2.50mm_Vertical`) with dual-role silkscreen legends printed on `F.SilkS`.

| Ref | Silkscreen Label (`Rover / Drone`) | Connector MPN & Footprint | LCSC | Pin-by-Pin Net Assignment (`1 .. N`) | Series R / ESD / Jumper Notes |
|---|---|---|---|---|---|
| **`J1`** | `BAT 2S-6S (7-26V)` | `AMASS_XT60PW-M_1x02_P7.20mm_Horizontal` | `C98732` | **`1: GND (-)`**, **`2: +VBAT_RAW (+)`** | **Pad 1 = `-`! Pad 2 = `+`!** Feeds `10 A` fuse `F1` |
| **`J2`** | `USB-C DFU/MAV` | `USB_C_Receptacle_HRO_TYPE-C-31-M-12` | `C165948` | `VBUS, D+/D-, CC1(5.1k), CC2(5.1k), GND` | `USBLC6-2SC6` + `TPS2121` OR-ing (`0` backfeed) |
| **`J3`** | `SD ROUTE/LOG` | `microSD_HC_Hirose_DM3AT-SF-PEJM5` | `C114218` | `1:D2, 2:D3, 3:CMD, 4:+3V3_MCU, 5:CLK, 6:GND, 7:D0, 8:D1, 9:GND, 10:SD_DETECT, SH:GND` | `22 Ω` series (`D0..3, CMD, CLK`), `47 kΩ` PU (`D0..3, CMD, DET`) |
| **`J4`** | `ESC1 M1-M4` | `JST_XH_B8B-XH-A` (`8-pin`) | `C158017` | `1:+VBAT_RAW, 2:GND, 3:CURR_IN, 4:ESC_TELEM(PE7), 5:M1(PE9), 6:M2(PE11), 7:M3(PE13), 8:M4(PE14)` | `100 Ω` + `47 kΩ` PD on `M1..4`; `1 kΩ+100 nF+BAT54S(+3V3_MCU)` on `CURR_IN` |
| **`J5`** | `AUX / M5-M8` | `JST_XH_B6B-XH-A` (`6-pin`) | `C144397` | `1:+5V_PERIPH, 2:GND, 3:M5(PA0), 4:M6(PA1), 5:M7(PA2), 6:M8(PA3)` | `100 Ω` + `47 kΩ` PD on `M5..8` (`TIM5` BDShot / 5V Servo rail) |
| **`J6`** | `JETSON / COMP` | `JST_XH_B6B-XH-A` (`6-pin`) | `C144397` | `1:+5V_JETSON(3A), 2:GND, 3:U2_TX(PD5), 4:U2_RX(PD6), 5:U2_RTS(PD4), 6:U2_CTS(PD3)` | Dedicated `3.0 A` PPTC `F3`; `100 Ω` + `LESD5D5.0` on all 4 lines |
| **`J7`** | `GPS + I2C1 MAG` | `JST_XH_B6B-XH-A` (`6-pin`) | `C144397` | `1:+5V_PERIPH, 2:GND, 3:U3_TX(PD8), 4:U3_RX(PD9), 5:I2C1_SCL(PB8), 6:I2C1_SDA(PB9)` | `100 Ω` (`UART3`), `22 Ω` + `2.2 kΩ` PU (`I2C1`), `LESD5D5.0` |
| **`J8`** | `RC ELRS/SBUS` | `JST_XH_B4B-XH-A` (`4-pin`) | `C144395` | `1:+5V_PERIPH, 2:GND, 3:U6_TX(PC6), 4:U6_RX(PC7)` | Hardware TX/RX inversion on `USART6`; `100 Ω` + `LESD5D5.0` |
| **`J9`** | `UWB / FLOW U1` | `JST_XH_B4B-XH-A` (`4-pin`) | `C144395` | `1:+5V_PERIPH, 2:GND, 3:U1_TX(PA9), 4:U1_RX(PA10)` | Local `22 µF` for `FMM-A02` UWB `300 mA` burst; `100 Ω` + ESD |
| **`J10`** | `2D LIDAR U8+PWM` | `JST_XH_B5B-XH-A` (`5-pin`) | `C157991` | `1:+5V_PERIPH, 2:GND, 3:U8_RX(PE0), 4:U8_TX(PE1), 5:LIDAR_PWM(PD12)` | `Pin 2 GND` adjacent to `Pin 3 RX` for twisted pair (`docs/lidar.md`) |
| **`J11`** | `DDSM400 / U5` | `JST_XH_B4B-XH-A` (`4-pin`) | `C144395` | `1:5V_DDSM_OPT, 2:GND, 3:U5_TX(PB6), 4:U5_RX(PB5)` | **`JP1` (`SolderJumper-2_Open`)** isolates `Pin 1` from `+5V_PERIPH` by default! |
| **`J12`** | `DRONECAN1` | `JST_XH_B4B-XH-A` (`4-pin`) | `C144395` | `1:+5V_PERIPH, 2:CAN_H, 3:CAN_L, 4:GND` | `TJA1051T/3` (`3.3V VIO`) + `JP2` (`120 Ω` term jumper) + `LESD5D5.0` |
| **`J13`** | `I2C2 AUX` | `JST_XH_B4B-XH-A` (`4-pin`) | `C144395` | `1:+5V_PERIPH, 2:GND, 3:I2C2_SCL(PB10), 4:I2C2_SDA(PB11)` | `2.2 kΩ` PU to `+3V3_MCU` + `22 Ω` series + `LESD5D5.0` |
| **`J14`** | `ROVER JOYSTICK` | `JST_XH_B4B-XH-A` (`4-pin`) | `C144395` | `1:+3V3_JOY, 2:JOY_X(PC2_C), 3:JOY_Y(PC3_C), 4:GND` | `+3V3_JOY` via `100 Ω 1206`; `1 kΩ+100 nF` + `BAT54S` to **`+3V3_MCU`** |
| **`J15`** | `ROVER BTN 1-4` | `JST_XH_B5B-XH-A` (`5-pin`) | `C157991` | `1:BTN1(PE10), 2:BTN2(PE12), 3:BTN3(PC14), 4:BTN4(PE15), 5:GND` | Active-low to `GND`; `10 kΩ` PU + `1 kΩ`/`100 nF` debounce + ESD |
| **`J16`** | `ESTOP & CUTOFF` | `JST_XH_B5B-XH-A` (`5-pin`) | `C157991` | `1:ESTOP_OUT, 2:ESTOP_IN, 3:+VBAT_SAFE, 4:CUTOFF_DRAIN, 5:GND` | Pins `1-2`: NC E-Stop; Pins `3-4`: `6S` Contactor (`2x NCE6003` + `SS56`) |
| **`J17`** | `WARN LAMP (6S)` | `JST_XH_B2B-XH-A` (`2-pin`) | `C158012` | `1:+VBAT_SAFE(F4 5A), 2:LAMP_DRAIN(Q4)` | `60 V / 3.0 A` `2.5V`-gate `NCE6003` PWM/strobe + `SS56` flyback |
| **`J18`** | `BUZZER (5V)` | `JST_XH_B2B-XH-A` (`2-pin`) | `C158012` | `1:+5V_PERIPH, 2:BUZZ_DRAIN(Q5)` | `60 V` `NCE6003` driven by `PA15 (TIM2_CH1)` + `SS56` flyback |
| **`J19`** | `RGB LED STRIP` | `JST_XH_B3B-XH-A` (`3-pin`) | `C144394` | `1:+5V_PERIPH, 2:WS2812_DIN(PD14), 3:GND` | `TIM4_CH3` DMA NeoPixel output (`100 Ω` + `LESD5D5.0`) |
| **`J20`** | `SWD DEBUG` | `JST_XH_B5B-XH-A` (`5-pin`) | `C157991` | `1:+3V3_SWD, 2:SWDIO(PA13), 3:SWCLK(PA14), 4:NRST, 5:GND` | `22 Ω` on `+3V3_SWD`, `SWDIO`, `SWCLK`, `NRST` + `LESD5D5.0` |

---

## 6. 4-Layer PCB Stackup, Mechanical Geometry & Layout Rules

### 6.1 4-Layer Impedance-Controlled Stackup (`JLCPCB JLC04161H-7628`, `1.60 mm` Total)

| Layer | KiCad Name | Copper Weight | Dielectric Below | Plane / Routing Assignment |
|---|---|---|---|---|
| **L1 (Top)** | `F.Cu` | `1.0 oz` (`35 µm`) | `7628` Prepreg **`0.2104 mm`** (`ε_r = 4.4`) | All SMD ICs, sensors, connectors, `90 Ω` USB diff pair, short `SPI1/2/3` & `SDMMC1` traces, stitched `GND` pour |
| **L2 (Inner 1)** | **`In1.Cu`** | `0.5 oz` (`17.5 µm`) | FR-4 Core **`1.065 mm`** (`ε_r = 4.6`) | **100% Solid Unbroken `GND` Plane** (zero trace splits under `U1`, `U2..U5`, `USB`, or `SDMMC1`) |
| **L3 (Inner 2)** | **`In2.Cu`** | `0.5 oz` (`17.5 µm`) | `7628` Prepreg **`0.2104 mm`** (`ε_r = 4.4`) | **Split Power Pours** (`>= 0.40 mm` clearance): `+3V3_MCU` (center/east), isolated `+3V3_SENS` island (IMU/Baro/Mag), `+5V_BEC`/`+5V_SYS`/`+5V_PERIPH`/`+5V_JETSON` (`>= 2.5 mm` wide corridors), `+VBAT_PROT` (SW corner only) |
| **L4 (Bottom)** | `B.Cu` | `1.0 oz` (`35 µm`) | Solder Mask | Secondary low-speed UART/GPIO crossings + stitched `GND` pour (`1.5 mm` perimeter via fence) |

### 6.2 Board Outline & Dual Mounting-Hole Coordinates

- **Board Outline (`Edge.Cuts`)**: **`60.00 mm × 60.00 mm`** square (`R = 3.00 mm` corner fillets), centered at KiCad sheet coordinate **`(130.00, 100.00) mm`** (`X: 100.00 .. 160.00 mm`, `Y: 70.00 .. 130.00 mm`). Forward vehicle `+X_body` arrow on `F.SilkS` points **North (`-Y_kicad`, toward `Y = 70.00 mm`)**.
- **Inner Drone Flight-Controller Mounting Square (`30.50 mm × 30.50 mm`, M3)**:
  - Footprint: `MountingHole:MountingHole_3.2mm_M3` (`3.20 mm` drill, `6.00 mm` copper/component keepout annulus for M3 standoffs or silicone anti-vibration grommets).
  - `H1` (NW): Center-rel `(-15.25, -15.25) mm` | KiCad `(114.75, 84.75) mm`
  - `H2` (NE): Center-rel `(+15.25, -15.25) mm` | KiCad `(145.25, 84.75) mm`
  - `H3` (SW): Center-rel `(-15.25, +15.25) mm` | KiCad `(114.75, 115.25) mm`
  - `H4` (SE): Center-rel `(+15.25, +15.25) mm` | KiCad `(145.25, 115.25) mm`
- **Outer Warehouse-Rover Chassis Mounting Square (`52.00 mm × 52.00 mm`, M3, `4.00 mm` edge inset)**:
  - Footprint: `MountingHole:MountingHole_3.2mm_M3` (non-plated mechanical holes to prevent chassis ground-loop currents near `MMC5983MA`; use **nylon or brass M3 hardware at `H6` NE**).
  - `H5` (NW): Center-rel `(-26.00, -26.00) mm` | KiCad `(104.00, 74.00) mm`
  - `H6` (NE): Center-rel `(+26.00, -26.00) mm` | KiCad `(156.00, 74.00) mm`
  - `H7` (SW): Center-rel `(-26.00, +26.00) mm` | KiCad `(104.00, 126.00) mm`
  - `H8` (SE): Center-rel `(+26.00, +26.00) mm` | KiCad `(156.00, 126.00) mm`

### 6.3 Floorplan, High-Speed Routing & Sensor Keepout Rules

1. **Center IMU Placement (`U2 = ICM-45686`)**: Place `U2` at the exact geometric center **`(130.00, 100.00) mm`** (`(0, 0)` of the `30.50 × 30.50 mm` M3 drone square) to eliminate angular-acceleration lever-arm bias, with `U1` (`STM32H743VIT6`) immediately adjacent (`(130.00, 109.50) mm`, rotated so Pins 28–32 `PA4..PC4` face North toward `U2`, keeping `24 MHz` `SPI1` traces **`< 12 mm`** on `F.Cu` with zero vias).
2. **`MMC5983MA` (`U5`) Magnetic Isolation (`59.5 mm` Separation)**:
   - Place `U5` (`MMC5983MA`) in the **North-East quiet corner at `(151.00, 79.00) mm`** (`(+21, -21) mm` from center).
   - Place high-current power entry (`J1` `XT60PW-M`, `F1`, `Q1`, `U7` `LM76005RNPR`, `L1` `4.7 µH 10 A` inductor) in the **South-West corner around `(108.00, 118.00) mm`** (`(-22, +18) mm` from center), yielding **`58.2 mm` Euclidean separation (`>> 15 mm` requirement)**.
   - Maintain a **`10.0 mm` radius high-current & ferromagnetic keepout** around `U5`: zero `+VBAT` or `+5V_BEC` pours/traces on any layer in the NE quadrant; only `< 5 mA` `+3V3_SENS` and `SPI3` traces enter `U5`, with `C310` (`10 µF` non-magnetic/low-ESR ceramic on Pin 10 `CAP`) placed `< 1.0 mm` from `U5` Pins 9–11.
3. **Dual Barometer (`U3 = BMP581`, `U4 = ICP-20100`) Layout Rules**:
   - Place `U3` and `U4` side-by-side in a thermally stable zone (`(139.00, 98.00) mm` and `(139.00, 102.00) mm`, `> 20 mm` away from `U7`/`Q1` heat sources and shielded from direct LED light).
   - **Mandatory Under-Body Keepout**: Place **NO copper traces, NO copper pours, NO vias, and NO solder mask directly underneath the `2.0 × 2.0 mm` bodies of `BMP581` and `ICP-20100` on `F.Cu`**, preventing PCB reflow thermo-mechanical stress drift per Bosch `BST-BMP581-DS004-13`.
4. **`90 Ω` USB 2.0 Differential Pair (`USB_DM` / `USB_DP`)**:
   - Route on `F.Cu` referenced to unbroken `In1.Cu` (`h = 0.2104 mm`): **`W = 0.23 mm`, `S = 0.15 mm`** (`Z_diff = 90.2 Ω`), intra-pair length mismatch **`<= 0.50 mm`**, total length **`<= 30 mm`**, passing straight through `U8` (`USBLC6-2SC6`) pads without stubs.
5. **`24 MHz` `SPI1`, `12 MHz` `SPI2/3` & `25 MHz` `SDMMC1` Integrity**:
   - Single-ended `50 Ω` trace width `W = 0.25–0.36 mm` over unbroken `In1.Cu` `GND`, `>= 3W` spacing from `SCK`/`SDMMC1_CK` to adjacent signals, series `22 Ω` damping resistors on `SDMMC1` placed `< 3.0 mm` from `U1` Pins 65–66 & 78–83, and `16 MHz` crystal `Y1` enclosed by a stitched `GND` guard ring `< 4.0 mm` from `U1` Pins 12–13 with zero signal traces crossing underneath on any layer.
6. **Power Trace / Copper Widths (`1 oz` Outer, `ΔT < 10 °C`)**:
   - `+VBAT_RAW` / `+VBAT_FUSED` / `+VBAT_PROT` (`up to 6 A` peak): **`>= 3.0 mm`** copper polygon (`F.Cu` + `B.Cu` stitched with `8x` `0.4 mm` vias).
   - `+5V_BEC` / `+5V_SYS` (`5.0 A`): **`>= 2.5 mm`** polygon; `+5V_JETSON` (`3.0 A`): **`>= 1.8 mm`**; `+5V_PERIPH` (`1.5 A`): **`>= 1.0 mm`**; `+3V3_MCU` (`2.0 A`): **`>= 1.2 mm`**. Keep the `LM76005RNPR` hot switching loop (`C102..106` -> `U7.PVIN(20..22)` -> `U7.SW(1..5)` -> `L1` -> `C110..112` -> `U7.PGND(24..26)`) symmetrical and compact (`< 8 × 8 mm`) on `F.Cu`.

---

## 7. Verification Status (What Was & Was Not Verified)

- **Verified:**
  - All `100` pins of `STM32H743VIT6` (`MCU_ST_STM32H7:STM32H743VITx`) checked programmatically (`verify_pinmap.py`) against ST `DS12110` (`FT`/`TT_a`), ArduPilot `STM32H743xx.py`, and PX4 `stm32h7x3xx_pinmap.h`.
  - Complete `hwdef.dat` compiled through ArduPilot `chibios_hwdef.py` (`0` errors, `16/16` DMA streams resolved, `8`-ch `HAL_WITH_BIDIR_DSHOT` active, `TIM12` & `TIM8` preserved).
  - Every custom and stock KiCad 10 symbol/footprint name and pin number cross-checked directly against `/usr/share/kicad/` and `/home/neifui/Desktop/jetson/pcb/rover_drone_h743/libs/`.
- **Not Verified Yet:**
  - Schematic ERC (`kicad-cli sch erc`) and routed 4-layer PCB DRC (`kicad-cli pcb drc`) — to be executed in Phase 2 once `.kicad_sch` and `.kicad_pcb` files are authored from this specification.
  - Physical bench/flight testing on fabricated PCBA.
