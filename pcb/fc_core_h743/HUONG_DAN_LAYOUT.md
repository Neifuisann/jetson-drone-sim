# Machimito (FC Core H743): bo lõi và quy tắc layout

Bản v0.9c (v0.9b vẽ lại chữ in, mạch không đổi; v0.9b là v0.9 cộng pad D_SMF cho D1, D2, D8; v0.9 đổi khe thẻ, nút, cầu chì, TVS sang loại mua được ở Taobao và thegioiic; v0.8 thay TPD4F003 vì không mua được; v0.7 bỏ nút RESET, tên in trên bo là Machimito; v0.6 thêm chống tĩnh điện và lọc nhiễu ở mọi cổng dùng khi bay, gộp điện trở; số đo mô phỏng ở [KIEM_THU.md](KIEM_THU.md)), 2026-12-26. Mở `fc_core_h743.kicad_pro` bằng KiCad 10. Bo **chưa đặt làm, chưa đo thật**.
Mới kiểm tra bằng phần mềm: ERC 0 lỗi, DRC 0 lỗi, 0 đường chưa nối, còn 2 cảnh báo nét in lụa của
cổng USB chạm mép bo (vô hại).

## Bo gồm những gì

| Mục | Chọn | Vì sao |
|---|---|---|
| Kích thước | 77 x 55 mm, 4 lỗ M3 cách mép 4 mm | 14 đầu cắm xếp quanh mép; Pixhawk 6C dài 84,8 mm |
| MCU | STM32H743VIT6, LQFP-100 | Cùng dòng H743 với Pixhawk 6C, hàn tay được |
| Sơ đồ chân | Theo PX4 `fmu-v6c` | Để sau này viết board PX4 dễ hơn |
| Nguồn vào | USB-C hoặc POWER1 (5 V) | 2 con LM66100, không đẩy ngược; hai nguồn gần bằng áp thì lấy POWER1 |
| 3,3 V | Buck TLV62569, 2 A | Đã dùng ở `rover_drone_h743` |
| IMU 1 | LSM6DSV16X, khoảng 3,6 USD | Nhiễu gyro 2,8 mdps/√Hz, ngang ICM-42688-P (khoảng 20 USD ở LCSC); PX4 có driver |
| IMU 2 | BMI088, khoảng 6,8 USD | Nhiễu cao hơn (14 mdps/√Hz) nhưng dải gia tốc ±24 g, chịu rung tốt; khác hãng với IMU 1 |
| Khí áp kế | BMP581, khoảng 2,8 USD | Bạn chọn; PX4 có driver |
| La bàn | MMC5983MA, khoảng 2,1 USD | Bạn chọn; nhiễu 0,4 mG, PX4 có driver |
| Nguồn cảm biến | LP5907-3.3 riêng (`3V3_SENS`), lấy từ 5 V | Nhiễu của buck không vào cảm biến; MCU tắt/bật được để khởi động lại cả bốn chip |
| Đầu nối | JST-GH 1,25 mm, nằm ngang | Loại Pixhawk dùng, có ngàm khóa; mỗi chân chịu cỡ 1 A |
| CAN | 2 con TJA1051T/3 | 5 V phía bus, 3,3 V phía MCU |
| Lọc và chống tĩnh điện | 12 cặp TPD4E05U06 + dãy 4x100 ohm, D6-D8, FB2 | Thay TPD4F003 (JLCPCB còn 5 con, Taobao không có) |
| Thẻ nhớ | microSD, khe MiSD-PP-9P-V2 (đẩy-đẩy), SDMMC2 4 bit | PX4 cần thẻ để ghi log |

## Các cổng

Tên chân in sát từng chân ở mặt trên và lặp lại ở mặt dưới. Chân 1 là chân đầu tiên trong bảng. TX/RX nhìn từ phía bo:
TX của bo nối vào RX của thiết bị.

| Cổng | Chân 1 tới chân cuối | Chân MCU | PX4 `fmu-v6c` |
|---|---|---|---|
| POWER1, 6 chân | 5V, 5V, CUR, VOL, GND, GND | PC4, PC5 | pin 1 |
| ESC1, 8 chân | BAT, GND, CUR, TLM, M1, M2, M3, M4 | PB1 (áp), PA2 (dòng), PE0, PA8, PE11, PE13, PE14 | pin 2, UART8 RX, motor 1-4 |
| ESC2, 8 chân | NC, GND, CUR, TLM, M5, M6, M7, M8 | PC0 (dòng), PE0, PD14, PD15, PA0, PA1 | motor 5-8; PC0 phải khai báo thêm |
| GPS, 6 chân | 5V, TX, RX, SCL, SDA, GND | PB6, PA10, PB8, PB7 | GPS1 (`ttyS0`), I2C1 |
| TELEM1, 4 chân | 5V, TX, RX, GND | PE8, PE7 | `ttyS5` |
| TELEM2, 4 chân | 5V, TX, RX, GND | PC12, PD2 | `ttyS3` |
| TELEM3, 4 chân | 5V, TX, RX, GND | PD5, PA3 | `ttyS1` |
| UART4, 4 chân | 5V, TX, RX, GND | PC10, PC11 | phải khai báo thêm |
| RC, 4 chân | 5V, TX, RX, GND | PC6, PC7 | USART6, phải khai báo thêm; dùng cho ELRS/CRSF |
| I2C, 4 chân | 5V, SCL, SDA, GND | PB10, PB11 | I2C2 |
| CAN1, CAN2, 4 chân | 5V, H, L, GND | PD1/PD0, PB13/PB5 | CAN1, CAN2 |
| DEBUG, 6 chân | 3V3, TX, RX, DIO, CLK, GND | PD8, PD9, PA13, PA14 | console, SWD |
| microSD | | PD6, PD7, PB14, PB15, PB3, PB4 | SDMMC2 |

- **Thứ tự chân ESC mỗi hãng một kiểu.** Ví dụ Airbot Fenix để GND trước BAT. Trước khi cắm, đo thông mạch từng dây: nếu
  dây BAT rơi vào chân M1 hay TLM thì áp pin sẽ phá MCU. Chưa tìm được bảng chân chính thức của ESC MicoAir 70A.
- BAT ở cổng ESC1 **chỉ để đo áp pin**, không cấp nguồn cho bo. R26/R27 chia 11 lần, nên 36 V thành 3,3 V.
  Trong PX4 đặt `BAT2_V_DIV` = 11.
- CUR và VOL không được quá 3,3 V. Mọi chân tín hiệu là 3,3 V; đừng đưa 5 V vào chân TX/RX/SCL/SDA.
- Chân 5V của các cổng (trừ POWER1) đi chung qua cầu chì tự phục hồi F2 1,1 A. Tổng mọi thiết bị ngoài nên dưới 0,8 A,
  vì LM66100 chịu tối đa 1,5 A tính cả phần bo tự dùng.
  Jetson hay servo phải có nguồn riêng.
- POWER1 dùng 2 chân 5V, mỗi chân cỡ 1 A, nên module nguồn cấp tối đa cỡ 2 A.
- CAN đã có sẵn điện trở 120 ohm (R30, R31): bo nằm ở đầu dây. Nếu đặt bo giữa dây thì tháo hai con này.

**Đã dùng 64/82 chân GPIO.** Còn trống 18 chân: PE1, PE2, PE3, PE9, PE10, PE12, PE15, PC1, PC2_C, PC3_C, PC8, PC9, PB0, PB9, PB12,
PA15, PD3, PD4. Trong đó PD3, PC2, PC3, PD4 là SPI2 để gắn FRAM hoặc chip flash; PB0 là còi báo.

**Firmware `fmu-v6c` có sẵn chưa chạy đúng trên bo này.** Phải tạo board PX4 riêng, vì cổng RC, cổng UART4 và chân đo dòng ESC2
nằm trên các chân mà Pixhawk 6C dùng cho việc khác.

## Thứ tự làm một bo

1. Sơ đồ nguyên lý, chạy ERC đến khi 0 lỗi.
2. Chọn kích thước, lỗ bắt vít, **đặt đầu nối trước** vì vị trí của chúng do dây cắm quyết định.
3. Đặt MCU, xoay sao cho các chân quan trọng quay về phía linh kiện của nó. Ở đây MCU xoay 180 độ để
   chân USB (70, 71) nhìn thẳng vào cổng USB.
4. Đặt tụ lọc, thạch anh, buck; sau đó mới tới điện trở và LED.
5. Đi dây theo thứ tự: nguồn buck, thạch anh, USB, tụ lọc, rồi tín hiệu chậm.
6. Đổ đồng, rải via GND, chạy DRC, rồi xem lại từng lớp bằng mắt.

Bố trí tốt thì đi dây dễ. Nếu dây chéo nhau nhiều, sửa bố trí chứ đừng cố thêm via.

## Bốn lớp

| Lớp | Dùng cho | Quy tắc |
|---|---|---|
| 1 F.Cu | Linh kiện, USB, nguồn, tín hiệu | Chỗ trống đổ GND |
| 2 In1.Cu | GND liền khối | **Không đi dây ở lớp này.** Dòng về chạy ngay dưới dây tín hiệu; cắt mặt GND là sinh nhiễu |
| 3 In2.Cu | 3,3 V liền khối | Chân nào cần 3,3 V thì thả một via |
| 4 B.Cu | Tín hiệu chậm, GND | Sau này có thể đặt cảm biến ở đây |

Cấu tạo khai báo trong file: JLC04161H-7628, dày 1,6 mm, lớp 1 cách lớp 2 là 0,21 mm.

## Quy tắc từng khối, xem trên bo này

**Tụ lọc MCU (C10-C15).** Mỗi chân VDD một tụ 100 nF. Từ tâm chân tới tâm pad tụ là 1,6-2,0 mm.
Chân VSS nối thẳng xuống mặt GND bằng via riêng.

**VCAP (C21, C22).** Tụ 2,2 uF của LDO lõi 1,2 V, sát chân 48 và 73. Không nối thêm gì vào hai chân này.

**Buck (C7, U5, L1, C8, C9).** Tụ vào C7 sát chân VIN và GND của U5. Mảng SW giữa U5 và L1 nhỏ nhất có thể vì
đây là chỗ phát nhiễu mạnh nhất. Dòng đi L1, qua tụ C8/C9, rồi mới xuống lớp 3 bằng 6 via. Đường FB ngắn,
nằm xa SW.

**Thạch anh (Y1, C23, C24).** Sát chân 12 và 13, dây 7-9 mm, không cho tín hiệu khác chạy qua vùng này ở
lớp 1 và 4.

**USB (J1, U2).** D+ và D- là cặp 90 ohm: rộng 0,30 mm, khe 0,20 mm (tính gần đúng ra khoảng 90 ohm). Đi song song,
không via, qua chip chống tĩnh điện U2 đặt gần cổng. Lệch chiều dài khoảng 1,2 mm, không đáng kể ở 12 Mbit/s.

**IMU (U6, U8, U7).** Đặt xa buck, xa cổng cắm, cách lỗ vít hơn 8 mm vì siết vít làm cong bo và lệch số đo.
Dưới thân chip ở lớp 1 không có dây, via hay đồng. Mỗi chân nguồn một tụ 100 nF, cách 1,4-1,8 mm. Hai IMU chung
bus SPI1, mỗi chip con một chân CS riêng.
Không cần điện trở kéo lên ở CS: cảm biến chỉ có điện sau khi MCU chạy và bật U7.

| Tín hiệu | Chân MCU | Nối tới |
|---|---|---|
| SCK, MISO, MOSI | PA5, PA6, PA7 | cả hai IMU |
| CS, DRDY của IMU 1 | PC13, PE6 | LSM6DSV16X, INT1 |
| CS, DRDY gyro IMU 2 | PC14, PE5 | BMI088 CSB2, INT3 |
| CS, DRDY gia tốc IMU 2 | PC15, PE4 | BMI088 CSB1, INT1 |
| Bật nguồn mọi cảm biến | PB2 | EN của U7, mức 1 là bật |

Các chân này trùng `fmu-v6c` của PX4. Riêng **hướng xoay thì khác Pixhawk 6C**: trên bo này trục X của cả hai IMU
đều chỉ theo tam giác trắng (hướng bay), nên trong PX4 dùng `-R 0` (Pixhawk 6C dùng 6 và 4). Khi có bo thật phải nghiêng thử để xác nhận.

**La bàn (U9).** Kẻ thù của la bàn là từ trường: dòng điện lớn, cuộn cảm, sắt thép. Vì vậy U9 ở góc phải dưới, cách
cuộn cảm L1 32 mm và xa đường 5 V. Tụ C32 10 uF sát chân CAP vì chip xả dòng mạnh từ tụ này mỗi lần tự khử từ.
Vít bắt bo ở góc này nên là nhựa hoặc đồng. Trục X chỉ theo tam giác trắng (hướng bay), PX4 dùng `-R 0`.

**Khí áp kế (U10).** Đo áp suất nên sợ gió, ánh sáng và hơi nóng; đặt ở mép, cách tâm MCU 25 mm. Khi lắp phải che bằng
miếng mút hở khí, đừng dán kín và đừng phủ keo lên lỗ nhỏ trên nắp chip. Dưới bụng không có dây, via hay sơn phủ.

| I2C4 (400 kHz) | Chân MCU | Địa chỉ | Lệnh PX4 |
|---|---|---|---|
| SCL, SDA | PD12, PD13 | | |
| BMP581 | | 0x46, vì SDO nối GND | `bmp581 -I -b 4 -a 0x46 start` |
| MMC5983MA | | 0x30, cố định | `mmc5983ma -I -b 4 -R 0 start` |

- Điện trở kéo lên R20/R21 (2,2k) lấy từ `3V3_SENS`, cùng nguồn với chip. Kéo lên từ nguồn khác thì khi tắt nguồn cảm
  biến, chân I2C vẫn có áp và có thể làm hỏng BMP581 (datasheet cảnh báo).
- Chân INT của BMP581 phải để hở. Driver PX4 bật ngõ ra này nên nối GND sẽ chập.

**5 V ra các cổng.** Một vòng 1 mm ở lớp 4 chạy sau các đầu cắm, mỗi cổng một via. Vòng này cấp hàng dưới từ bên trái:
nếu cấp từ bên phải thì dòng của mọi cổng dưới sẽ chạy cách la bàn U9 khoảng 6 mm và làm lệch số đo. Giờ chỉ còn dòng của GPS.

**Cụm tụ VDDA (C17-C20)** cách MCU thêm 0,9 mm để chừa một làn cho chân 22-25 đi ra. Lần đầu đặt sát quá, dây bị kẹt ở đây.

**Đường nguồn 5 V.** Dùng mảng đồng, không dùng dây mảnh. Dây 1 mm ở lớp ngoài chịu cỡ 2 A; một via 0,3 mm cỡ 1 A.

**Nguồn analog (FB1, C17-C20).** VDDA và VREF+ lấy qua hạt ferrite để số đo ADC đỡ nhiễu.

**Không có nút RESET.** Bấm nhầm khi bay là MCU khởi động lại và motor dừng. Dây NRST giờ chỉ dài vài mm, tới tụ C25 sát chân 14;
bản cũ có thêm 36 mm dây chạy tới nút, dễ bắt nhiễu. Cách thay cho nút:

- Khởi động lại: rút nguồn cắm lại, hoặc gõ `reboot` trong console PX4.
- Nạp lần đầu hay cứu bo: rút **cả** USB và POWER1, giữ BOOT, cắm USB, rồi nhả. MCU vào chế độ DFU.
- Nút BOOT để lại được vì MCU chỉ đọc chân này lúc khởi động.

**Bảo vệ cổng (U13-U24 TPD4E05U06, RN3-RN14 dãy 4x100 ohm).** Thứ tự: đầu cắm, IC chống tĩnh điện, 100 ohm, MCU. Tia tĩnh điện phải gặp IC trước.
TPD4E02B04 cùng chân nhưng chỉ chịu 3,6 V: dùng tạm được với tín hiệu 3,3 V, không dùng nếu thiết bị ngoài kéo lên 5 V.
Chân GND (3, 8) nối GND bằng via ngay cạnh; via xa thì diode kẹp chậm. Trong sơ đồ, lưới có đuôi `_J` nằm phía đầu cắm.
Đừng cho dây `_J` chạy sát dây đã lọc, nhiễu sẽ nhảy qua.

**CAN (D6, D7)** nằm cạnh đầu cắm, trước chip CAN. **FB2 và C39** chặn gợn 5 V trước khi ra vòng 5 V của các cổng.

**Lưới mắt cáo (hai mặt ngoài).** Nét 0,25 mm, khe 0,5 mm, nghiêng 45 độ, chỉ để đẹp. Chỉ đan ở mảng GND rộng từ 3,4 mm;
khe nhỏ, viền sát dây và quanh linh kiện để đồng đặc, vì mất đồng cạnh dây nhanh làm EMI tăng khoảng 2 dB. Quanh buck, thạch anh và USB
cũng để đặc. Mặt GND ở lớp 2 **luôn phải liền khối**, không đan. Trong KiCad các vùng này tên `LUOI_...`; xóa chúng rồi bấm `B` là trở lại đồng đặc.
JLCPCB nhận lưới từ 0,25 mm trở lên, nên nét và khe này đạt.

**Via khâu GND.** Rải cách nhau khoảng 4,5 mm để nối GND các lớp thành một khối.

## Số dùng cho DRC

| Mục | Giá trị |
|---|---|
| Dây tín hiệu | 0,15 mm; dây lõi cũ 0,20 mm |
| Khe hở | 0,15 mm; lưới nguồn 0,20 mm |
| Via | 0,60 mm (nguồn) hoặc 0,50 mm (tín hiệu), lỗ 0,30 mm |
| Đồng tới mép bo | 0,40 mm |

## Trước khi đặt làm

- **Khe thẻ:** chân vẽ theo hình của thegioiic; vị trí dọc của 4 tai hàn đọc từ hình, sai cỡ 0,1 mm. In `outputs/dat_hang/in_ti_le_1_1.pdf` đúng 100 % rồi đặt khe thật lên ướm trước khi đặt bo. Ảnh 3D dùng mẫu Hirose gần giống nên trông nhô ra mép.
- **Nút BOOT:** 2 chân, pad cách tâm 4,45 mm; gắn được XUNPU TS-1088-AR02016 hoặc HX 3x4x2-2P.
- So footprint USB-C, cuộn cảm L1, đầu GH và khe microSD với linh kiện thật hoặc datasheet.
- Giới hạn của JLCPCB đã kiểm bằng DRC với `tools/jlcpcb.kicad_dru`: 0 lỗi (2026-12-26). Chữ ký hiệu linh kiện cao 0,8 mm, nhỏ hơn mức khuyên 1,0 mm, có thể in hơi nhòe.
- File đặt hàng: `outputs/dat_hang/`, sinh BOM và tọa độ bằng `tools/dat_hang.py`.
- Xem lại tồn kho: lúc tra (2026-12-26) JLCPCB chỉ còn 16 con STM32H743VIT6 (C114409).
- Ảnh 3D của cổng USB, cuộn cảm, la bàn và khí áp kế dùng mẫu gần giống; footprint vẫn là của đúng linh kiện.
- Tên linh kiện: cả 124 linh kiện (không kể đầu cắm J, lỗ H, nút SW) đều có tên in trên bo, cùng cỡ 0,8 mm, nét 0,12 mm, cùng một hướng đọc. Linh kiện cùng cỡ đứng cạnh nhau thì tên thẳng hàng. Chỗ khít nhất là D3, D4, D5: chữ cách pad 0,03 mm. Đầu cắm J chỉ ghi ở F.Fab vì đã có tên cổng.
- Mặt sau: vạch, tên chân và nhãn cổng nằm sát mép bo, cách mép 0,95, 1,3 và 3,8 mm như nhau ở bốn cạnh; mỗi nhãn đúng tâm đầu cắm. Vẽ lại bằng `tools/lua/chay.sh`.
- Nhãn cổng mặt trước cùng một cỡ (cao 1,35 mm); mỗi hàng cùng cao độ và ở đúng tâm đầu cắm. Ngoại lệ: TELEM1 lệch 0,2 mm, CAN1 lệch 0,2 mm, CAN2 lệch 0,4 mm, DEBUG lệch 0,4 mm vì vướng D3; phiên bản bo in ở mặt sau, dưới tên.
- Chữ và hình trên lớp in là đa giác, gom thành nhóm có tên (`PIN:TX`, `CONG:GPS`, `TRANG TRI`...). Trong KiCad bấm một cái là chọn cả nhóm; muốn thay hình mặt sau thì xoá nhóm `TRANG TRI`. Muốn đổi chữ thì sửa `tools/decor.py`, không gõ lại trực tiếp được.
- Mua cảm biến ở nơi tin được; cả bốn con phải hàn bằng khí nóng hoặc bếp hàn vì chân nằm dưới bụng.
- Bốn cảm biến chung LDO U7: hỏng nó thì mất hết. Hai IMU còn chung SPI1 (Pixhawk 6C cũng vậy).
- La bàn trên bo nằm gần ESC và dây pin nên vẫn có thể bị nhiễu khi bay. Nên dùng thêm la bàn ngoài ở cổng GPS.
- Ảnh 3D không có mẫu khe microSD nên chỉ thấy pad.
- Bo đã đủ cổng để bay, nhưng **chưa bay được** cho tới khi có board PX4 riêng và đo thử trên bàn.
