# Kiểm thử bằng mô phỏng, bo v0.9 (2026-12-26)

## Kiểm lại toàn bộ, v0.9b (2026-12-27)

| Phép kiểm | Cách làm | Kết quả |
|---|---|---|
| DRC, ERC mức chặt nhất (bật mọi luật bị tắt) | KiCad 10.0.9 | 0 lỗi điện; còn 2 cảnh báo nét in ở cổng USB |
| Luật sản xuất JLCPCB | `tools/jlcpcb.kicad_dru` | 0 lỗi |
| Dựng lại mạch từ Gerber và file khoan, so với sơ đồ | `tools/kiem/gnet.py` | 735 chân, 221 đường: 0 hở, 0 chập; khe nhỏ nhất 0,14 mm |
| Lớp phủ hàn | cùng dữ liệu trên | 0 lỗ hở trúng hai đường |
| Tên chân IC so với thư viện LCSC | `tools/kiem/pins.py` | 0 sai |
| Vị trí pad so với footprint LCSC | `tools/kiem/fpcmp.py` | lệch dưới 0,2 mm, trừ D1/D2/D8 (đã sửa), F1/F2 và U3/U4 (0,26-0,48 mm do pad khác cỡ, vẫn trùm chân) |
| Khe thẻ J15 | đo điểm ảnh trên bản vẽ thegioiic | pad lệch dưới 0,02 mm |
| Cắm nóng POWER 5,3 V, dây 20-80 cm | ngspice, `tools/sim/v9.py` | đỉnh 5,45 V (trần LM66100 6 V) |
| Chọn nguồn USB/POWER ở mọi góc ngưỡng | `tools/sim/or_mc.py` | 0/147424 điểm cả hai cùng tắt |
| 3,3 V khi tải nhảy 0,1-0,8 A | `tools/sim/buck2.py` (phần bù bên trong IC là giả định) | 3,23-3,38 V |

**v0.9c (2026-12-27): chỉ vẽ lại chữ in.** Gerber của bốn lớp đồng, lớp phủ hàn, kem hàn, viền bo và file khoan giống hệt v0.9b. Chạy lại: DRC, ERC và luật JLCPCB 0 lỗi, mạch dựng lại từ Gerber 0 hở, 0 chập, 132 tên chân trên hai mặt 0 sai.

Giới hạn tìm thấy: chỉ cắm USB và ngoại vi ăn từ 0,5 A thì 5 V ở cổng còn 4,44 V, dưới mức 4,5 V của chip CAN. Khi bay phải cấp qua cổng POWER.

Tất cả là tính toán trên file thiết kế. Bo **chưa đặt làm, chưa đo thật**. Script ở `tools/sim/`.

v0.7 chỉ khác v0.6 ở chỗ bỏ nút RESET và 36 mm dây NRST.

**v0.9: đổi khe thẻ, nút, cầu chì 1812, SMF5.0CA, SMF33A, BLM18KG.** Chạy lại trên bo mới: EMI tổng -0,4 dB (dây thẻ nhớ ngắn lại, riêng thẻ nhớ -8,1 dB), lệch đất 2,4 mV, sụt 3,3 V 2,8 mV, sụt 5 V ra cổng 25,8 mV (0,1 A mỗi cổng), trở kháng nguồn 3,3 V 99 mohm ở 1-30 MHz, 45 chân MCU khớp PX4. Xuyên âm lớn nhất 77 mV giữa SD_D0 và SD_D1.

**v0.8: thay 12 con TPD4F003 bằng TPD4E05U06 + dãy 4x100 ohm.** Chạy lại trên bo mới:

| Mục | v0.7 | v0.8 |
|---|---|---|
| EMI tổng, chỗ xấu nhất (240 MHz) | -0,8 dB | **+0,1 dB (sát giới hạn, không còn dư)** |
| DShot 8 motor | -8,8 dB | -5,8 dB |
| Lọc tín hiệu ở 1 GHz / 1575 MHz (GPS) | 22 / 33 dB | 4,5 / 4,7 dB |
| Lệch đất / sụt 3,3 V (0,2 A mỗi cổng) | 2,4 mV | 2,4 / 3,1 mV |
| Trở kháng nguồn 3,3 V, 1-30 MHz | dưới 500 mohm | 97 mohm |
| Chân MCU so với PX4 fmu-v6c | 45 chân, 0 sai | 45 chân, 0 sai |

IC mới chỉ có 0,5 pF nên gần như không lọc, chỉ còn 100 ohm. Muốn lấy lại mức lọc: thêm tụ 22 pF từ mỗi dây xuống GND ở phía đầu cắm (tính được -1,5 dB). Script: `tools/sim/emi8.py`.

Sau khi đan lưới GND ở mặt ngoài: lệch đất 2,4 mV (trước 2,2), EMI chỗ xấu nhất -0,8 dB theo giả định xấu (chỉ tính 0,5 mm đồng đặc hai bên dây; trước -1,2).

## Mới ở v0.6: chống tĩnh điện, EMI, bớt linh kiện

**Chống tĩnh điện.** Mọi cổng dùng khi bay đều có bảo vệ:

| Cổng | Linh kiện | Mức chịu theo datasheet |
|---|---|---|
| ESC, UART, I2C, GPS, RC, đo dòng/áp POWER1 | 12 con TPD4E05U06 (từ v0.8) | 12 kV chạm, 15 kV qua không khí |
| CAN1, CAN2 | D6, D7 PESD2CAN | xem datasheet hãng |
| BAT ở cổng ESC1 | D8 SMF33A (từ v0.9) | xung áp, pin tới 7S (29,4 V); 8S đầy 33,6 V hơi quá mức làm việc 33 V |

Cổng **DEBUG chưa có bảo vệ**, vì chỉ dùng trên bàn.

**Phát xạ EMI**, ước tính ở 3 m, 30-1000 MHz, 12 cáp dài 30 cm. So với giới hạn CISPR 32 loại B (40/47 dBuV/m), số âm là đạt:

| Nguồn nhiễu | v0.5 | v0.6 |
|---|---|---|
| DShot 8 motor | -1,4 dB | -8,8 dB |
| UART | -6,9 dB | -14,2 dB |
| I2C | -8,8 dB | -16,2 dB |
| Gợn 5 V ra các cổng | -0,9 dB | -29,0 dB |
| Gợn 5 V ra cáp POWER | -3,1 dB | -7,2 dB |
| Thẻ nhớ | -6,8 dB | -6,8 dB |
| Buck (nút SW) | -4,5 dB | -4,5 dB |
| **Tổng, chỗ xấu nhất (240 MHz)** | **+4,4 dB (vượt)** | **-1,2 dB (đạt sát)** |

- Bộ lọc TPD4F003 (chỉ v0.6, v0.7) giảm 5 dB ở 100 MHz, 22 dB ở 1 GHz, 33 dB ở 1575 MHz (băng GPS). FB2 và C49 giảm gợn 5 V.
- Đây là bộ giải trường 3D tự viết (phương pháp moment, `tools/sim/mom.py`), so với lời giải lý thuyết lệch dưới 6 %.
  Mô hình nguồn nhiễu là giả định, nên sai số tổng có thể tới vài dB, **lớn hơn khoảng dư 1,2 dB**. Không thay được phép đo ở phòng thử.

**Bớt linh kiện.** 16 điện trở rời đã bỏ hoặc gộp: 4 con 1k lọc ADC (TPD4F003 làm thay), 4 con kéo lên thẻ nhớ gộp thành RN1,
3 con của LED gộp thành RN2, 5 con thừa vì MCU có kéo lên sẵn hoặc cảm biến chỉ có điện sau khi MCU chạy (R13, R17-R19, R32).
Tổng ở v0.6 là 133 so với 130 (v0.7 còn 132, v0.8 là 144 vì thêm 12 dãy 100 ohm), vì thêm 12 bộ lọc, 3 diode, FB2 và C49. Làm rời cùng chức năng thì cần khoảng 70 con.

**IC đã thử và loại: TPS2116** (định thay 2 con LM66100, `tools/sim/mux6.py`).

| Chế độ | Tình huống | Kết quả |
|---|---|---|
| Ưu tiên POWER | Đang bay, không USB, POWER tụt còn 4,2 V | +5V về **0 V**, bo tắt |
| Lấy nguồn cao hơn | USB và POWER gần bằng nhau | IC nhảy qua lại, +5V sập |
| 2 con LM66100 (đang dùng) | Quét 147424 điểm | 0 điểm mất nguồn |

## Lỗi tìm thấy ở v0.4, đã sửa ở v0.5

| Lỗi ở v0.4 | Số đo mô phỏng | Sửa ở v0.5 | Sau khi sửa |
|---|---|---|---|
| Cắm USB và POWER gần bằng áp thì cả hai LM66100 cùng tắt (TI cảnh báo ở mục 9.2.2 của datasheet SLVSEZ8A) | +5V còn 4,27 V ở tải 1,2 A; CAN cần ít nhất 4,75 V | Chân ST của U3 lái chân CE của U4, thêm R37 47k (hình 17 của TI) | 4,85 V. Quét mọi góc ngưỡng: 0/147424 điểm cả hai cùng tắt (trước: 3340) |
| Cắm nóng POWER làm áp vọt lên | 7,13 V; trần của LM66100 là 6 V, TVS SMF5.0A kẹp quá trễ | C2 còn 1 uF, thêm R39 0,33 ohm + C47, C48 22 uF | 5,30 V với dây 20 cm, 5,45 V với dây 80 cm |
| Cắm nóng USB | 6,81 V | C1 còn 1 uF, thêm R38 1 ohm + C46 10 uF | 5,23 V |
| Tổng 5V khi các cổng kéo 1 A | 1,62 A, quá mức 1,5 A của LM66100 | Giới hạn các cổng ngoài ở **0,8 A** | 1,42 A |
| Via thẻ nhớ xa via đất | 3,95 mm | Thêm 10 via GND | 3,2 mm (v0.6: 3,7 mm) |

## Các mục đạt

| Mục | Kết quả | Ngưỡng |
|---|---|---|
| Sụt áp 5V tới cổng xa nhất (GPS), các cổng kéo 1 A (chưa tính FB2) | 25,8 mV | 100 mV |
| Sụt áp 3,3 V tới chân MCU, tải 0,77 A | 2,9 mV | 100 mV |
| Lệch đất trên bo | 2,2 mV | 20 mV |
| 3,3 V khi tải nhảy 0,1 -> 0,8 -> 0,1 A | -1,7 % / +2,1 % | +-5 % |
| Gợn 3,3 V | 1,7 mVpp | 30 mVpp |
| Trở kháng nguồn tại MCU, 10 kHz-100 MHz | tối đa 281 mohm | 500 mohm |
| Xuyên âm giữa hai dây, sườn 2 ns | tối đa 77 mV (GPS_RX cạnh I2C4_SCL) | 800 mV |
| Lệch dài nhóm dây thẻ nhớ | 127 ps | chu kỳ 20 ns |
| Nóng thêm: TLV62569 ở 0,8 A / LM66100 ở 1,42 A | khoảng 21 / 43 độ C | 60 độ C |

## Còn phải lưu ý

- **La bàn trên bo:** khi các cổng kéo đủ 1 A, dòng trên bo tạo khoảng 101 mG ở U9, có thể làm lệch hướng tới 11 độ.
  Dùng la bàn ngoài ở cổng GPS làm la bàn chính.
- TVS không cứu được bo nếu module nguồn cấp sai áp lâu dài, ví dụ 6 V trở lên.

## Độ tin cậy của mô hình

- Mạch chọn nguồn và cắm nóng: ngspice, số lấy từ datasheet TI. Điện cảm dây (0,25 uH cho 20 cm) và điện dung còn lại dưới áp
  (36 uF từ 2 x 22 uF) là giả định. Nếu chỉ còn 18 uF, đỉnh áp là 5,3-5,9 V, vẫn dưới 6 V.
- Vòng ổn áp TLV62569: TI không công bố phần bù bên trong, nên kết quả tải nhảy chỉ là ước lượng.
- Trở kháng nguồn và xuyên âm: công thức gần đúng, không phải giải trường 3D.

## Đo khi có bo thật, theo thứ tự

1. Đo ohm giữa 5V, 3,3 V và GND trước khi cấp điện: không được chập.
2. Cấp POWER1 bằng nguồn 5,0 V, giới hạn 0,2 A. Đo +5V và 3,3 V (3,23-3,37 V).
3. Cắm thêm USB, chỉnh nguồn 4,8 -> 5,3 V. +5V không được tụt dưới 4,6 V.
4. Dùng máy hiện sóng bắt lúc cắm POWER1: đỉnh phải dưới 6 V.
5. Đo thông mạch từ chân cổng tới MCU: các dây qua RN3-RN14 phải khoảng 100 ohm.
6. Xem gợn 3,3 V khi MCU chạy đủ tải và ghi thẻ nhớ: dưới 30 mVpp.
7. Tải 0,8 A ở cổng ngoài trong 10 phút: U3, U4, U5 dưới 85 độ C.
