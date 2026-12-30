# Dây và chân thử · mẫu 0.1

Dùng số chân trên footprint, kiểm bằng đồng hồ thông mạch hai đầu dây rời trước khi cắm. Hai đầu cáp có thể nhìn như đảo chiều. PDB là bo `power`. Mọi tín hiệu ở mức logic 3,3 V trừ khi ghi khác. Các cực âm nguồn chính nối chung.

## Cáp tín hiệu

| Từ | Đến | Họ jack | Thứ tự chân 1 → n |
|---|---|---|---|
| ESC J1 | FC J4 ESC1 | GH 1,25 mm 8P | VBAT_S, GND, CUR, TLM, M1, M2, M3, M4 |
| ESC J2 | PDB J23 LINK | GH 4P | GND, CUR, SCL, SDA |
| PDB J21 | FC J2 POWER1 | GH 6P | 5VA, 5VA, CUR, VOL, GND, GND |
| PDB J22 | FC J12 I2C | GH 4P | NC, SCL, SDA, GND. Bỏ dây chân 1 phía FC có 5 V |
| PDB J24 | Quạt Pi | SH 1 mm 4P | 5VB, PWM, GND, TACH |
| PDB J25 / J26 | Cáp sense A / B | GH 5P | B−, C1+, C2+, C3+, C4+ |

- ESC J1 chân 1 mang điện áp BUS qua 1 kΩ, **chỉ để đo**. Với cầu chia 100 kΩ/10 kΩ trên FC, tỷ số danh định 11,1. VOL trên POWER1 đã chia 11. Không đưa VBAT_S vào ADC trần hoặc chân VOL.
- CUR chung trên hai cáp, lấy từ shunt tổng 100 µΩ và INA293A3 ×100. Độ dốc danh định 10 mV/A, tương đương 100 A/V. Đo zero, độ dốc và giới hạn bão hòa khi gắn đúng FC. Chỉ tích phân một lần. Không phân biệt dòng từng pin hoặc từng motor và không đo được dòng tái sinh âm. Đường CUR ở ESC cần LINK.
- Bypass ở đây là **passthrough 1 dây AM32** trên M1–M4. FC cần hỗ trợ chuyển tiếp đúng giao thức. Nếu dùng adapter 1 dây ngoài, tháo cáp FC để tránh hai ngõ ra tranh chấp và không cấp nguồn ngược. TLM riêng qua diode BAT54WS từng kênh, kéo lên 4,7 kΩ. Chỉ hỏi một motor mỗi lượt ở 115200 baud và kiểm mức thấp trên FC. Không bật bốn luồng phát tự do. Chưa sửa phần mềm FC.
- Cắm quạt chỉ sau khi đối chiếu đúng loại housing, thứ tự chân và mức tín hiệu theo [tài liệu Raspberry Pi](https://www.raspberrypi.com/documentation/computers/raspberry-pi.html#raspberry-pi-5-fan-connector-pinout). TP1 trên PDB là PWM, TACH kéo lên 3,3 V. Chưa có vòng điều khiển tốc độ hoặc cảnh báo kẹt quạt. Đo tốc độ thật với đầu PWM thả nổi.

## Nguồn và motor

| PDB | Điểm đến |
|---|---|
| J1 + / J2 −, J3 + / J4 − | Lần lượt pack A và B, mỗi pack LiPo 4S chuẩn tối đa 16,8 V. Cầu chì DC gần cực dương từng pack và mạch nạp trước ngoài |
| J6 + / J5 −, J8 + / J7 − | ESC J3 + / J4 −, ESC J5 + / J6 − |
| J10 + / J9 −, J12 + / J11 − | ESC J7 + / J8 −, ESC J9 + / J10 − |
| J13, J14 | Tụ bus ngoài, mỗi cặp pad 1 BUS+, 2 GND |
| J15 / J16 | Hai đầu điện trở xả ngoài. J15 là BUS+, J16 là drain Q9 **BRK**, tuyệt đối không nối J16 vào GND |
| J17 + / J18 − | 5VA, chung tải với FC và mạch đo |
| J19 + / J20 − | 5VB, chung tải với quạt và driver xả |

Hàn **đủ bốn cặp** dây DC ngắn, đi sát theo cặp, giữ bằng kẹp chống rung ngoài pad. PDB có hàng trên BUS+, hàng dưới GND. Cả bốn cặp chung BUS và GND, không phân kênh. Không dùng cáp tín hiệu làm đường hồi công suất. Không đấu song song hai BEC. Lấy tải lớn trực tiếp ở pad, giữ nhánh FC dưới giới hạn đầu nối và cầu chì FC, dự kiến dưới 1,5 A. Tải nội bộ và quạt tính trong ngân sách 5 A từng nhánh.

| Motor | Pha A, B, C trên ESC | SWD riêng | Giữ tắt driver |
|---|---|---|---|
| M1 | J11, J12, J13 | J14 | TP1 |
| M2 | J15, J16, J17 | J18 | TP2 |
| M3 | J19, J20, J21 | J22 | TP3 |
| M4 | J23, J24, J25 | J26 | TP4 |

Cụm SWD bước 1,5 mm, chân 1 → 6 là Vref 3V3 chỉ để đo, GND, SWDIO PA13, SWCLK PA14, NRST, BOOT0. Khi debug, tháo toàn bộ cánh và dây động cơ, nối tắt mỗi cặp OFF (EN → GND) **trên cả bốn kênh** trước khi cấp nguồn bàn có giới hạn dòng. Đo EN vì mạch kéo lên cho phép driver tự bật khi thả OFF. Không dừng MCU bằng debugger khi cầu còn hoạt động.

## Hai cáp nối dài cho đầu balance

Mỗi cáp có đầu đối tiếp **đúng với pack thực** và đầu GH 5P ở bo. Đo xác nhận thứ tự điện áp tích lũy so với cực âm bằng đầu dò bọc cách điện. Không suy cực tính qua màu dây. Nếu pack dùng XH 5P, dùng đầu XH đối tiếp tương ứng. Bố trí **một điện trở nối tiếp 2,20 kΩ 0,1% 0,25 W trên từng dây kể cả B−**, tổng 10 con, sát đầu pack. Bọc riêng từng mối và cố định cơ khí. Điện trở giới hạn dòng lỗi phía sau nó. Đoạn dây trước điện trở vẫn có năng lượng trực tiếp từ cell.

| Chân GH | Điểm lấy mẫu | Danh định khi đầy |
|---|---|---|
| 1 | Âm cell 1, sense riêng qua điện trở | 0 V |
| 2 | Dương cell 1 | 4,2 V |
| 3 | Dương cell 2 | 8,4 V |
| 4 | Dương cell 3 | 12,6 V |
| 5 | Dương cell 4 | 16,8 V |

Không nối tắt chân 1 vào mass PCB. Dùng đúng cặp main và sense A hoặc B. Sau khi đã kiểm chứng an toàn bằng bộ giả lập, thứ tự là main qua nạp trước rồi mới gắn sense, tháo sense trước khi tháo main. Dây sense riêng có thể cấp ngược qua bảo vệ đầu vào nếu ADC mất nguồn. Tháo khi cất hoặc sạc vì tải chia áp lệch giữa các cell. Đây là đo thụ động, không cân bằng, sạc hay ngắt cell yếu.

## Đọc thử

| I²C 7 bit | Kênh theo thứ tự |
|---|---|
| 0x48, 0x49 | ADS1115 A, B, các tap 1–4 |
| 0x4A | ADS1115 âm A, âm B, main A+, main B+ |
| 0x4C–0x4F | TMP100 M1 đến M4 ở mặt sau ESC |

Dùng duy nhất một master bàn thử 3,3 V, tháo kết nối tới FC, cài smbus2 trên máy đọc. Kiểm tra điện trở kéo lên tổng và trạng thái cấp nguồn hai bo. Chọn số bus đúng với adapter. Ví dụ chạy hữu hạn tại thư mục dự án với bus 1 và nguồn ADC đo được 3,300 V.

```bash
python3 firmware/monitor.py --bus 1 --samples 10 --vdd 3.300
```

[monitor.py](firmware/monitor.py) khôi phục điện áp từng tap từ 102,2 kΩ / 15 kΩ, tính thêm nhánh bias 330 kΩ lên V3 cho hai dây âm. Mỗi cell bằng hiệu hai tap kề nhau. Đầu main dùng 100 kΩ / 15 kΩ. Hiệu chuẩn hai điểm **từng kênh** với cáp thực và nguồn chuẩn bằng `--calibration file.json`, khóa A0…A4, B0…B4, MAINA, MAINB có dạng `{"A1":[1.0001,-0.002]}` theo hệ số và độ lệch V. Kiểm cả điểm giữa và nhiệt độ. ADC quét tuần tự nên khi thay tải nhanh có thể báo lệch giả. Trạng thái valid chỉ kiểm tra tính hợp lý cơ bản, có thể bỏ sót đứt dây âm hoặc nhầm pack cùng điện áp. Chưa có driver PX4 hay cảnh báo cell tự động.
