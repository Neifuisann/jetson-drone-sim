# Đặt, hàn và thử ESC 1 kênh v0.1

## 1. Đặt PCB

Tải `Machimito_ESC_1ch_v0.1_gerber.zip` lên trang đặt mạch.

| Ô | Chọn |
|---|---|
| Lớp / cỡ / số lượng | 4 / 34 × 35 mm / 5 |
| Dày | 1,6 mm |
| Đồng ngoài / trong | 1 oz / 0,5 oz. Có 2 oz ngoài thì mát hơn nhưng đắt hơn, và phải hỏi xưởng có làm được khe 0,14 mm không |
| Bề mặt | HASL không chì là đủ; ENIG dễ hàn QFN hơn |
| Via | phủ mực (tented), lỗ nhỏ nhất 0,3 mm |
| Stencil | nên đặt cho mặt trên |

Thứ tự lớp: F_Cu (gtl), In1_Cu (g1, GND), In2_Cu (g2), B_Cu (gbl).

Đặt dư linh kiện nhỏ, driver và MCU 1-2 con. **FET 4.000 đ/con rẻ hơn LCSC (khoảng 1,3 USD) rất nhiều, dễ là hàng dán lại.** Đo thử vài con trước khi hàn: đặt 10 V vào cổng G-S, cho 5-10 A chạy D-S, đo sụt áp ngay tại chân. Hàng đúng ra khoảng 0,7 mΩ, tức 7 mV ở 10 A.

## 2. Bốn tấm làm ESC: chỉ hàn mặt trên

Theo `BOM_1_ESC_4bo.csv`. Mặt dưới để trống.

1. Quét kem hàn, đặt U1, U4 (chấm chân 1 theo tam giác trắng), Q1-Q6, rồi tụ, trở, diode (vạch trắng của diode = cực K, theo vạch trên ảnh `esc_mat_tren.png`).
2. FET đặt xen kẽ hai chiều: **Q1, Q3, Q5 ngược chiều Q2, Q4, Q6**. So chấm với ảnh.
3. Hàn thêm **tụ hóa low-ESR 470 µF 35 V** ngay giữa hai pad BAT + và BAT −, chân càng ngắn càng tốt. Bắt buộc: tụ gốm trên bo không đủ dập gai điện áp.
4. Nạp firmware rồi mới hàn dây motor (mục 4).
5. Bọc co nhiệt cả bo. Mặt dưới có đồng hở mang điện của pin.

Muốn ép dòng cao: hàn một sợi dây 1,5 mm² **còn vỏ cách điện, chỉ tuốt hai đầu và chỗ chạm**, từ hai ô đồng hở có lỗ via ở giữa mặt dưới tới thanh ESC + (cùng là cực dương). Giữa hai ô có cụm via GND, dây trần chạm vào là chập pin. Bay bình thường không cần.

## 3. Tấm thứ năm làm bo chia nguồn: chỉ hàn mặt dưới

Theo `BOM_2_chia_nguon_1bo.csv`, tức J20, R19 (shunt), R20-R23, U5, D5, D6, C20, C21.

1. Hàn linh kiện nhỏ và J20 trước, shunt sau.
2. **Hàn dây đồng trần khoảng 2,5 mm² dọc theo thanh đồng hở − và thanh +**, phủ thiếc kín. Không làm bước này thì thanh − tỏa khoảng 17 W ở 120 A.
3. Đừng nối tắt qua shunt R19: dây đồng của thanh + chỉ nằm phía ESC.
4. Pin vào BAT − / BAT +. Bốn cặp − / + ở mép trên, mép dưới và cạnh kia ra bốn ESC.

## 4. Nạp AM32

Bốn pad ở mép trên ESC: 3V3, GND, DIO, CLK, nối ST-Link hoặc AT-Link. Cấp 3,3 V từ mạch nạp, **không cắm pin**.

1. Nạp `AM32_F421_BOOTLOADER_PA2_V20.hex`.
2. Nạp `AM32_MACHIMITO_F421_2.22.hex`.
3. Cài chiều quay và số cực qua dây SIG bằng AM32 Configurator.

HEX này được viết cho bo 4 trong 1. Bo rời giữ đúng chân MCU, nhưng HEX chưa chạy trên bo thật nào.

## 5. Đấu dây

| Từ | Đến |
|---|---|
| Pin, dây to | bo chia nguồn BAT + / BAT − |
| ESC − / ESC + của bo chia nguồn | BAT − / BAT + của từng ESC |
| Hàng 1, 2, 3, 4 (SIG, GND, TLM) | SIG, GND, TLM của ESC motor 1, 2, 3, 4 |
| J20 | J4 ESC1 của FC Machimito, cáp thẳng 1-1 |
| MOTOR (3 pad) | motor; quay ngược thì đổi hai dây bất kỳ |

J20 từ chân 1: BAT, GND, CUR, TLM, M1, M2, M3, M4. **BAT là điện áp pin** qua 1 kΩ, chỉ để đo, không cấp nguồn được. Cắm vào FC khác phải so thứ tự chân trước.

FC cần nguồn 5 V riêng từ BEC, bo này không có. CUR là 10 mV/A, tương ứng `BAT1_A_PER_V` = 100 trên PX4.

## 6. Thử lần đầu

1. Đo thông mạch BAT + với BAT −, và từng pad motor với BAT + / BAT −: không được chập.
2. Cấp 12 V giới hạn 0,1 A, chưa gắn motor. Đo chân 1 của U2 ra khoảng 9 V, pad 3V3 ra khoảng 3,3 V.
3. Gắn motor, **không cánh**, nguồn giới hạn 1-2 A, chạy ga thấp. Sờ từng FET: một con nóng hẳn là hàn lỗi.
4. Dùng oscilloscope nếu có: gai điện áp giữa BAT + và BAT − phải dưới 35 V.
5. Có cánh trên giá thử: 10 A trong 5 phút, đo nhiệt, rồi tăng từng nấc 10 A. Dừng nếu FET quá 100 °C.
6. Chỉ lên khung sau khi cả bốn ESC qua bước 5.
