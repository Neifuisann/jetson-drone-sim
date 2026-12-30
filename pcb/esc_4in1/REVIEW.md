# Giới hạn thiết kế và thử nghiệm

## Dòng và tổn hao

Chỉ dùng 4S chuẩn. 70 A được hiểu là mục tiêu dòng trong hai pha dẫn của một motor ở một thời điểm. Dòng DC từ pin còn tùy duty, tốc độ và tải. Không suy ra dòng liên tục hoặc thời gian tăng ga từ thông số dòng trên datasheet. Cần có KV, điện trở và điện cảm motor, cánh, dòng thực khi tăng tốc và hãm, nhiệt độ môi trường, luồng gió và khả năng xả của từng pack để chốt giới hạn.

| Trường hợp tính sơ bộ | Kết quả |
|---|---|
| Hai FET dẫn 70 A, mỗi con 0,7 mΩ tại VGS 10 V, Tj 25 °C | 2 × 70² × 0,0007 = 6,86 W/kênh |
| Hai đoạn đồng In2 tương ứng, 70 µm, 20 °C | khoảng 4,85 W/kênh |
| Bốn kênh như trên | khoảng 46,8 W riêng hai thành phần trên |
| Giả thiết riêng BUS cấp 280 A ở 16,8 V | 4,70 kW đầu vào, shunt 100 µΩ tỏa 7,84 W |
| Một pack phải gánh 280 A qua 4 MOSFET lý tưởng chia đều, mỗi FET 1 mΩ | khoảng 19,6 W riêng cụm OR |

Phép tính In2 lấy vùng đồng đã đổ từ KiCad. [Mô hình](tools/copper.py) rời rạc hóa tấm đồng ở bước 100 và 50 µm, đặt hai nhóm tâm via cùng điện thế trong từng nhóm, giải dẫn điện DC với ρ = 1,724 × 10⁻⁸ Ω m. [12 kết quả](views/phase_dc.csv) cho 0,494–0,495 mΩ mỗi đoạn nếu dùng 70 µm, xấp xỉ gấp đôi khi dùng 35 µm. Đây là giả thiết độ dày sau chế tạo. Chưa tính thân via, tiếp xúc, các đường đồng khác, PWM, tổn hao chuyển mạch, nhiệt độ tăng và phân bố dòng không đều. Chưa có mô hình nhiệt độ mối nối. Không lấy các số trên làm định mức.

- [BSC007N04LS6](https://www.infineon.com/assets/row/public/documents/24/49/infineon-bsc007n04ls6-datasheet-en.pdf) bản TDSON thường có Qg điển hình 94 nC ở 10 V. Không thay bằng biến thể khác ký hiệu chỉ dựa vào tên gần giống. Đặt mua theo mã **BSC007N04LS6ATMA1**. [Trang hãng](https://www.infineon.com/part/BSC007N04LS6) và [Newark](https://www.newark.com/infineon/bsc007n04ls6atma1/mosfet-n-ch-40v-100a-175deg-c/dp/86AK4415) là đầu mối đối chiếu, chưa xác nhận hàng tại Việt Nam.
- [DRV8320H](https://www.ti.com/lit/ds/symlink/drv8320.pdf) có MODE nối GND. IDRIVE 75 kΩ lên DVDD chọn 260/520 mA, VDS 75 kΩ xuống GND chọn 260 mV. Đây là phát hiện lỗi theo sụt áp FET, **không giới hạn 70 A**. Cần đo VGS ngay tại từng source, Miller, ringing, thời gian chuyển và chồng dẫn. Dead time đặt thử 75 tick, khoảng 625 ns nếu 120 MHz, phải đo cả trễ driver. Kiểm tra PA11 nFAULT và đường tắt bằng TP khi CPU mất điều khiển.
- Hai [LM61460](https://www.ti.com/lit/ds/symlink/lm61460.pdf) dùng cầu 100 kΩ / 24,9 kΩ cho khoảng 5,02 V, RT 33,2 kΩ, 4,7 µH và 4 × 22 µF mỗi ngõ ra. Soát vòng dòng nóng với [EVM](https://www.ti.com/lit/ug/snvu621d/snvu621d.pdf), dòng bão hòa và DCR nóng của cuộn cảm, điện dung hữu hiệu sau DC bias, ổn định khi tải bước. Hai nhánh dùng chung BUS và mass. Không có chuyển dự phòng giữa hai đầu 5 V.
- [INA293A3](https://www.ti.com/lit/ds/symlink/ina293.pdf) lấy mẫu sát hai mép trong pad [WSLP5931](https://www.vishay.com/docs/30176/wslp3921-wslp5931.pdf). Cần đo ảnh hưởng dòng qua vùng pad và tải điện dung cáp. [ADS1115](https://www.ti.com/lit/ds/symlink/ads1115.pdf) và [TMP100](https://www.ti.com/lit/ds/symlink/tmp100.pdf) là cảm biến giám sát, không điều khiển ngắt công suất. Đọc TMP100 là nhiệt độ PCB gần bank thấp, không phải Tj.

## Vùng cần gia cố trên bo nguồn

[Mô hình PDB](tools/bus.py) áp dụng cùng phương pháp cho từng lớp độc lập ở 200 và 125 µm. Giả thiết các nhóm via ở bốn cặp đầu ra được nối với tải đẳng thế, toàn bộ dòng đến từ một pack, đồng 70 µm ở 20 °C. Các điểm tiếp xúc là các via khoan 0,30 mm ở pad/nhóm FET tương ứng. Chỉ giải từng tấm đồng riêng. Không dùng mô hình này để suy ra phân dòng toàn stack.

| Đường trong [kết quả](views/bus_dc.csv) | Điện trở xấp xỉ | Tổn hao nếu riêng lớp này dẫn 100 A | Nếu dẫn 280 A |
|---|---|---|---|
| In2 từ cụm OR A hoặc B đến shunt | 0,232 mΩ | 2,32 W | 18,2 W |
| In3 từ shunt ra bốn cực dương | 0,121 mΩ | 1,21 W | 9,5 W |
| In1 từ các cực âm ESC về A− | 0,223 mΩ | 2,23 W | 17,5 W |
| In1 từ các cực âm ESC về B− | 0,355 mΩ | 3,55 W | 27,8 W |

**Ưu tiên kiểm tra đường hồi B−** vì xa cụm đầu ra hơn. Các lớp GND ngoài cũng chia dòng nên không cộng trực tiếp bảng này vào tổng nhiệt. Ngoài ra còn thiếu điện trở thân via, đường dương từ pack tới source, dây, tiếp điểm và shunt. Cần đo sụt áp Kelvin và lập bản đồ nhiệt từng trường hợp một pack. Nếu cần tải lớn kéo dài, ưu tiên thử thanh đồng song song cho các đường hồi, SUM và BUS riêng biệt, giữ nguyên đường qua shunt và cách điện giữa các nút. Chưa có thanh đồng trong layout hiện tại.

## Hai pack và phanh tái sinh

Mỗi pack có [LM74700-Q1](https://www.ti.com/lit/ds/symlink/lm74700-q1.pdf) và bốn BSC010N04LS6 song song. Cực âm chung. Pack có điện áp tại đầu vào cao hơn thường cấp trước. Mạch kia tự dẫn khi BUS giảm. Không có chuyển mạch theo phần trăm pin, cân bằng dòng bắt buộc, BMS, cách ly lỗi chập BUS hay ngắt hoàn toàn dòng thuận qua diode thân. Pin còn lại, dây, cầu chì và jack phải tự gánh được tải sau chuyển. Độ sụt và độ trễ còn phụ thuộc điện tích cổng của cả bốn FET, cảm kháng dây và nội trở pack. Chưa cho phép thay pin khi có tải hoặc kết luận chuyển không gián đoạn.

**Phải xử lý năng lượng tái sinh trước khi thử motor.** Hai ngõ OR chặn đường sạc ngược về pin khi phanh. TVS SMBJ18CA ở đầu pin và SMCJ18A ở BUS chỉ hỗ trợ xung ngắn. TLV3201, UCC27517 và Q9 điều khiển điện trở xả ngoài J15–J16. Với V3 = 3,3 V, Vref = 1,65 V, ngưỡng lý tưởng là 1,65 × (1 + 100/10 + 100/330) ≈ 18,65 V và nhả khoảng 17,65 V. Phải đo dung sai, trễ, dao động, nhiệt và mức đỉnh ngay tại cầu. Nếu mất 5VA thì mất nguồn so sánh, mất 5VB thì mất driver. Chưa có bảo vệ độc lập khi mất một nguồn hoặc Q9 chập.

Ví dụ **để ước tính**, 0,47 Ω ở 18,65 V chịu gần 40 A, 740 W tức thời, 74 J trong 100 ms. Chưa chọn điện trở. Định cỡ theo năng lượng bốn rotor và cánh, biên độ và tần suất xung đo được. Kiểm tra SOA Q9 ở VGS thực, dùng điện trở xung ít cảm, cầu chì nhiệt và đường bảo vệ độc lập. Đặt xa pin và nhựa. Cần kiểm tra xung áp do chiều dài dây PDB–ESC và bố trí bổ sung bảo vệ ngay tại ESC nếu cần.

## Vật tư ngoài BOM PCB

[Bảng phụ kiện và số lượng](accessories.csv) tách riêng các mục cần đo trên mẫu trước khi mua.

- Cáp tín hiệu, 10 điện trở bảo vệ dây sense và bốn cặp dây DC theo [bảng đấu nối](WIRING.md). Hai bộ dây nguồn có cầu chì DC, chống cắm ngược cơ khí, nạp trước và ngắt khẩn. Chọn theo dòng dây, dòng cắt lỗi và năng lượng tụ thực.
- J13 và J14 có pad cách 5 mm cho tụ ngoài. Điểm khởi đầu để mô phỏng là 2 × 1.000 µF 35 V low ESR, kiểm dòng ripple, nhiệt, khối lượng và gá. 2 mF lý tưởng chỉ duy trì được 1 V sụt trong 28,6 µs ở 70 A hoặc 7,1 µs ở 280 A, chưa tính ESR. Phải đánh giá thêm tụ sát cầu.
- Điện trở xả, bảo vệ khi mạch xả lỗi, gá tản, pad cách điện, quạt, trụ cách điện, bộ pogo và dây đo nhiệt độc lập.
- BOM chưa chốt toàn bộ mã đặt hàng thụ động. Kiểm tra công suất và điện áp chịu đựng từng linh kiện, X7R hoặc tương đương theo nhiệt độ, dung sai chia áp và khả năng mua đúng hậu tố package.

## Các bước bắt buộc trước khi bay

1. **Trước đặt PCB** kiểm tay chân IC với datasheet, gồm [AT32F421](https://www.arterychip.com/download/DS/DS_AT32F421_V2.02_EN.pdf) QFN32 5 × 5, pad tản nhiệt, stencil RJR, shunt và hướng jack. Review đường hồi gate, tụ sát VM, nhiễu BEMF, khoảng hở mối hàn và dòng tại cổ chai SUM/BUS/GND. Mô phỏng hoặc đo điện trở bốn dây trên mẫu đồng. Chỉnh lại bề rộng hoặc thêm thanh đồng nếu cần.
2. **Xác nhận nhà máy**. ESC F công suất, In1 GND, In2 pha, In3 BUS, In4 V3 và tín hiệu, In5 tín hiệu, In6 GND, B logic. Có via mù F–In3 và In4–B cùng via xuyên. PDB F công suất, In1 GND, In2 BATA/SUM/BATB, In3 BUS, In4 tín hiệu và 5 V, B đo lường. Cần lấp, làm phẳng và mạ phủ via trong pad. Xác nhận khả năng làm via 0,40/0,20 và 0,60/0,30 mm, track/gap nhỏ tới 0,125 mm, độ dày đồng và chu kỳ ép lớp. Chưa chốt stackup. Chi phí phần này có thể cao dù quạt phổ thông.
3. **Bàn thử không cánh**, nguồn giới hạn dòng, tải giả, che chắn và ngắt khẩn. Đo cách điện tản với mọi net, kiểm cực tính, giữ bốn EN thấp, đo nguồn, dòng nghỉ, thử nạp và đọc lại từng chip. Thử riêng hai BEC và đồng thời tới 5 A mỗi nhánh kể cả tải nội bộ, theo dõi ripple, sụt áp và nhiệt tới ổn định ở biên áp vào.
4. **Giả lập hai pin**. Đo sai số từng cell, đảo thứ tự mức điện áp A/B bằng nguồn giả lập, thử thiếu một dây sense, mất nguồn cảm biến, rút tải từng nguồn có kiểm soát. Ghi BUS tại cả hai PCB, VGS, dòng ngược, 3V3 và 5 V trong mọi chuyển tiếp. Xác minh không reboot hoặc mất điều khiển. Thử mạch xả độc lập với năng lượng giới hạn, kể cả lỗi BEC.
5. **Cầu công suất**. Chạy từng kênh với tải thử nhỏ, đầu dò vi sai, xác minh dead time, đủ áp gate, thứ tự pha, BEMF, chiều quay, DShot và TLM. Sau đó dùng bệ tải có che chắn để đo tăng tốc, phanh và mất đồng bộ. Dừng nếu có xung vượt biên thiết kế, điểm nóng hoặc mất tín hiệu. So nhiệt độ TMP100 với cặp nhiệt tại FET, via, shunt, OR, BEC và dây, có gió và mất quạt. Chỉ công bố dòng và thời lượng đã đo an toàn trên cả bốn kênh đồng thời.
