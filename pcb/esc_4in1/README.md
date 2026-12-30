# Machimito Quad 4S · AM32 · mẫu 0.1

**Bản thiết kế để review. Chưa đủ điều kiện đặt sản xuất, đấu LiPo hay bay.** 70 A/kênh là mục tiêu thử xung, chưa có thời gian xung hoặc dòng liên tục được xác nhận. Hai BEC đặt mục tiêu mỗi nhánh 5 V 5 A liên tục. Chưa có mẫu thật để kiểm tra nhiệt, đổi nguồn, điều khiển motor hoặc lắp quạt.

Tách thành **hai PCB** cùng biên dạng FC để mặt trên ESC dành cho 24 MOSFET và tản nhiệt. Bo nguồn nằm giữa FC và ESC, dùng chung cho cả bốn motor. Đổi lại phải thêm bốn cặp dây DC và trụ cao hơn. FC gốc giữ nguyên.

| Bo KiCad 10 | Sơ đồ | Layout đã đi dây | Vật tư | Kiểm tra |
|---|---|---|---|---|
| [ESC 8 lớp](esc/esc.kicad_pro) | [Mạch motor](esc/esc.kicad_sch) | [ESC](esc/esc.kicad_pcb) | [BOM](esc/BOM.csv) | [ERC](esc/erc.rpt) · [DRC](esc/drc.rpt) |
| [Nguồn 6 lớp](power/power.kicad_pro) | [Mạch nguồn](power/power.kicad_sch) | [PDB](power/power.kicad_pcb) | [BOM](power/BOM.csv) | [ERC](power/erc.rpt) · [DRC](power/drc.rpt) |

| ESC · mặt công suất | ESC · mặt điều khiển |
|---|---|
| ![Mặt trên ESC](views/esc_top.png) | ![Mặt dưới ESC](views/esc_bottom.png) |
| **Nguồn · mặt công suất** | **Nguồn · mặt đo lường** |
| ![Mặt trên PDB](views/power_top.png) | ![Mặt dưới PDB](views/power_bottom.png) |

Xem [đấu dây và đo cell](WIRING.md) trước khi làm cáp. Xem [giới hạn điện, nhiệt và kế hoạch thử](REVIEW.md) trước khi làm mẫu.

## Cơ khí và đường nhiệt

- Hai PCB 77 × 55 mm, tâm lỗ cách nhau 69 × 47 mm. Nhìn từ mặt F, lấy góc trái trên làm gốc, bốn lỗ NPTH Ø3,2 mm tại (4, 4), (73, 4), (4, 51), (73, 51) mm. Đã đối chiếu với [FC H743](../fc_core_h743/fc_core_h743.kicad_pcb).
- Gợi ý đặt ESC dưới cùng, úp mặt F ra ngoài cho quạt hút thoáng. Nhìn mặt F với chữ đúng chiều, M1 trên trái, M2 dưới trái, M3 dưới phải, M4 trên phải. Khi lật bo cần kiểm tra lại thứ tự motor trên khung. Đo khoảng hở dây, tụ ngoài, đầu GH và chiều cao cuộn cảm trước khi chốt chiều dài trụ. Mô hình WRL là hình bao đơn giản.
- [Bản in thử 1:1](mechanical/fit.svg) có vạch kiểm 20 mm. [DXF](mechanical/spreader.dxf) và [OpenSCAD](mechanical/spreader.scad) là bản thử tấm nhôm 2 mm, lõi 60 × 40 mm, bốn tai lỗ tròn Ø3,4 theo trụ M3. Dùng đệm dẫn nhiệt **cách điện** trên từng FET, cữ chặn lực ép và vòng cách điện. Phải đo khe thật, độ phẳng, cách điện và tránh mép hàn dây. Mặt drain hàn xuống đồng PCB vẫn là đường nhiệt chính của BSC007N04LS6.
- Khung nét đứt 63 × 43 mm lấy từ ảnh quạt Pi. Chưa xác minh khoảng chốt hay bậc đế. Không khoan xuyên PCB theo số 57/40 trong ảnh. Dự kiến tháo chốt nhựa và dùng gá kẹp riêng có chống rung trên tấm nhôm. Chưa có thiết kế kẹp theo mẫu quạt thực. Khi đặt giữa theo ảnh, hình chiếu của quạt lấn vào mép pad pha khoảng 0,15 mm và pad nguồn 0,10 mm. Phải có khe hở theo chiều cao kể cả phần thiếc và dây nhô lên, kiểm bằng mô hình lắp thật trước khi gia công. Thử nhiệt cả khi quạt dừng. Bo nguồn cũng cần luồng khí riêng.

## Điều khiển và firmware

Mỗi kênh có AT32F421K8U7, DRV8320HRTVR chế độ 6 PWM, 6 × **BSC007N04LS6ATMA1** 40 V, TMP100 và cụm SWD riêng. Nguồn logic 3,32 V chung cho bốn kênh từ LMR36510 trên ESC. Cấu hình [MACHIMITO_F421](firmware/esc.patch) áp dụng cho cả bốn chip.

| Chức năng | Mạch và target |
|---|---|
| DShot, phản hồi 1 dây, bootloader | PA2, TMR15, qua 33 Ω |
| PWM high / low của A, B, C | PA10/PB1, PA9/PB0, PA8/PA7 |
| BEMF A, B, C / trung tính ảo | PA5, PA4, PA0 / PA1 |
| Điện áp BUS | PA3, chia 11, hằng số AM32 110 |
| Dòng | Tổng qua CUR gửi về FC. PA6 xuống GND, NO_CURRENT_SENSE |
| UART telemetry / nFAULT | PB6 / PA11. Chưa có xử lý nFAULT riêng trong firmware |
| Nhiệt | TMP100 đọc riêng qua I²C. NO_TEMP_LIMIT tắt giới hạn theo nhiệt độ die chưa hiệu chuẩn. Hiện chưa có giảm tải tự động theo TMP100 |

Build trên máy phát triển bằng hai checkout [AM32](https://github.com/am32-firmware/AM32) và [AM32-bootloader](https://github.com/am32-firmware/AM32-bootloader) có các revision đã ghim trong script. Cần GNU Make, Git và arm-none-eabi-gcc. Script lấy thêm bản sửa ADC từ [firmware trong repo](../../real/firmware/am32_micoair_f421/am32_v2.22_f4a_4in1_f421_adc_fix.patch), tạo thư mục mới, [kiểm tra hai tệp HEX](firmware/check_hex.py), in SHA-256 và không nạp chip.

```bash
cd pcb/esc_4in1
firmware/build.sh /path/to/AM32 /path/to/AM32-bootloader /tmp/machimito-f421-new
```

Bản build thử trên máy này nằm trong `firmware/out/` kèm SHA256SUMS, bỏ qua khi đưa lên Git. Đã biên dịch với GCC Arm 10-2020-q4-major. Bootloader PA2 V20 dùng 2.824 byte FLASH và 28 byte DEVINFO. App 2.22 dùng 23.252 byte FLASH, 3.712 byte RAM. Địa chỉ theo linker hiện tại là boot 0x08000000, app 0x08001000, đầu vùng cấu hình 0x08007C00. Giữ đúng cặp boot/app này, kiểm tra linker và readback trước khi cho phép driver hoạt động. Chưa xác nhận kết nối thực qua passthrough, BEMF, khởi động có tải hoặc mất đồng bộ với motor 10–12 inch.

## Kiểm tra lại

Từ thư mục này, dùng KiCad 10 kèm thư viện chuẩn và Python pcbnew. Báo cáo ERC/DRC là kết quả trên tệp đã lưu. Có thể chạy lại mà không tạo lại layout.

```bash
for p in esc power; do
  kicad-cli sch erc "$p/$p.kicad_sch" -o "$p/erc.rpt" --exit-code-violations
  kicad-cli pcb drc "$p/$p.kicad_pcb" --schematic-parity --refill-zones -o "$p/drc.rpt" --exit-code-violations
done
/usr/bin/python3 -B tools/check.py
```

[Kiểm thử](tools/check.py) đọc PCB độc lập với mã tạo bo, so lỗ và jack với FC, kiểm tra cực tính cầu motor và đường nguồn, mô phỏng dữ liệu ADC, lỗi dây và nhiệt độ. ERC/DRC không kiểm chứng pinout datasheet, chiều lắp, sự ổn định nguồn hay dòng cho phép. Symbol tùy biến dùng nhiều chân thụ động. Xem danh sách kiểm tra bị bỏ qua ở cuối báo cáo DRC.

[design.py](tools/design.py) định nghĩa linh kiện, net và tọa độ. **Chỉ chạy** `tools/both.sh route` **trong bản sao** nếu muốn tạo lại cả hai bo vì lệnh ghi đè mọi sửa tay. Cần g++ C++17, [sx.py](../fc_core_h743/tools/sx.py) và tệp dự án FC làm mẫu. Chạy `tools/views.sh` cho ảnh và `python3 tools/carrier.py` cho gá. Tính lại [điện trở pha](views/phase_dc.csv) bằng `/usr/bin/python3 tools/copper.py > views/phase_dc.csv` sau khi lưu vùng đồng đã đổ, cần NumPy, SciPy và OpenCV.

Tính riêng các đường trên bo nguồn bằng `/usr/bin/python3 -B tools/bus.py > views/bus_dc.csv`. [Đánh giá đường hồi pin B](REVIEW.md#vùng-cần-gia-cố-trên-bo-nguồn) là một mục cần xử lý trước khi chốt công suất.
