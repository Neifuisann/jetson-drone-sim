# Machimito ESC 1 kênh / bo chia nguồn, v0.1

Một PCB 34 × 35 mm, 4 lớp, đặt 5 tấm giống nhau. Bốn tấm hàn **mặt trên** làm ESC (mỗi tấm một motor), tấm thứ năm hàn **mặt dưới** làm bo chia nguồn có jack 8 chân về FC. Thiết kế ngày 2026-12-27, rút từ [ESC 4 trong 1](../esc_4in1/README.md). **Chưa đặt làm, chưa đo thật.**

| ESC, hàn mặt trên | Chia nguồn, hàn mặt dưới |
|---|---|
| ![ESC](outputs/dat_hang/esc_mat_tren.png) | ![Chia nguồn](outputs/dat_hang/pdb_mat_duoi.png) |

- File KiCad: `esc_1ch.kicad_pro`. Gói đặt hàng: `outputs/dat_hang/`. Cách hàn, đấu dây, thử lần đầu: [HUONG_DAN.md](HUONG_DAN.md).
- Mỗi ESC: 6 × BSC007N04LS6, driver FD6288Q, AT32F421K8U7 chạy AM32 (dùng lại file HEX `MACHIMITO_F421` của bo 4 trong 1, cùng chân MCU).
- Bo chia nguồn: shunt 0,2 mΩ, INA180A2, 10 mV/A (100 A/V), TVS, JST-GH 8 chân cùng thứ tự với J4 ESC1 của FC.
- **Không có BEC 5 V** và không có lỗ bắt vít.

## So với ESC 4 trong 1

| | 4 trong 1 | Bo rời |
|---|---|---|
| PCB | ESC 8 lớp + nguồn 6 lớp, 77 × 55 mm | một loại, 4 lớp, 34 × 35 mm |
| Driver | DRV8320H | FD6288Q, khoảng 0,4 USD |
| Đo dòng | tổng, trên bo nguồn | tổng, trên bo chia nguồn |
| BEC 5 V, đo từng cell, nhiệt kế | có | bỏ |

## Kiểm tra đã làm (2026-12-27, chỉ trên file thiết kế)

| Kiểm | Kết quả |
|---|---|
| ERC, DRC, khớp sơ đồ với bo (KiCad 10.0.9) | 0 lỗi, 0 dây hở |
| Luật JLCPCB | 0 lỗi (chỉ báo thiếu thư viện vì kiểm trên bản sao) |
| Dựng lại mạch từ Gerber và file khoan | 271 chân, 67 đường: 0 hở, 0 chập; khe nhỏ nhất khoảng 0,14 mm |
| Tên chân IC, diode, FET so với LCSC | khớp |

Luật `lib_footprint_mismatch` bị tắt trong project vì nét lụa thừa của footprint đã được bỏ.

## Tổn hao tính được (đồng 1 oz ngoài, 0,5 oz trong, 80 °C)

| | 10 A | 70 A |
|---|---|---|
| Đồng: đường + | 0,11 W | 5,4 W |
| Đồng: đường GND | 0,08 W | 4,2 W |
| Đồng: hai pha đang dẫn | khoảng 0,08 W | khoảng 3,7 W |
| Rds(on) hai FET | 0,14 W | 6,9 W |
| Tổng, chưa kể đóng cắt | khoảng 0,4 W | khoảng 20 W |

Kể cả đóng cắt, thời gian chết và nguồn nội bộ, ở 10 A ước khoảng 1,5-2 W. Ở 70 A bo nóng trung bình khoảng 4 °C mỗi giây (ước từ nhiệt dung 5 J/K), điểm nóng nhanh hơn, nên 70 A chỉ là đỉnh vài giây.

Bo chia nguồn ở tổng 120 A, chưa tráng thiếc: thanh − 17 W, thanh + 6,7 W, pin tới shunt 4,9 W, shunt 2,9 W. Ở 40 A còn 1/9, tức khoảng 3,5 W tất cả. Vì vậy phải hàn dây đồng dọc hai thanh.

## Công cụ (`tools/`)

`mach.py` linh kiện, đường nối, chỗ cố định. `xep.py` + `xep.cpp` tự xếp linh kiện nhỏ (`vitri.json`). `sodo.py` sinh project và sơ đồ. `bo.py` + `day.cpp` đổ đồng, đi dây. `chu.py` chữ in và hình 3D. `nhiet.py` sụt áp và tổn hao đồng. `anh3d.sh` ảnh. `goi.sh` xuất Gerber, kiểm lại từ Gerber (`kiem/`), BOM. Chạy `bo.py` sẽ ghi đè bo đã sửa tay. Sau `chu.py` chạy lại `sodo.py`.
