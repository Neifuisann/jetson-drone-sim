# Đặt bo Machimito v0.9c

v0.9c chỉ khác v0.9b ở chữ in hai mặt, mạch và linh kiện giống hệt. v0.9b khác v0.9 ở pad của D1, D2, D8 (dài hơn cho dễ hàn) và góc xoay trong file CPL. Chữ in trên bo vẫn là v0.9.

Không dùng file v0.8 nữa: khe thẻ, nút và cầu chì của v0.8 khác chân.

## 0. Ướm trước khi đặt
In `in_ti_le_1_1.pdf` ở 100 % (không "fit to page"), đo cạnh dài phải đúng 77 mm, rồi đặt khe thẻ, nút, cổng USB-C và đầu GH thật lên giấy. Khe thẻ là món cần ướm nhất.

## 1. Đặt bo trống
Vào jlcpcb.com, bấm "Add gerber file", tải lên `Machimito_v0.9c_gerber.zip` (không giải nén). Kiểm các ô:

| Ô | Chọn |
|---|---|
| Layers | 4 |
| Dimensions | 77 x 55 mm (tự nhận) |
| PCB Qty | 5 |
| PCB Thickness | 1.6 mm |
| Surface Finish | ENIG (nên chọn), hoặc LeadFree HASL cho rẻ |
| Outer / Inner Copper | 1 oz / 0.5 oz |
| Via Covering | Tented |
| Min via hole | 0.3 mm |
| Mark on PCB | Remove Mark |

Thứ tự lớp: F_Cu (gtl), In1_Cu (g1, GND), In2_Cu (g2, 3,3 V), B_Cu (gbl).
Xem hình Gerber Viewer: có đủ 4 lớp, 4 lỗ bắt vít, 2 lỗ 1 mm ở khe thẻ, 4 khe dẹt ở cổng USB-C.

## 2. Nếu nhờ JLCPCB hàn
Bật "PCB Assembly", mặt Top, rồi tải lên `BOM_JLCPCB.csv` và `CPL_JLCPCB.csv`.
**Phải xem kỹ hình đặt linh kiện:** góc xoay trong file CPL tính theo footprint LCSC của từng mã, chưa thử với JLCPCB.
So chấm chân 1 của mọi IC, cực của D8, D3-D5 (D1, D2 là loại hai chiều, chiều nào cũng được) và hướng đầu cắm với ảnh `mat_tren.png`. Bật thêm "Confirm Parts Placement".
Khe thẻ J15 (MiSD-PP-9P-V2) không có mã ở JLCPCB nên phải tự hàn.

## 3. Nếu tự hàn
Mua theo `BOM_day_du.csv` (cột "Mã hãng" để tìm trên Taobao). Đặt thêm stencil ở JLCPCB.
Cần khí nóng hoặc bếp hàn: U6, U8, U9, U10, U13-U24 có chân nhỏ hoặc nằm dưới bụng.
Taobao chỉ có TPD4E02B04DQAR thì gắn được (cùng vỏ, cùng chân), nhưng chỉ chịu 3,6 V: không cắm thiết bị kéo tín hiệu lên 5 V.

Bo chưa được làm và đo thật lần nào. Trước khi cấp điện, làm theo danh sách đo trong `KIEM_THU.md`.
