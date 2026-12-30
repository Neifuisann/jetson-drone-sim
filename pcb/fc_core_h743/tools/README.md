# Script sinh sơ đồ và bo

Bản sao của bộ script đã vẽ v0.4 tới v0.9 (2026-12-26). Đường dẫn trong file còn trỏ tới thư mục tạm `S=...` ở đầu mỗi script, phải sửa trước khi chạy.
**Chạy lại sẽ ghi đè `fc_core_h743.kicad_sch` và `.kicad_pcb`**, kể cả phần sửa tay trong KiCad.

- `runsch.sh`: `sch.py` vẽ sơ đồ, chạy ERC, xuất netlist.
- `multi.sh`: `place.py` + `route.py` đi dây 4 biến thể song song (khoảng 75 giây). `runpcb.sh post`: đổ đồng, chạy DRC.
- `astar.c`: bộ tìm đường, dịch bằng `gcc -O2 -shared -fPIC -o astar.so astar.c -lm`.
- `pincheck.py`: so chân MCU với PX4 `fmu-v6c`. `silkcheck2.py <bo>`: so chữ in cạnh cổng với tín hiệu thật.
- `decor.py <bo cũ> <bo mới>`: vẽ lại lớp in lụa (nhãn, biểu tượng, hình mặt sau), không đụng dây và linh kiện. `art.py`: bút vẽ và biểu tượng; `motif.py`: hành, baguette, cúp, cà rốt, equalizer. Chữ dùng font URW Gothic, đã đổi thành đa giác nên máy khác mở vẫn đúng.
- v0.5 lên v0.6: `fix6a.py` (thêm bộ lọc, dùng `r6.py` đi dây), `fix6i.py` (dời riêng U24), `dang6.py` (cắt dây cụt), rồi `decor.py`.
- v0.7: `sch.py` đã gồm `ed7.py`; `fix7.py` bỏ nút RESET trên bo, `fix8.py` dời nút BOOT. `hatch.py <bo vào> <bo ra> 0.25 0.5 3.4`: đan lưới mắt cáo, chạy sau cùng.
- `sim/emi.py <bo> <tên> [loc] [bead,c100n]`: phát xạ EMI, dùng bộ giải `sim/mom.py`. `sim/mux6.py`: vì sao không dùng TPS2116; dịch `mux6.c` bằng `gcc -O2 -shared -fPIC -o mux6.so mux6.c -lm`.
- `fix5.py`: đưa bo v0.4 lên v0.5 (thêm 7 linh kiện phần nguồn, đi dây cục bộ). `sim/`: các mô phỏng trong `KIEM_THU.md`; `ng.py` gọi thư viện ngspice có sẵn của KiCad.
- v0.8: `ed8.py` thay TPD4F003 trong `sch.py`; `pl9.py` tìm chỗ đặt (kết quả `new9.json`), `fix9.py` đi dây, `cont9.py` đi tiếp các dây còn hở. `sim/emi8.py`: EMI với linh kiện mới (`CP=22` thử thêm tụ 22 pF).
- `dat_hang.py <netlist> <bo> <thư mục>`: BOM, tọa độ hàn JLCPCB, giá và tồn kho lúc chạy. `jlcpcb.kicad_dru`: luật của JLCPCB cho DRC. `ve_gerber.py <gerber> <png>`: vẽ lại Gerber để kiểm bằng mắt.
- v0.9: `ed9.py` đổi linh kiện trong `sch.py`, `fp9.py` vẽ footprint khe thẻ và nút, `fix10.py` dời và đi dây (chỗ đặt ở `new10.json`), `cont10.py` làm gọn, `post10.py` dọn mẩu thừa, rồi `dang6.py`, `hatch.py`, `decor.py`.
- `kiem/`: kiểm độc lập (2026-12-27). `dump.py` đọc netlist, `gnet.py` dựng lại mạch từ Gerber, `fpcmp.py` và `pins.py` so pad và tên chân với thư viện LCSC/EasyEDA, `rot.py` tính `goc_xoay_lcsc.json` cho CPL, `smf.py` đổi pad D1/D2/D8. Chạy trong một thư mục có sẵn bản sao bo ở `strict/` hoặc `new/`.
- `lua/`: vẽ lại chữ in từ v0.9c (2026-12-27), `lua/chay.sh <bo vào> <bo ra>`. Dùng thay `decor.py`. `ten.py` sắp tên linh kiện bằng quy hoạch nguyên, `sau.py` xếp nhãn mặt sau và mũi tên, `khe.py` đo khe hở giữa chữ và pad.
