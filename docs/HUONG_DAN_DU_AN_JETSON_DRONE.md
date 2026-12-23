# TÀI LIỆU HƯỚNG DẪN TOÀN DIỆN HỆ THỐNG JETSON DRONE

**Phiên bản tài liệu:** 2026-12-07 (một số dòng về FC cập nhật 2026-12-13)  
**Phạm vi:** Hướng dẫn chi tiết kiến trúc, đấu nối phần cứng, cấu hình mạng, cài đặt phần mềm, hiệu chuẩn cảm biến, quy trình kiểm thử (test), vận hành thực địa, mô phỏng, điều hướng tự hành và xử lý sự cố cho toàn bộ dự án Quadcopter Companion Computer (Jetson Nano + RealSense D430 + YDLIDAR S2 Pro + Holybro Kakute H7 / MicoAir FC).

> **CẢNH BÁO AN TOÀN QUAN TRỌNG (ĐỌC TRƯỚC KHI THAO TÁC):**
> 1. **Luôn tháo cánh quạt (props OFF)** khi cấp nguồn trên bàn, cắm cáp USB vào FC, kiểm tra cảm biến, thử động cơ (`motortest`) hoặc nạp firmware/tham số. Trên Kakute H7, `CBRK_USB_CHK = 197848` cho phép arm ngay cả khi đang cắm cáp USB.
> 2. **Trạng thái phần cứng (2026-12-04):** Motor 1 (trước-phải) đã từng tự ngắt giữa chuyến bay 2 lần (`log67` BLHeli_S và `log82`/`sess163` Bluejay sau 4,4 phút hover, dòng tụt `7,5 A -> 0 A` trong `80 ms`). **Tuyệt đối không bay thật** trước khi cô lập và khắc phục dứt điểm lỗi phần cứng kênh Motor 1 (ESC 4-in-1 kênh 1, mối hàn pha, giắc cắm hoặc motor).
> 3. **Không bao giờ đổi tham số FC** mà không sao lưu trước (`real/params/fc_backup/`). Sau mọi lần thay đổi tham số PX4 v1.17.0, **luôn reboot FC** và kiểm tra điện áp pin sống (`battery_status`) trước khi arm (tránh lỗi `DynamicSparseLayer`).
> 4. **Quyền `sudo` yêu cầu mật khẩu** trên cả Laptop, Jetson Nano và Raspberry Pi 5. Không chạy `pkill -f <tên>` khi `<tên>` xuất hiện trong chính dòng lệnh SSH/bash (sẽ tự giết shell); luôn dùng `pgrep -f "[x]yz" | xargs -r kill` hoặc dùng PID chính xác (`systemctl show -p MainPID --value <unit>`).

> **Cập nhật 2026-12-13 (sau phiên bản 2026-12-07 của tài liệu này):**
> - Kakute H7 chạy **PX4 v1.18.0** + các patch đã port từ 2026-12-08 (ảnh đang nạp: `px4_v1.18.0_kakuteh7_port12_local_tko_3motfix_bdshotfd_ihdg_gcc10_20261211.px4`, nạp 2026-12-12). Chi tiết: `real/firmware/px4_kakuteh7/README.md`, `docs/px4-v1.18-migration.md`. SITL trên laptop vẫn là v1.17.0.
> - ESC: DShot300 một chiều (`PWM_MAIN_TIM0/1 -4`) từ 2026-12-09 20:49; v1.18 không còn `DSHOT_BIDIR_EN`. BDShot300 + EDT đã làm motor 2 ngắt 3 lần (`log128`, `log131`, `log134`) nên đang tắt (`docs/kakute-h7.md`).
> - 3-motor FTC **đang tắt** (`FT_3MOT_EN 0`) từ 2026-12-11 (`docs/3motor-emergency-landing.md`).
> - Wi-Fi: từ 2026-12-09 Jetson tự phát AP 5 GHz `DroneJetson5G` tại `10.43.0.1` (mặc định khi khởi động); wfb-ng chỉ chạy sau `sudo bash ~/drone_ws/scripts/wifi_mode.sh wfb` (`docs/systems.md`, `docs/wfb-field.md`).
> - Các phần dưới đây nói "PX4 v1.17.0 đang nạp" là trạng thái của 2026-12-07.

---

## MỤC LỤC

1. [Tổng quan Hệ thống, Phần cứng & Mạng](#chương-1-tổng-quan-hệ-thống-phần-cứng--mạng)
2. [Cơ khí Khung Tarot T810, Bố trí Linh kiện & Thiết kế PCB](#chương-2-cơ-khí-khung-tarot-t810-bố-trí-linh-kiện--thiết-kế-pcb)
3. [Jetson Nano, Docker & Quản lý Hệ thống](#chương-3-jetson-nano-docker--quản-lý-hệ-thống)
4. [Camera Intel RealSense D430 & Hiệu chuẩn Kalibr](#chương-4-camera-intel-realsense-d430--hiệu-chuẩn-kalibr)
5. [LiDAR YDLIDAR S2 Pro: Đấu nối, Định vị ICP & Tránh vật cản](#chương-5-lidar-ydlidar-s2-pro-đấu-nối-định-vị-icp--tránh-vật-cản)
6. [Bộ điều khiển bay (Flight Controllers): Kakute H7, MicoAir & Hạ cánh 3 Động cơ](#chương-6-bộ-điều-khiển-bay-flight-controllers-kakute-h7-micoair--hạ-cánh-3-động-cơ)
7. [Hệ thống VIO (OpenVINS), Hợp nhất Cảm biến & Relocalisation Twin](#chương-7-hệ-thống-vio-openvins-hợp-nhất-cảm-biến--relocalisation-twin)
8. [Liên kết Thực địa (WFB-NG, Hotspot 5 GHz), Camera Bụng & Raspberry Pi 5](#chương-8-liên-kết-thực-địa-wfb-ng-hotspot-5-ghz-camera-bụng--raspberry-pi-5)
9. [Quy trình Vận hành Ngày bay (Flight Console & Pre-flight)](#chương-9-quy-trình-vận-hành-ngày-bay-flight-console--pre-flight)
10. [Hệ thống Mô phỏng (PX4 + Gazebo Harmonic & ArduPilot + Gazebo)](#chương-10-hệ-thống-mô-phỏng-px4--gazebo-harmonic--ardupilot--gazebo)
11. [Tự hành Cuộc thi UAV 2026 (Bảng C) & Chính sách Điều hướng RL](#chương-11-tự-hành-cuộc-thi-uav-2026-bảng-c--chính-sách-điều-hướng-rl)
12. [Công cụ Phát triển, Danh mục Script & Xử lý Sự cố (Gotchas)](#chương-12-công-cụ-phát-triển-danh-mục-script--xử-lý-sự-cố-gotchas)

---

## Chương 1: Tổng quan Hệ thống, Phần cứng & Mạng

### 1.1 Mục tiêu và Kiến trúc tổng thể

Dự án xây dựng trọn bộ ngăn xếp máy tính đồng hành (companion computer stack) cho quadcopter bay tự hành trong nhà và môi trường không có GPS (hướng tới cuộc thi UAV 2026 TP.HCM — Bảng C: bay qua các tòa nhà, cổng lệch, đường hầm và giao 3 kiện hàng bằng ArUco trong `< 5 phút`).

Cốt lõi của hệ thống trên máy bay:
- **Máy tính đồng hành:** NVIDIA Jetson Nano 4 GB (A02 carrier, L4T R32.7.1 / Ubuntu 18.04, ROS 2 Humble chạy trong Docker).
- **Cảm biến thị giác & độ sâu:** Intel RealSense D430 (cặp IR stereo `640×480` + bản đồ độ sâu chiếu chấm luân phiên `30 fps -> 15 Hz IR sạch + 15 Hz depth`).
- **Cảm biến quét 2D:** YDLIDAR S2 Pro (`360°`, `6 Hz`, `rmax 11,5 m`) dùng cho cả định vị bám bản đồ (ICP) và tránh vật cản.
- **Bộ điều khiển bay (FC) chính:** Holybro Kakute H7 v1.5 chạy PX4 `v1.18.0` tùy biến (từ 2026-12-08; trước đó `v1.17.0`), gắn thêm IMU ngoài BMI088 (I2C1) và cảm biến quang lưu + dTOF PB04 (UART6).
- **Truyền thông với FC:** Cầu nối tốc độ cao uXRCE-DDS qua cổng TELEM1 (`921600 baud`) dùng bộ chuyển USB-TTL 3,3 V (CP2102).
- **Truyền hình & điều khiển thực địa:** Liên kết WFB-NG (`5825 MHz`) hoặc Hotspot 5 GHz trực tiếp từ Laptop (`DroneLink5G`), truyền video H.264 phần cứng từ Camera bụng (`1280×720 @ 30 fps`) và IR trái (`640×480 @ 15 fps`) cùng HUD trạng thái `5 Hz`.

```
+-----------------------------------------------------------------------------+
|                        TRẠM MẶT ĐẤT (LAPTOP UBUNTU 24.04)                   |
|  flight_console.py / bench_gui.py / preflight.py / replay_laptop.sh / Sim   |
+-------------------+--------------------------------------+------------------+
                    | USB Gadget (192.168.55.1, ~36 MB/s)  | WFB-NG (10.5.0.2)
                    |                                      | hoặc AP 5G (10.42.0.x)
+-------------------v--------------------------------------v------------------+
|                     JETSON NANO 4 GB (L4T 18.04 + DOCKER)                   |
|  Host: bench_ctl.py (:8093), belly_cam.sh (RTP :5602), wfb-link / wlan0     |
|  Container [drone-ros:vio] (ROS 2 Humble, ROS_LOCALHOST_ONLY=1):            |
|    - rs_ir_pub.py (D430 USB 3) -----> /camera/infra{1,2} + /camera/depth    |
|    - ydlidar_s2.py (/dev/ttyTHS1) --> /scan (6 Hz)                          |
|    - px4_imu_to_ros (C++ DDS) ------> /fmu_imu (245 Hz gyro / 100 Hz accel) |
|    - OpenVINS (ov_msckf) -----------> /ov_msckf/poseimu (15 Hz)             |
|    - pos_supervisor.py -------------> /fmu/in/vehicle_visual_odometry (10Hz)|
|    - obstacle_px4.py ---------------> /fmu/in/obstacle_distance (12 Hz)     |
+------------------------------------+----------------------------------------+
                                     | USB-TTL 3.3 V -> USART1 (921600 baud)
                                     | uXRCE-DDS (UXRCE_DDS_CFG=101)
+------------------------------------v----------------------------------------+
|               FLIGHT CONTROLLER: HOLYBRO KAKUTE H7 v1.5 (PX4 v1.17.0)       |
|  - SPI4: ICM-42688P (Gyro 792 Hz)  | - I2C1: BMI088 (Accel 400 Hz), Baro    |
|  - UART4: ELRS CRSF (250 Hz)       | - USART6: PB04 Flow + dTOF (50 Hz)     |
|  - USART3: GPS BLITZ M10 (9.3 Hz)  | - TIM2/3: 4x DShot300 (Bluejay 0.21)   |
+-----------------------------------------------------------------------------+
```

### 1.2 Danh mục toàn bộ Phần cứng & Máy tính trong Dự án

| Tên gọi | Phần cứng | Hệ điều hành / Firmware | Đường dẫn thiết bị / Cách truy cập |
|---|---|---|---|
| **Laptop** | Máy phát triển (`~/Desktop/jetson`) | Ubuntu 24.04, ROS 2 Jazzy, Gazebo Harmonic, PX4 v1.17 SITL, Docker (`kalibr` Noetic) | Cục bộ (`source scripts/env.sh` cho ROS) |
| **Jetson** | Jetson Nano 4 GB (Maxwell), carrier A02 | L4T R32.7.1 / JetPack 4.6.1 / Ubuntu 18.04, Python 3.6; ROS 2 Humble **chỉ trong Docker** | `ssh jetson` (USB `192.168.55.1`), AP riêng của Jetson `10.43.0.1` (mặc định từ 2026-12-09), WFB `10.5.0.2` (chế độ wfb), AP laptop `10.42.0.x` |
| **Bench (Bàn thử)** | Jetson + RealSense D430 + Omnibus F4 Pro (USB) + 2 mạch buck | ArduPilot 4.8.0 (MPU6000) | `/dev/serial/by-id/usb-ArduPilot_omnibusf4pro_*` (trên Jetson) |
| **Kakute H7 (FC chính)** | Holybro Kakute H7 v1.5 + BMI088 + PB04 + M10 GPS | PX4 v1.18.0 tùy biến từ 2026-12-08 (3-motor FTC có trong firmware, đang tắt) | `/dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00` (BL: `usb-ArduPilot_KakuteH7-BL_*`) |
| **ArduPilot Drone** | MicoAir743v2 + MTF-01P (UART1) | ArduCopter 4.8.0 (`2959cdfa` + patch `FLOW_OPTIONS 2`, không baro) | `/dev/serial/by-id/usb-ArduPilot_MicoAir743v2_*` (nạp qua SWD) |
| **PX4 Drone (cũ)** | MicoAir H743 V3DUAL (BMI088 + ICM-42688P), dual GPS, flow | PX4 1.18 beta (`v3b-handoff`) | Chỉ phân tích log trong `~/Documents/log_bay` |
| **Raspberry Pi 5** | Pi 5 + Camera Module 3 | Debian 13 (`libcamera 0.8`, `picamera2 0.3.37`) | `ssh duonganthinh@10.42.0.27` (Ethernet), stream `http://10.42.0.27:8000/` |

> **Lưu ý nhận diện board MicoAir:** Hai board MicoAir (PX4 và ArduPilot) có ngoại hình giống hệt nhau. Luôn kiểm tra `/dev/serial/by-id/` hoặc bản tin MAVLink `HEARTBEAT` trước khi kết nối hay nạp tham số. Kiểm tra cổng đang bị chiếm bởi Mission Planner bằng `fuser /dev/ttyACM*`.

### 1.3 Bản đồ Mạng, Địa chỉ IP & Thứ tự ưu tiên kết nối

Công cụ `python3 real/laptop/jetson_link.py` tự động dò và chọn đường truyền tốt nhất tới Jetson theo thứ tự ưu tiên giảm dần:

| Ưu tiên | Kênh kết nối | IP Laptop | IP Jetson | Tốc độ / Độ trễ đo được | Mục đích sử dụng |
|---|---|---|---|---|---|
| **1** | Cáp USB Gadget (`enx7e76ff4e7d42`) | `192.168.55.100` | `192.168.55.1` | `~36 MB/s` | Copy bag lớn (`rsync`/`scp`), sync code, debug trên bàn |
| **2** | Radio WFB-NG (`wfb-tun`, kênh 165) | `10.5.0.1` | `10.5.0.2` | `~13 Mbit/s` on-air, ping `5,7 ms` TB | Điều khiển thực địa tầm xa + video H.264 độ trễ thấp |
| **3** | Hotspot 5 GHz Laptop (`DroneLink5G`, `wlp1s0`) | `10.42.0.1/24` | `10.42.0.x` (DHCP) | `156/117 Mbit/s`, ping `1,74 ms` TB, `0%` loss | Thay thế chính khi card WFB trên laptop hỏng; 1 chặng trực tiếp |
| **4** | Wi-Fi dự phòng (VD: `Mikudayo`, `B4-520 5G`) | DHCP | Lưu trong `~/.cache/bench-vio/wifi_ip` | `~7–13 MB/s` (bị giới hạn trên USB 2) | Dự phòng (hotspot điện thoại 2 chặng có jitter `100–500 ms`) |

**Các lệnh SSH và chia sẻ mạng chuẩn:**
```bash
# 1. SSH qua cáp USB
ssh jetson

# 2. SSH qua WFB-NG (không phụ thuộc cáp USB)
ssh -o HostName=10.5.0.2 -o HostKeyAlias=neifui-desktop.local jetson

# 3. Xem IP Wi-Fi của Jetson khi đang cắm cáp, rồi SSH qua IP đó (an toàn khi rút cáp)
ssh jetson ip -4 -o addr show wlan0
ssh -o HostName=<IP_WIFI> -o HostKeyAlias=neifui-desktop.local jetson-wifi

# 4. Kiểm tra kênh đang kết nối tới Jetson
python3 real/laptop/jetson_link.py
```

> **Cảnh báo mDNS (`neifui-desktop.local`):** Khi cáp USB đang cắm, `neifui-desktop.local` phân giải về `192.168.55.1`. Mọi phiên làm việc cần sống sót sau khi rút cáp USB phải kết nối trực tiếp bằng IP Wi-Fi/WFB kèm `-o HostKeyAlias=neifui-desktop.local`.

**Chia sẻ Internet từ Laptop sang Jetson qua cáp USB (tạm thời, mất sau reboot):**
- Trên Laptop (cần `sudo`): bật `ip_forward` (`sysctl -w net.ipv4.ip_forward=1`) và NAT `MASQUERADE` ra giao diện internet (`wlp1s0`).
- Trên Jetson (cần `sudo`): `sudo ip route add default via 192.168.55.100` và thêm `nameserver 8.8.8.8` vào `/etc/resolv.conf`.

### 1.4 Cấu trúc Thư mục Dự án

| Vị trí | Nội dung chính | Nơi chạy |
|---|---|---|
| `scripts/`, `sim/` | Kịch bản mô phỏng PX4 + Gazebo Harmonic, đánh giá VIO, batch test | Laptop (Ubuntu 24.04, ROS 2 Jazzy) |
| `sim/ap/` | Mô phỏng ArduCopter SITL + Gazebo + OpenVINS, bài thi P2P Bảng C | Laptop (cần `~/src/ardupilot_gazebo`, `~/src/ap_bins`) |
| `real/jetson/` | Toàn bộ node ROS 2, `vio_bench.sh`, `bench_ctl.py`, `pos_supervisor.py`, `obstacle_px4.py`, Dockerfile | Sửa trên Laptop → đẩy lên Jetson (`~/drone_ws/scripts/`) qua `sync.sh` |
| `real/openvins_bench/` | File cấu hình OpenVINS & file hiệu chuẩn Kalibr (`imucam_kalibr_*.yaml`, `imu_kakute_*.yaml`) | Đẩy lên Jetson (`~/drone_ws/openvins_bench/`) |
| `real/laptop/` | `flight_console.py`, `preflight.py`, `bench_gui.py`, `field_start.sh`, công cụ WFB/AP, replay & phân tích ULog | Laptop |
| `real/kalibr/` | Docker `kalibr` (ROS Noetic), script chuyển bag và chấm sai số AprilGrid | Laptop |
| `real/loopclose/` | Định vị LiDAR ICP (`scan_loc.py`) và Relocalisation Twin (`lc.py`, `fuse.py`, `sp_onnx.py`) | Laptop (offline) / Jetson (`lidar_loc.py`) |
| `real/firmware/`, `real/params/` | Bản vá firmware PX4/ArduPilot, file `.px4` đã biên dịch, bộ tham số và sao lưu `fc_backup/` | Nạp vào FC từ Laptop |
| `rl/` | Môi trường huấn luyện RL 2D, script Kaggle/Colab, xuất trọng số NumPy `rl_policy.npz` | Laptop / Kaggle / Colab → chạy shadow trên Jetson |
| `pcb/` | Các thiết kế mạch FC KiCad (`4_layersV3`, `6_layers_IOMU`, `rover_drone_h743`) | Laptop (KiCad 10) |
| `data_bench/`, `logs/` | Dữ liệu ghi ROS 2 bag (`rec_<UTC>`), log console (`flight_sessions/`), log mô phỏng (git-ignored) | Laptop (copy từ Jetson `~/drone_ws/data/` qua cáp USB) |

---

## Chương 2: Cơ khí Khung Tarot T810, Bố trí Linh kiện & Thiết kế PCB

### 2.1 Khung Quadcopter Tarot T810 (`docs/frame-t810-quad.md`)

Khung sử dụng cặp tấm carbon Tarot TL9604 (`207,2 × 212,5 × 2,0 mm`; tấm trên `~95 g`, tấm dưới `~81 g`) ghép thành cấu hình chữ X `45°`:
- **Tay đòn (Arms):** 4 ống carbon `16 × 14 mm` giữ nguyên chiều dài `250 mm`, điểm chặn ống ở bán kính `r = 55 mm` (lỗ dây `Ø10 mm`), tâm động cơ ở `r ≈ 280 mm` (trục cơ sở wheelbase `560–570 mm`).
- **Hệ động lực:** Động cơ XRotor 3115 900KV, cánh 10 inch, pin 4S (`~15,3–16 N` lực đẩy tối đa/motor). Tần số quay 1P: `70 Hz` (hạ độ cao), `111 Hz` (hover), `169 Hz` (full ga).
- **Lý do chọn ống 250 mm (tránh 210–230 mm):**
  - Ống `210–230 mm` có tần số cộng hưởng uốn bậc 1 ở `108–129 Hz` — **trùng trực tiếp tần số 1P lúc hover (`111 Hz`)**, gây rung nặng.
  - Ống `250 mm` có mode bậc 1 ở `~88,5–91 Hz` (nằm giữa hạ độ cao và hover), không bị thân che cánh (`0%` blockage), khoảng hở đầu cánh `149 mm`. Yêu cầu áp dụng bộ PID tăng độ lợi `real/params/kakuteh7_px4_t810_frame.params` (rate P/I/D roll/pitch ×1,2, yaw ×1,5).
- **Kẹp tay đòn in 3D (`real/frame/t810_quad/out/t810_quad_print.zip`):**
  - Dùng bản tối ưu tô-pô `arm_clamp_A_topo.stl` + `arm_clamp_B_topo.stl` (`13,6 g`/nửa, tổng 8 nửa `109 g`, in đặc 100% hoặc `>= 6` tường, lớp `0,2 mm`, không cần support).
  - **Vật liệu bắt buộc: PETG (tuyệt đối không dùng PLA)** vì PLA bị dão (creep) dưới lực siết bu-lông và mềm ở `~55 °C`.
  - **Lực siết bu-lông kẹp (4 × M3×40 + đai ốc nyloc mỗi tay, 16 bộ):** siết vừa tay ở **`~0,25 N·m`** (`~400 N`/bu-lông: siết tới khi kẹp hết rơ rồi xoay thêm 1/4 vòng). **Không siết tới `0,5 N·m`** (ứng suất `13,5 MPa > 10 MPa` giới hạn dão PETG sẽ làm lỏng dần). Kiểm tra lại độ chặt sau các chuyến bay đầu.
- **Khoan lỗ tấm carbon:** Mỗi tay dùng 1 lỗ sẵn `(28,60; 49,80) mm` (lỗ dưới `Ø5,7 mm` cần long đền `OD 9 mm`) + 3 lỗ khoan mới `Ø3,2 mm` ở góc phần tư I: `(47,73; 27,22)`, `(56,21; 73,19)`, `(73,19; 56,21) mm` (đối xứng 4 góc, tổng 24 lỗ). Dùng dưỡng khoan `drill_jig.stl` (doa lỗ dưỡng lên `Ø3,2 mm` trước) định vị trên 2 lỗ tai `(84,6; 25,25)` và `(95,15; 40,85)`.
- **Khoảng hở giữa 2 tấm:** Thiết kế `25,0 mm`, thực tế lắp ráp `26,0 mm` lọt lòng (`30,0 mm` phủ bì), dùng 12 trụ nhôm `M3×25` F-F kèm 2 long đền `0,5 mm` mỗi trụ.

### 2.2 Bố trí Toàn bộ Linh kiện & Thông số Khối lượng (`docs/drone-layout.md`)

Hệ tọa độ khung: gốc tại tâm 2 tấm, `+y` hướng mũi, `z = 0` là trục ống tay đòn (mặt dưới tấm dưới `z = -14,5 mm`, mặt trên tấm trên `z = +14,5 mm`). Toàn bộ lắp ghép **không cần khoan thêm lỗ carbon**.

| Bộ phận | Vị trí lắp đặt | Cao độ `z` (mm) | Ghi chú kỹ thuật quan trọng |
|---|---|---|---|
| **YDLIDAR S2 Pro** | Trên tấm trên, trục lùi `10 mm` (`y = -10`), trụ `lidar_mast.stl` (`16,1 g`) | Tai `67,5`; mặt quét `74,5` | Cao `60 mm` trên tấm trên (`0/720` góc bị che), tần số riêng `225–264 Hz` |
| **GPS BLITZ M10 V2** | Đuôi tấm trên `(0; -96)`, đế `gps_pedestal.stl` (`5,8 g`), mũi tên hướng trước | `55..66` | Thấp hơn mặt quét LiDAR `8,5 mm`, cách motor LiDAR `132 mm`; dán VHB + 1 dây rút |
| **Kakute H7 + ESC 4-in-1** | Giữa 2 tấm trên `fc_mount.stl` (`10,5 g`), bắt vào 4 ốc bạc `(±25,7; ±40,45)` | ESC `-4,6`; FC `+3,0..+8,5` | Toàn cụm đặt trên 4 grommet cao su M3; chứa được ESC tới `46×46 mm` |
| **Lồng dưới (Cage) + Khay FR4** | Dưới tấm dưới, sâu `52 mm` | `-14,5..-68,5` | 4 vách giàn X PETG dày `2,4 mm` (`115,9 g`) + khay FR4 dày `2 mm` (`154×196 mm`, `69 g` có lỗ / `111 g` đặc) |
| **UPS 5 V (`~370 g`)** | Nửa trước khay FR4, khung `ups_frame.stl` (`9 g`) + 1 dây dán | `-64,5..-24,5` | Lót EVA `2 mm` bên dưới; cách đai ốc kẹp tay `4 mm` |
| **Jetson Nano A02 (`~330 g`)** | Nửa sau khay FR4, cổng quay ra sau, đặt trên **4 chân nhựa PE cứng** (`13×10×7 mm`, IC23538) | `-60,5..-31,5` | **Bắt buộc dùng chân PE cứng** (`1100–16000 N/mm`). **Không dùng grommet cao su của FC** vì hành trình `1 mm` bị kịch sàn làm **tăng gấp 3 lần** xung va chạm hạ cánh (`~73 g` thay vì `~21 g` ở `0,7 m/s`) |
| **RealSense D430 (`~100 g`)** | Ngàm trên `front_wall.stl` tại `y = +109 mm`, **chúc mũi xuống `12°`** | Tâm `-40` | Bắt `2× M3×6` (cách `45 mm`) hoặc 2 dây rút. Góc `12°` đảm bảo `0%` điểm ảnh dính cánh quạt ở `640×480` |
| **Cụm Flow PB04 + Belly Cam** | Dưới mép trước khay (`y = 85..125`, tâm) | `-68,5..-98,5` | Nằm dưới FOV `44°` của D430, thoáng chóp `42°` của cảm biến quang lưu. Vỏ PB04: `pb04_mount_pin/screw.stl` (`1,4 g` PETG đen) |
| **Pin 4S 5000 mAh (`510 g`)** | Buộc dưới khay FR4 (`y = -15 mm`) bằng 2 dây dán `20×300 mm` | `-70,5..-105,5` | Khoảng sáng gầm `150 mm` (`184 mm` khi lắp đệm chân EVA `30 mm`) |
| **Radio WFB / Buck 5V LiDAR** | Mặt ngoài vách trái (WFB) / mặt ngoài vách phải (Buck) | `~-40` | Ăng-ten WFB gắn trên 2 chân sau; ăng-ten RC ELRS gắn trên 2 chân trước |
| **4 Chân đáp carbon (`250 mm`)** | Ngàm chữ T `leg_joint_A/B.stl` ở `s = 140 mm` dọc tay đòn, **choãi ra `12°`** | Chân `-255,6` | Bán kính chân `192 mm`, góc lật `30,6°` ngang / `40,1°` chéo. Khoan chốt giữ `M3×25` xuyên ống |

**Tổng khối lượng & hiệu năng bay (`layout_checks.py`):**
- **Khối lượng cất cánh (AUW):** **`3.087 g`** (trọng tâm CG `x = -0,7 mm, y = +4,6 mm, z = -31,9 mm`; mô-men quán tính `Ixx = 0,0370`, `Iyy = 0,0328`, `Izz = 0,0551 kg·m²`).
- **Tỷ lệ lực đẩy/trọng lượng (T/W):** **`1,99`** (`7,69 N/motor` lúc hover trên tối đa `~15,3 N/motor`).
- **Công suất & thời gian bay:** `~565 W` lúc hover → **`~6,3 phút`** với pin 4S 5000 mAh (xả 80%; mỗi `100 g` tăng/giảm tương ứng `0,31 phút`), `~7,6 phút` với pin 4S 6200 mAh. Không nâng lên cánh 11"/12" vì tần số 1P hover sẽ đụng mode uốn tay đòn `88,5 Hz`.
- **Đệm chân giảm chấn (`leg_pad_40.stl` + EVA `30×30×30 mm` tỷ trọng `80 kg/m³`):** Tỷ lệ sống sót khi rơi mất điện xuống nền bê tông tăng từ `11% @ 0,2 m` / `0% @ 0,3 m` (chân trần) lên **`100% @ 0,2 m`, `99% @ 0,3 m`, `56% @ 0,5 m`**. Kiểm tra độ cứng mút EVA bất kỳ bằng `python3 layout/leg_pad_drop.py --f50 <kg_nén_50%> --side 50 --t 30` (mục tiêu `~15 kg` ở độ nén 50%).

### 2.3 Tổng quan các Dự án Mạch in PCB (`pcb/`)

| Thư mục | Loại mạch & Thông số | Trạng thái & Cảnh báo |
|---|---|---|
| `pcb/4_layersV3/` | FC drone 4 lớp (`37,7×37,8 mm`, lỗ `30,5 mm`), STM32H743VIT6, ICM-20602 + MPU-6500 + MS5611, 2× MP9943 5V/3A | Hoàn chỉnh cho **4S/5S**. **NGUY HIỂM 6S:** MOSFET `AO3407A` (-30V) và TVS `SMBJ20A` (20V VRWM) sẽ cháy ngay trên pin 6S (`25,2 V`) |
| `pcb/6_layers_IOMU/` | FC + IOMCU (`48,5×40,0 mm`), STM32H743 + GD32F103, ICM-20602/45686 + BMI088 + SPL06 | **CHƯA HOÀN THIỆN — KHÔNG ĐƯỢC ĐẶT MẠCH.** Có 4 lỗi nghiêm trọng: chân CS `ICM-45686` thả nổi, CS/INT gia tốc `BMI088` chưa nối, chập `OSC_IN`/`OSC_OUT` giữa 2 MCU, IOMCU chưa nối xong |
| `pcb/rover_drone_h743/` | Mạch KiCad 10 đa năng: **Chế độ A (Rover 6S)** + **Chế độ B (FC 2S–6S)** trên cùng 1 bo `60×60 mm` 4 lớp (`JLC04161H-7628`), lỗ `30,5` & `52,0 mm`. STM32H743 (16 MHz), ICM-45686 (SPI1 + 32 kHz CLKIN), BMP581 + ICP-20100 (SPI2), MMC5983MA (SPI3), SDMMC1 4-bit, FDCAN1, nguồn 6S `LM74700` + `SMBJ28A` + `LM76005` 5,12V/5A + MUX `TPS2121` + mạch E-Stop watchdog AC `10 kHz` (`47,9 ms`), sẵn cổng `UART8` + `TIM4_CH1` push-pull cho YDLIDAR | **Phase 1 & Phase 2a Schematic Audit PASSED** (`0` lỗi ERC, 321 linh kiện, 210 net, `78/78` mã LCSC đã xác minh). Đang chờ Phase 2b đi dây PCB. Xem chi tiết tại `pcb/rover_drone_h743/docs/` |

---

## Chương 3: Jetson Nano, Docker & Quản lý Hệ thống

### 3.1 Môi trường Phần mềm và 2 Docker Image (`docs/jetson.md`)

Jetson Nano chạy L4T R32.7.1 / JetPack 4.6.1 / Ubuntu 18.04 với **Python 3.6** ở phía host (mọi script chạy trên host Jetson phải tương thích Python 3.6: không dùng walrus `:=`, không dùng f-string `=`, không phụ thuộc `pymavlink`). Thư viện `pyrealsense2` / `librealsense 2.55.1` được biên dịch sẵn trên host tại `~/rs-build` và mount thẳng vào container.

ROS 2 Humble **chỉ chạy bên trong 2 Docker image**:
1. **`drone-ros:humble`** (`real/jetson/Dockerfile`): Nền `dustynv/ros:humble-ros-base-l4t-r32.7.1` + `Micro-XRCE-DDS-Agent v2.4.3` + `px4_msgs` (`release/1.17`) + CycloneDDS. Thời gian build: `~1 giờ`.
2. **`drone-ros:vio`** (`real/jetson/Dockerfile.vio`): Kế thừa `drone-ros:humble` + `Ceres 2.0.0` (miniglog) + `OpenVINS` (commit ghim) + node C++ `px4_imu_to_ros`. Thời gian build: `~45 phút` (cần internet trên Jetson).

**Đồng bộ code từ Laptop lên Jetson và build image:**
```bash
# 1. Đẩy toàn bộ script trong real/jetson/ (phẳng hóa vào ~/drone_ws/scripts/) và real/openvins_bench/
real/jetson/sync.sh

# 2. Đẩy code kèm rebuild image nền (~1 giờ) hoặc image VIO (~45 phút)
real/jetson/sync.sh --build
real/jetson/sync.sh --vio

# 3. Nếu đang kết nối qua Wi-Fi hoặc WFB thay vì cáp USB
JETSON_HOST=10.5.0.2 real/jetson/sync.sh

# 4. Chạy một lệnh nhanh trong container ROS 2 Humble trên Jetson
ssh jetson '~/drone_ws/run.sh ros2 topic list'
```

### 3.2 Quy tắc Sống còn khi Vận hành Jetson Nano

1. **Chạy tách phiên (detached) để sống sót khi rút cáp USB:** Trên Ubuntu 18.04, `setsid -f` âm thầm không chạy. Bắt buộc dùng cú pháp:
   ```bash
   ssh jetson 'cd ~/drone_ws && (setsid sh -c "./vio_bench.sh > data/vio_live.log 2>&1" </dev/null >/dev/null 2>&1 &)'
   ```
2. **Cô lập mạng ROS 2 nội bộ:** Luôn bật `ROS_LOCALHOST_ONLY=1` trong container đơn. Nếu để CycloneDDS bám giao diện USB hoặc Wi-Fi, khi rút cáp hoặc rớt sóng mọi topic sẽ bị đói dữ liệu và VIO trôi hàng ki-lô-mét.
3. **Giới hạn Participant CycloneDDS:** Mặc định `ROS_LOCALHOST_ONLY=1` chỉ cho phép chỉ số `0..9` (node thứ 11 sẽ chết). `vio_bench.sh` tự cấu hình `MaxAutoParticipantIndex = 32` trong `CYCLONEDDS_URI`.
4. **Không bao giờ đồng bộ đồng hồ khi VIO đang chạy:** Jetson Nano không có pin RTC nên sau khi bật nguồn đồng hồ nhảy về năm 2000. Luôn đồng bộ giờ **trước** khi nhấn Start VIO (`field_start.sh` tự động bỏ qua sync giờ nếu VIO đang chạy). Nếu nhảy giờ lúc đang chạy, OpenVINS sẽ reset tức thì (`VIO RESET: speed 69586 m/s`).
5. **Băng thông USB:** Cả 4 cổng USB-A trên Nano dùng chung 1 hub USB 2 `480 Mbit/s` (giới hạn thực `~37–43 MB/s`). Hiện tại RealSense D430 đã được chuyển sang đường **USB 3 (`5000M`)** để chạy chế độ chiếu chấm luân phiên `30 fps`. Nếu buộc phải cắm trên USB 2, tổng D430 (`18,4 MB/s`) + Belly Cam (`~1,1 MB/s`) + WFB (`< 1 MB/s`) vẫn an toàn, nhưng Wi-Fi client phải bị giới hạn tốc độ bởi `wifi_cap.sh` (`64 Mbit/s` ra / `40 Mbit/s` vào; tự động bỏ qua khi phát hiện USB 3 `5000M`).
6. **Xung đột dịch vụ depth khi boot:** Cron `@reboot` chạy `~/ps4cam-drone-depth/realsense_start.py` sẽ chiếm quyền D430 sau khi khởi động. `vio_bench.sh` tự động tắt nó; nếu cần tắt tay để chạy script kiểm tra camera:
   ```bash
   ssh jetson 'kill $(cat ~/.cache/ps4cam/startup.lock)'
   ```
7. **File bag trong `~/drone_ws/data/` thuộc sở hữu `root`** (do Docker tạo ra) và tên thư mục `rec_YYYYMMDD_HHMMSS` dùng giờ **UTC**, trong khi lệnh `date` trên Jetson in giờ địa phương (`UTC+7`). Để xóa bag cũ cần `sudo`.

---

## Chương 4: Camera Intel RealSense D430 & Hiệu chuẩn Kalibr

### 4.1 Vận hành RealSense D430 (`real/jetson/rs_ir_pub.py`, `docs/bench-vio.md`, `docs/jetson.md`)

Chỉ **một tiến trình duy nhất** được quyền mở D430 tại một thời điểm (VIO sống, `--record`, `realsense_ir_check.py`, và dịch vụ depth boot loại trừ lẫn nhau).

**Cấu hình mặc định hiện hành (cập nhật 2026-12-05):**
```bash
--exposure 0 --alternate --alt-ae own --alt-exp-max 14000
```

- **Chế độ chiếu chấm luân phiên (`--alternate`, yêu cầu USB 3):** Chạy cảm biến `640×480 @ 30 fps`, bật/tắt máy chiếu chấm IR xen kẽ từng khung hình → tách ra **`15 Hz` ảnh IR sạch** (không chấm) cho OpenVINS và **`15 Hz` ảnh Depth chủ động** (có chấm, độ phủ `~80%` so với `36%` thụ động) cho tránh vật cản. Truyền `--no-alternate` để chạy thụ động `15 fps` (khi dùng USB 2 hoặc so sánh A/B).
- **Lý do dùng AE phần mềm (`--alt-ae own`):** Firmware D430 `5.17.0.10` có lỗi đóng băng vĩnh viễn AE phần cứng khi bật `emitter_on_off = 1`, và việc ghi `laser_power` trực tiếp sẽ làm tắt `emitter_on_off` khiến chấm xuất hiện trên mọi khung hình. `rs_ir_pub.py` khắc phục triệt để bằng:
  - Đo sáng trung vị trên vùng ROI ảnh IR sạch (`y: 25–87,5%`, `x: 10–90%`, bỏ qua đèn trần/bầu trời), mục tiêu mức xám `80 DN`, trễ chống chói `8%` bão hòa ROI.
  - Thứ tự tăng sáng: tăng phơi sáng lên `12.000 µs` ở gain gốc OV9282 `16`, sau đó tăng gain tới `248`, cuối cùng mới tăng phơi sáng tới `14.000 µs` (`16.000 µs` ở chế độ thụ động).
  - Chuỗi ghi sạch (`off -> emitter_enabled=0 -> exp/gain -> emitter_enabled=1 -> on`, `~265 ms`, `0` khung rò chấm, `0` rớt khung) chạy trên luồng nền không chặn vòng lặp `wait_for_frames() < 2 ms`.
- **Gắn dấu thời gian (Timestamping):** Mỗi khung hình được gắn dấu thời gian **giữa phơi sáng (mid-exposure)** lấy từ metadata V4L2 (`actual_exposure`, `gain_level`), đồng thời xuất thông tin phơi sáng/gain/độ sáng ra topic `/camera/infra1/exposure`.
- **Bộ ánh xạ tông màu quang trắc (`ToneMapper`, mặc định bật `--tone-map`):**
  - Dùng bảng tra Log LUT 256 phần tử chia `(v - 16,5)` cho `(actual_exposure × gain)` so với mốc bức xạ nền log-EMA chậm (`0,42 ms/cặp` = `0,6%` 1 nhân Nano) → giữ khóa bám KLT mượt mà ngay cả khi phơi sáng nhảy bậc.
  - Có ngưỡng khử nhiễu đọc theo gain (`knee_dn = 1,0..4,2 DN`), nén tương phản nhẹ `CLAHE (clip=1,2)` **một lần duy nhất** và kẹp mềm điểm chói phản xạ `<= 200 DN` (`glare_thr = 230`).
  - **CẢNH BÁO BẪY TƯƠNG PHẢN KÉP:** Tuyệt đối **không bật `histogram_method: "CLAHE"` trong OpenVINS** khi đang dùng `--tone-map`. Trên ảnh `gain = 248`, CLAHE kép làm số góc `FAST(10)` phình to **20,3 lần** (`201 -> 4.084` góc/khung trong `log85`), đẩy độ trễ trên Jetson Nano lên `1,55 giây` và gây nhảy vị trí `5,40 m`. `vio_bench.sh` hiện tự động đặt `histogram_method: "NONE"` trừ khi bạn truyền `--no-tone-map`.

**Các lệnh kiểm tra D430 độc lập (chạy trên host Jetson khi camera đang rảnh):**
```bash
# Kiểm tra tốc độ USB (phải thấy 5000M cho USB 3) và kiểm tra khung hình luân phiên
ssh jetson 'lsusb -t'
ssh jetson 'python3 ~/drone_ws/scripts/rs_usb_check.py --alternate'

# Thử nhiều mức phơi sáng và gain, đo mức xám trung bình & tỷ lệ bão hòa
ssh jetson 'python3 ~/drone_ws/scripts/realsense_ir_check.py --reset --width 640 --height 480 --fps 15 --exposures 3000,8000,12000 --gains 16,120,248'
```

### 4.2 Quy trình Hiệu chuẩn Camera–IMU bằng Kalibr (`docs/calibration.md`)

**Khi nào bắt buộc hiệu chuẩn lại:** Sau khi đổi FC, đổi `INS_*_FILTER`, đổi bản tin IMU, tháo lắp/đổi góc nghiêng ngàm camera, hoặc đổi độ phân giải. **Nguyên tắc:** Luôn dùng **trọn bộ** file Kalibr (không trộn nội tham số Kalibr với ngoại tham số gốc).

**Thông số hiệu chuẩn đang sử dụng (độ phân giải `640×480`, mô hình `pinhole-radtan`):**

| Thông số | Bàn thử Bench (Omnibus F4 Pro) | Drone Kakute H7 (`vio_bench.sh --px4`) |
|---|---|---|
| File cấu hình | `real/openvins_bench/imucam_kalibr_20261120.yaml` | `real/openvins_bench/imucam_kalibr_drone_20261202.yaml` |
| Tiêu cự `cam0` / `cam1` (`fx/fy`) | `393,9 / 393,4` ; `394,6 / 394,1` (+2,3% so với gốc 385) | `372,9 / 372,9` ; `374,4 / 374,4` (-3,1% so với gốc 385) |
| Khoảng cách stereo (Baseline) | `50,1 mm` (gốc `49,9 mm`) | `48,8 mm` (gốc `49,9 mm`) |
| Sai số chiếu lại (Reproj RMS) | `~0,3 px` | `0,57 / 0,58 px` |
| Vị trí Cam–IMU | IMU cách IR trái `(87 phải, 60 xuống, 6 trước) mm` | IR trái cách FC IMU `(71 trước, 15 trái, 19 dưới) mm`, chúc xuống **`8,6°`** |
| **Độ lệch thời gian (`t_imu = t_cam + shift`)** | **`14,8 ms`** (mid-exposure) | **`9,8 ms`** (mid-exposure) |
| File nhiễu IMU | `real/openvins_bench/kalibr_imu_chain.yaml` | `real/openvins_bench/imu_kakute_20261204.yaml` |

**5 Bước thực hiện hiệu chuẩn Kalibr:**
1. **Chuẩn bị bảng AprilGrid:** In file `real/kalibr/aprilgrid_6x4_33mm_A4.pdf` bằng **máy in laser** (mực bột laser đen trong phổ hồng ngoại; màn hình LCD hoàn toàn vô hình với camera IR). **Dán phẳng tuyệt đối lên tấm cứng** (giấy cong/nhăn làm lệch `fx` từ `394` lên `403`). Đo lại kích thước ô thực tế bằng thước và cập nhật `tagSize` trong `aprilgrid.yaml` (`0,030 m` trên bench, `0,032 m` trong `aprilgrid_32mm.yaml` trên drone).
2. **Quay dữ liệu (tháo cánh nếu là drone):**
   ```bash
   # Trên Drone Kakute H7 (có hướng dẫn giọng nói từng động tác):
   real/laptop/record_calib.sh --vio "--px4"
   # Hoặc trên Bench (90 giây: giữ yên 3 s, sau đó xoay tịnh tiến đủ 3 trục, nghiêng ~45°, phủ 4 góc ảnh ở khoảng cách 0,4–1,0 m):
   ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --record 90'
   ```
3. **Chuyển đổi bag & chạy Kalibr trên Laptop:**
   ```bash
   source /opt/ros/jazzy/setup.bash
   # Dùng --stretch nếu bảng tối (mức xám 25–44) hoặc --clahe 4 nếu ánh sáng không đều
   python3 real/kalibr/rec_to_kalibr.py data_bench/rec_<t> real/kalibr/work/<ten> --skip 3 --clahe 4

   # Đóng gói bag ROS 1 Noetic (luôn gọi qua `kalibr.sh rosrun kalibr ...`)
   real/kalibr/kalibr.sh rosrun kalibr kalibr_bagcreater --folder <ten> --output-bag <ten>.bag

   # Bước A: Hiệu chuẩn stereo camera (BẮT BUỘC pipe '385\n385\n' vì cam1 tự khởi tạo tiêu cự bị lỗi)
   printf '385\n385\n' | real/kalibr/kalibr.sh rosrun kalibr kalibr_calibrate_cameras \
       --bag <ten>.bag --target aprilgrid_32mm.yaml --models pinhole-radtan pinhole-radtan \
       --topics /cam0/image_raw /cam1/image_raw --dont-show-report

   # Bước B: Hiệu chuẩn Camera-IMU + độ lệch thời gian (dùng imu_kakute.yaml cho drone, imu_fc.yaml cho bench)
   real/kalibr/kalibr.sh rosrun kalibr kalibr_calibrate_imu_camera \
       --bag <ten>.bag --target aprilgrid_32mm.yaml --cam <ten>-camchain.yaml \
       --imu imu_kakute.yaml --dont-show-report
   ```
4. **Kiểm tra chất lượng:** Kiểm tra sai số chiếu lại `~0,3–0,6 px`, baseline `~49–50 mm`, biểu đồ residual đồng đều giữa các góc. Kiểm tra chéo không cần bảng trên bất kỳ bag nào bằng:
   ```bash
   source /opt/ros/jazzy/setup.bash
   python3 real/laptop/cam_imu_check.py data_bench/rec_<t> --solve-rotation --plot diag_plots/cam_imu.png
   ```
   (Đo được độ lệch thời gian chính xác trong `±0,5 ms` so với Kalibr, số góc KLT trung vị phải `>= 150`, nếu thấp hơn nghĩa là quá tối hoặc thiếu chi tiết).
5. **Chấm sai số tuyệt đối (ATE) với bảng AprilGrid (tùy chọn):**
   ```bash
   # Không dùng cv2.aruco trên laptop (OpenCV 4.6 bị segfault với AprilTag), dùng detector của Kalibr:
   real/kalibr/kalibr.sh bash -c 'source /catkin_ws/devel/setup.bash; cd /data; python3 export_corners.py <ten>'
   real/laptop/replay_laptop.sh data_bench/rec_<t> <thu_muc_cfg> <thu_muc_out> 41
   python3 real/kalibr/ov_vs_target.py real/kalibr/work/<ten>/corners_cam0.csv \
       real/kalibr/results_20261120/k1-camchain.yaml <thu_muc_cfg> <thu_muc_out>/est.txt
   ```
   Sau khi đạt yêu cầu, tạo file `real/openvins_bench/imucam_kalibr_<ngay>.yaml` (giữ nguyên dòng đầu `%YAML:1.0` và tên topic `/camera/infra1|2/image_rect_raw`), cập nhật biến `KALIBR_FILE` trong `vio_bench.sh` và chạy `real/jetson/sync.sh`.

---

## Chương 5: LiDAR YDLIDAR S2 Pro — Đấu nối, Định vị ICP & Tránh vật cản

### 5.1 Đấu nối Phần cứng & Cấu hình Chân 40-pin Jetson (`docs/lidar.md`)

YDLIDAR S2 Pro không có chân RX (chỉ truyền một chiều `115200 8N1`).

| Chân YDLIDAR S2 Pro | Đấu vào | Yêu cầu kỹ thuật & Lưu ý bắt buộc |
|---|---|---|
| **V5.0** | Mạch Buck `5 V` riêng (KHÔNG lấy từ chân 5 V Jetson) | Dòng khởi động `~300 mA` |
| **GND** | GND mạch Buck **VÀ** chân **pin 9 (GND)** của Jetson | **Bắt buộc đi dây GND trực tiếp từ LiDAR về pin 9 và xoắn đôi với dây TX.** Không có dây này xung dòng motor làm hỏng `87–100%` gói tin; có dây này đạt `95–100%` sạch |
| **TX** | Jetson **pin 10** (UART1 RX, `/dev/ttyTHS1`) | Mức `3,3 V`, `115200 8N1`, dây dài `~40 cm` |
| **M-C** (tốc độ quay) | Jetson **pin 33** (PWM2, `/sys/class/pwm/pwmchip0/pwm2`) | Điều khiển tốc độ motor (chuyển từ pin 32 sang pin 33) |

**Cài đặt chân 40-pin một lần duy nhất trên Jetson:**
```bash
real/jetson/sync.sh
ssh -t jetson 'sudo bash ~/drone_ws/scripts/setup_lidar_pins.sh && sudo reboot'
```
*(Script tự tắt `nvgetty` trên `ttyTHS1`, copy A02 DTB vào `/boot/dtb` và mở PWM2 trên pin 33 qua `jetson-io`.)*

**Lưu ý phần cứng & tốc độ quay:**
- **Giới hạn bộ đệm mức TXB0108 trên Jetson:** Chân 40-pin không đủ dòng kéo ngõ vào RC của chân M-C bằng xung PWM thường, do đó chỉ có 2 tốc độ chạy trực tiếp:
  - **Mặc định (đang dùng):** Giữ M-C mức cao cố định (`duty = 100`, `scan_hz = 0`) → quay **`~6,05–6,08 Hz`**, `~290–330` điểm hợp lệ/vòng (`~2000` điểm/s), `0` gói lỗi. (Sau khi Jetson vừa boot, `pwm2` chưa export nên LiDAR quay nhanh `~18,5 Hz` cho tới khi `ydlidar_s2.py` chạy).
  - **Muốn chạy đúng `10 Hz`:** Cần lắp thêm mạch đệm đẩy-kéo/cực máng hở trên chân M-C (MOSFET kênh N `2N7000`/`BSS138`: Gate nối pin 33 qua trở `100 Ω` + kéo xuống GND `100 kΩ`, Source nối GND, Drain nối M-C, kéo M-C lên `3,3 V` qua `10 kΩ`; hoặc IC đệm `74LVC1G17` nguồn `3,3 V`), sau đó chạy với `-p scan_hz:=10`.
- **Lỗi `ttyTHS1` 7-bit sau boot:** Cổng `/dev/ttyTHS1` khởi động ở chế độ 7-bit (header `AA 55` bị biến thành `2A 55`). Node `ydlidar_s2.py` tự đặt `8N1`; các công cụ đọc raw khác phải chạy `stty -F /dev/ttyTHS1 115200 cs8 raw` trước.
- **Xung đột UART1:** Vì FC dùng uXRCE-DDS qua USB-TTL (cổng USB), `/dev/ttyTHS1` được dành trọn cho YDLIDAR. Không đấu đồng thời FC vào pin 8/10.

**Lệnh kiểm tra LiDAR độc lập & xem trực tiếp trên trình duyệt:**
```bash
# 1. Kiểm tra nhanh trên host Jetson (10 giây, không cần ROS, yêu cầu cổng rảnh)
ssh jetson 'python3 ~/drone_ws/scripts/lidar_check.py'

# 2. Chạy node ROS 2 xuất /scan (sensor_msgs/LaserScan, 360 bin 1°, frame laser)
ssh jetson '~/drone_ws/run.sh python3 /scripts/ydlidar_s2.py'

# 3. Xem quét 2D trực tiếp qua trình duyệt tại http://localhost:8090
ssh jetson 'docker run -d --rm --name lidar-view --privileged -v /dev:/dev -v ~/drone_ws/scripts:/scripts --network host --ipc host drone-ros:humble bash -c "python3 /scripts/ydlidar_s2.py & python3 /scripts/scan_view.py; wait"'
ssh -N -L 8090:localhost:8090 jetson
# Tắt viewer: ssh jetson docker rm -f lidar-view

# 4. Quay bag kèm LiDAR trên bench
ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --record 90 --lidar'
```

### 5.2 Tạo Bản đồ & Định vị ICP theo Bản đồ (`docs/lidar-loc.md`)

Hệ thống dùng thuật toán **Point-to-Line ICP có chuẩn hóa kích thước (`l_char = 2,0 m`)** với hàm mất mát Cauchy (`max(0,10; 0,4 × gate)`) và ngưỡng trị riêng thích nghi (`max(5,0; 0,10 × w_sum)`):
- Tự cân bằng tia quét theo góc roll/pitch của drone (loại bỏ tia chạm sàn, `rmin = 0,35 m`, `rmax = 11,5 m`, lắp đặt `--mount -0.01 0 0.07` trên khung T810 — `0/2.585` khung bị tự phản xạ vào khung/cánh).
- Hỗ trợ cả không gian đủ ràng buộc (`rank = 3`: khóa `x, y, yaw`) lẫn hành lang song song (`rank = 2`: chỉ hiệu chỉnh theo pháp tuyến tường `u_perp` và `yaw`, giữ trục dọc hành lang từ VIO/EKF).
- Hiệu năng thực tế: trên sảnh thực `log85 -> log86` (`hall_flight_map_20261205_r11.npz`), đạt **`100%` `rank = 3`** (`1,3 ms` trung vị trên laptop; `22,4 ms` trung vị = `~13%` 1 nhân trên Jetson Nano ở `6 Hz`). Trong `pos_supervisor.py`, tỷ lệ khóa LiDAR đạt **`97,0%`**.

**Quy trình tạo bản đồ `.npz` từ chuyến bay/đi bộ và chạy kiểm thử:**
```bash
source /opt/ros/jazzy/setup.bash

# Bước 1: Trích xuất /scan + tư thế EKF/VIO từ ROS 2 bag ra file nén run1.npz
python3 real/loopclose/scan_loc.py extract data_bench/rec_<t> run1.npz [--vio-est est.txt]

# Bước 2: Dựng bản đồ lưới chiếm chỗ 5 cm (chọn --poses slam|ekf|vio, thêm --close-loop nếu cần)
python3 real/loopclose/scan_loc.py map run1.npz hall_map.npz --poses slam

# Bước 3: Kiểm thử định vị offline trên chuyến bay khác (run2.npz)
python3 real/loopclose/scan_loc.py loc run2.npz hall_map.npz

# Bước 4: Đẩy bản đồ lên Jetson để Flight Console tự chọn
scp hall_map.npz jetson:drone_ws/data/
```
Trên máy bay, khi bật `--lidar --lidar-map hall_map.npz`, `pos_supervisor.py` tự chạy ICP ở luồng nền (dùng tư thế EKF làm dự đoán trước, không dùng VIO), hoặc chạy node độc lập `lidar_loc.py --map /data/hall_map.npz` xuất `/lidar_loc/poseimu`.

### 5.3 Hợp nhất Tránh vật cản LiDAR + RealSense Depth → PX4 (`real/jetson/obstacle_px4.py`)

PX4 Collision Prevention (`CP_DIST = 0,7 m`, `CP_GUIDE_ANG = 0`, `CP_DELAY = 0,25 s`) chỉ nhận **một** topic duy nhất `/fmu/in/obstacle_distance` (72 cung `5°`, hệ `BODY_FRD`). Cần cả hai cảm biến vì các vật thấp (như bàn cao `0,8 m` khi bay ở `1,0 m`) nằm dưới mặt phẳng quét LiDAR và chỉ D430 Depth mới thấy.

- **Hợp nhất:** Lấy khoảng cách gần nhất giữa LiDAR 360° (không có phản xạ = trống `8 m`, `--lidar-kth 3`, `--lidar-z 0.17 m` so với PB04) và D430 Depth (giới hạn dải cao độ từ `+0,5 m` trên camera xuống cách sàn `--floor-margin 0.25 m`, `--cam-pitch 8.6°`, `--cam-z 0.06 m`, `--depth-rmin 0.35 m`, `--depth-kth 10`, `--depth-min-pts 12`, giữ bền 2 khung `--depth-persist 2` để lọc nhiễu đốm).
- **Bộ lọc thời gian (`opt_v2`):** Phát đều `12 Hz`, lọc bù góc yaw (`--obs-alpha 0.45`, giữ vật cản `--obs-hold 0.6 s` khi drone nghiêng phanh làm mất tia, nhả ở `2,5 m/s`, không bao giờ chốt `CLEAR` khi nguồn là `UNKNOWN`).
- **Tùy chọn Stereo SGBM thụ động (`--stereo-sgbm`, mặc định TẮT):** Nếu không dùng Depth chấm, có thể tính độ sâu thụ động từ cặp IR (`99,96%` precision trên laptop `9,68 ms/khung`, **chưa đo tốc độ trên ARM64 Jetson Nano**).
- Chạy mặc định cùng `vio_bench.sh --px4` (truyền `--no-obstacles` để tắt). **Lưu ý:** Khi `CP_DIST > 0`, nếu `obstacle_px4.py` ngừng phát dữ liệu, PX4 sẽ khóa di chuyển ngang ở chế độ Position (hãy gạt sang **Altitude mode** để lấy lại quyền điều khiển ngay).

---

## Chương 6: Bộ điều khiển bay (Flight Controllers): Kakute H7, MicoAir & Hạ cánh 3 Động cơ

### 6.1 Holybro Kakute H7 v1.5 (FC Chính — PX4 v1.17.0) (`docs/kakute-h7.md`, `docs/kakute-h7-improvements.md`)

**Thông tin nhận dạng & giới hạn bộ nhớ:**
- **USB App:** `/dev/serial/by-id/usb-Holybro_PX4_KakuteH7_0-if00`
- **USB Bootloader (giữ nguyên ArduPilot BL):** `usb-ArduPilot_KakuteH7-BL_3A001D000251333338333038-if00` (Board ID `1048`)
- **Giới hạn Flash:** `1.703.936 B` (1.792 KB). Bản firmware PX4 tùy biến hiện tại đã cắt các module cánh bằng/VTOL/gimbal nên dung lượng đạt `1.623.256 B` (`88,46%`).
- **Firmware đang nạp (2026-12-07; từ 2026-12-08 là bản PX4 v1.18.0, xem `real/firmware/px4_kakuteh7/README.md`):** `real/firmware/px4_kakuteh7/px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_pb04_u1dma_3mot_20261207.px4` (bản dự phòng trước 3-motor: `..._20261202.px4`).

**Bản đồ Đấu nối Cổng UART / I2C / SPI / Motor trên Kakute H7:**

| Cổng trên Kakute H7 | Thiết bị kết nối | Tham số PX4 & Chi tiết đấu dây |
|---|---|---|
| **USB-C** | Laptop (QGC, `px4_params.py`, flash) | `CBRK_USB_CHK 197848` (cho phép arm khi cắm USB — **luôn tháo cánh**) |
| **USART1 (T1/R1, đầu cắm HD, TELEM1, DMA)** | **Jetson Nano** qua USB-TTL 3,3 V (CP2102) | `UXRCE_DDS_CFG 101`, `SER_TEL1_BAUD 921600`, `UXRCE_DDS_PTCFG 1`, `MAV_0_CONFIG 0`. Đấu: `TX -> R1`, `RX -> T1`, `GND -> GND`, **KHÔNG nối VCC** (cảnh báo đầu HD có nguồn VTX) |
| **USART2 (TELEM2)** | ESP32-C3 Bluetooth nội bộ (v1.5) | **Không sử dụng được** |
| **USART3 (T3/R3, `/dev/ttyS2`, TELEM3)** | **GPS iFlight BLITZ M10 V2** | `GPS_1_CONFIG 103`, `SER_TEL3_BAUD 0` (UBX `115200`, `9,3 Hz`). Thay thế NuttX serial console → dùng QGC MAVLink Console qua USB |
| **UART4 (T4/R4)** | **Thu sóng BetaFPV ELRS Lite V1.2** | Giao thức CRSF `250 Hz`, 16 kênh (`TX -> R4`, `RX -> T4`) |
| **USART6 (T6/R6, `/dev/ttyS4`, RC port 300)** | **Quang lưu + dTOF PB04 (fw 1.1.6)** | `SENS_PB04_CFG 300`, `MAV_1_CONFIG 0`, `SER_RC_BAUD 115200` (giao thức BAMU gốc `50 Hz`, trễ thấp hơn MAVLink `5,5 ms`) |
| **SPI4** | **IMU nội ICM-42688P** (id `2490402`) | Dùng làm **Gyro chính** cho vòng rate (`792 Hz`, `IMU_GYRO_RATEMAX 800`, có DMA) |
| **I2C1** (`i2cdetect -b 1`) | `0x19` BMI088 Accel (`6953225`), `0x69` BMI088 Gyro (`6711561`), `0x2C` QMC5883P, `0x76` Baro | BMI088 khởi động qua `rc.board_sensors` với `-R 2` (YAW_90: mặt chip lên, Y hướng mũi, X sang phải), ODR `400 Hz`, dùng làm **Accel chính** cho EKF |
| **SPI1** | Thẻ MicroSD (`101,2 KB/s` TB, không DMA) | Ghi log 56 topic (`69,3 KiB/s`, `0` dropout): `/fs/microsd/etc/logging/logger_topics.txt` |
| **TIM3 (1–2), TIM2 (3–4)** | **ESC 4-in-1 Bluejay `0.21.0`** (`24 kHz`, DShot300) | **BẮT BUỘC `DSHOT_BIDIR_EN 0`** (driver STM32 PX4 v1.17 chỉ hỗ trợ Bidir trên 1 timer; bật `1` sẽ làm liệt motor 3 & 4). Chiều quay (PX4 Quad X): 1 trước-phải CCW, 2 sau-trái CCW, 3 trước-trái CW, 4 sau-phải CW |

**Nạp Firmware PX4 & Cấu hình ESC Bluejay (vì PX4 không có ESC passthrough):**
```bash
# 1. Sao lưu tham số PX4 hiện tại (BẮT BUỘC trước mọi thao tác)
python3 real/laptop/px4_params.py dump

# 2. Nạp file firmware .px4 mới (~25 giây)
PX4-Autopilot/Tools/px_uploader.py --port '/dev/serial/by-id/usb-*' \
    real/firmware/px4_kakuteh7/px4_v1.17.0_d6f12ad_kakuteh7_rngmax_tel3_pb04_u1dma_3mot_20261207.px4

# 3. Khi cần cấu hình/nạp lại ESC Bluejay 0.21.0 (THÁO CÁNH, cắm pin):
#    a) Đưa FC về bootloader: python3 real/laptop/px4_params.py shell "reboot -b"
#    b) Nạp tạm ArduCopter 4.7.3: ~/src/ardupilot-473/Tools/scripts/uploader.py --port '/dev/serial/by-id/usb-*' build/KakuteH7/bin/arducopter.apj
#    c) Đặt FRAME_CLASS 1, FRAME_TYPE 1, MOT_PWM_TYPE 5, SERVO_BLH_AUTO 1 rồi reboot.
#    d) Mở https://esc-configurator.com trên trình duyệt BRAVE (bật Web Serial tại brave://flags; Firefox không hỗ trợ).
#    e) Nạp Bluejay 0.21.0 (24 kHz), chỉnh thủ công: Motor Direction Reversed (cả 4), Demag High, Timing 22.5°,
#       RPM Power Protection 4x, Startup Power 1010/1020, Power Rating 2S+, Temp Protection Disabled, Brake off -> Write.
#    f) Đóng trình duyệt và nạp lại file .px4 bằng px_uploader.py (cảnh báo: ArduPilot có thể xóa tham số PX4 nếu dùng chung sector flash -> luôn kiểm tra/nạp lại từ bản backup).
```

**Cấu hình Cảm biến & Tham số bay cốt lõi trên Kakute H7:**
- **Tách IMU kép (`kakuteh7_px4_imu_split.params`):** Dùng gia tốc kế BMI088 (rung hover chỉ `0,275–1,10 m/s²`, không bị nắn dòng) kết hợp con quay ICM-42688P (nhanh `792 Hz`). Bắt buộc ghim `param set-default SENS_IMU_MODE 1` trong `/fs/microsd/etc/config.txt` (bản sao tại `real/firmware/px4_kakuteh7/sd_etc/config.txt`) vì `param save` bỏ qua giá trị trùng mặc định. Lưu ý: sau mỗi lần cân bằng accel trong QGC, tính lại `CAL_ACC1_XOFF = old_off - (ICM_ax - BMI088_ax)` trên mặt phẳng.
- **Cảm biến PB04 (`kakuteh7_px4_pb04_fw116_opt.params`):** Gắn lùi `20 cm`, thấp `4 cm` (`EKF2_OF_POS_X -0.20`, `EKF2_RNG_POS_X -0.20`, `EKF2_MIN_RNG 0.18`). `SENS_FLOW_ROT 0` (chế độ BAMU), `SENS_FLOW_SCALE 0.90`, `EKF2_OF_GYR_SRC 1`, `EKF2_OF_DELAY 20`, `PB04_CONF_MIN 50` (lọc sạch 100% khung lỗi `> 6 m`). *Cảnh báo:* Trên sàn trắng trơn, nhiễu flow tăng 7 lần nhưng SQUAL vẫn báo 77–101 → cần VIO/LiDAR hỗ trợ.
- **Độ cao & Áp kế (`kakuteh7_px4_rng_hgt_ref.params`):** Trong PX4 v1.17, `EKF2_HGT_REF 0` bị đóng băng `baro_bias` khi trôi nhiệt (`-2,9 m` ở `log86`), còn `EKF2_HGT_REF 2` với `RNG_CTRL 1` gây reset Z khi bay ngang. Bộ chuẩn hiện tại (2026-12-07): **`EKF2_HGT_REF 2` + `EKF2_RNG_CTRL 2` + `EKF2_BARO_CTRL 1`**. (Nếu baro `0x76` bị lỗi trôi nhiệt trở lại, áp dụng `kakuteh7_px4_baro_off.params`).
- **Tắt La bàn trong nhà:** `EKF2_MAG_TYPE 5` (và `SYS_HAS_MAG 0` trong `airframe_pin.params`) vì nhiễu từ trong nhà (`0,44–0,91 G`) gây giật yaw `31–45°`; hướng yaw được khóa bằng VIO/LiDAR (`EKF2_EV_CTRL 9` — chỉ vị trí + yaw, **cấm bật bit vận tốc `4`** vì là nguyên nhân gây tai nạn `log67`).
- **Giới hạn bay trong nhà & Trần bay 2 tầng:** Firmware tùy biến giới hạn theo `dist_bottom` ở cả ALTCTL và POSCTL không GPS: trần mềm `1,50 m`, đẩy xuống cứng `1,75 m` (`GF_MAX_VER_DIST 1.5`, `GF_ACTION 5`). Vận tốc ngang `1,0 m/s`, lên `0,7 m/s`, xuống `0,6 m/s`, góc nghiêng tối đa `15°`, `MAN_DEADZONE 0.14`, `MPC_THR_HOVER 0.35–0.365`.
- **Công tắc tay cầm RadioMaster Pocket:**
  - **`SB` (kênh 6):** **Position / Stabilized / Land** (gạt ra khỏi Land sẽ hủy hạ cánh ngay lập tức; để ở Land sẽ không arm được; lưu ý Stabilized không giữ độ cao, ga hover ở `35–43%`).
  - **`SD` (kênh 8):** Công tắc Kill Switch (`RC_MAP_KILL_SW`).
- **Bộ lọc rung & PID khung T810:** `IMU_GYRO_DNF_EN 2` (FFT dynamic notch `<= 250 Hz`), `IMU_GYRO_CUTOFF 40 Hz`, `IMU_DGYRO_CUTOFF 20 Hz`; Rate P/I/D Roll/Pitch = `0,18 / 0,24 / 0,0036`, Yaw P/I = `0,30 / 0,15`, Angle P = `7,0`, XY Vel P = `1,8`, Z P / Vel P / Vel I = `1,5 / 4,0 / 3,0`.
- **Lỗi `DynamicSparseLayer` của PX4 v1.17.0:** Thay đổi tham số khi đang chạy có thể làm hỏng slot đọc pin (`BAT1_*`) khiến `battery_status` bị treo. **Bắt buộc reboot FC sau mọi lần ghi tham số** và kiểm tra điện áp sống trước khi arm.

### 6.2 Hạ cánh Khẩn cấp 3 Động cơ (3-Motor Emergency Spinning Landing) (`docs/3motor-emergency-landing.md`)

Được tích hợp trong firmware `20261207` trên Kakute H7 (áp dụng bộ tham số `real/params/kakuteh7_px4_3motor_land.params`, `FT_3MOT_EN = 1`), thiết kế cho khung T810 `3,087 kg` ở độ cao `1,05–4,0 m` AGL mà **không cần eRPM/Bidirectional DShot**:

1. **Phát hiện hỏng 1 motor không cảm biến (`FailureDetector.cpp`):** So sánh gia tốc góc 3 trục và lực đẩy riêng thực tế với mô hình trễ rotor (`FT_3MOT_TAU_UP 0.065 s`, `TAU_DN 0.035 s`, `KR 45.0`, `KT 5.45`), tích lũy CUSUM (`FT_3MOT_CUSUM 0.00024 s`) khi ga trung bình `>= 0,20`. Thời gian phát hiện trong SITL: `88–124 ms` (trên 9 ULog bay thật: `61–108 ms`, `0` báo giả).
2. **Điều khiển chịu lỗi góc suy giảm (Reduced-Attitude FTC):** Cắt lệnh motor hỏng về `0`, bỏ giới hạn slew, thả trục yaw (`yaw_weight = 0`), nghiêng trục chính `14°` về phía motor hỏng (`FT_3MOT_PTILT 14.0°`) để giảm tốc độ xoay còn `9,2–18,3 rad/s`, bù mô-men hồi chuyển $\omega \times (I\omega)$ theo quán tính T810 (`0,0370 / 0,0328 / 0,0551 kg·m²`), tự động hạ cánh cưỡng bức ở `0,80 m/s` (`FT_3MOT_DESC_VZ`).
3. **Gia cố EKF2 khi xoay nhanh (`isSpinHardened()`):** Tự kích hoạt khi có lỗi motor hoặc `|wz| > 6,0 rad/s`; tạm ngắt hợp nhất EV, la bàn và bias IMU, chỉ giữ nguyên độ cao PB04 + baro (`0` lần reset EKF trong `24/24` lượt SITL).
4. **Ngắt toàn bộ motor chủ động trước chạm đất (`Commander.cpp`, `250 Hz`):** Khi độ cao bù nghiêng PB04 `h <= 0,170 m` và `vz <= 1,00 m/s` duy trì `150 ms`, cắt toàn bộ động cơ trước khi chạm đất `20–68 ms` (ở `0,04–0,09 m` AGL), giảm va chạm từ `110–136 g` (lật úp) xuống còn **`7,9–12,8 g`** (`0` gãy cánh, góc nghiêng chạm đất `< 0,2°`). Dự phòng ngắt theo xung va chạm `3,3 g0`.

- **Tắt khẩn cấp tính năng (không cần nạp lại firmware):** Đặt `FT_3MOT_EN 0`, chạy `param save` và reboot FC.
- **Lưu ý xác minh:** Đã vượt qua **`39/39` bài test SITL** (`m5_tier4_final`) và `0` báo giả trên `9/9` ULog thật, **nhưng CHƯA thử bay thật ngoài thực địa**.

### 6.3 Các FC khác: MicoAir H743 V3DUAL (PX4) & MicoAir743v2 (ArduPilot)

- **MicoAir H743 V3DUAL (`docs/px4-drone.md`, `real/firmware/README.md`):** Chạy nhánh PX4 1.18 beta `v3b-handoff` (không dùng PX4 gốc). Đã xử lý rung (từ `11–27` xuống ổn định bằng `IMU_GYRO_CUTOFF 40 Hz`, 2 bộ lọc notch tĩnh `115 Hz / BW 40` và `215 Hz / BW 60` trong `real/params/sess014_fix.params`, che xốp hở tế bào cho baro). Để xuất IMU đã lọc qua uXRCE-DDS (`~200 Hz`, TELEM2 `921600 baud`, `UXRCE_DDS_SYNCT 1`), áp dụng bản vá `real/firmware/uxrce-filtered-imu.patch` và bật `CONFIG_MODULES_UXRCE_DDS_CLIENT=y`.
- **MicoAir743v2 (`docs/ardupilot-drone.md`):** Chạy ArduCopter 4.8.0 (`2959cdfa`) + 2 bản vá: `FLOW_OPTIONS 2` (trung bình quang lưu `>= 53 ms`, giảm nhiễu tĩnh `0,17 -> 0,067 rad/s`) và `no_baro.hwdef` (bỏ baro SPL06 đã hỏng). Do bootloader USB bị lỗi, **nạp qua SWD** bằng WCH-Link (chế độ DAP) + `pyocd` (`~/opt/pyocd-venv`, địa chỉ `0x08020000`) — cảnh báo: nạp SWD xóa sạch tham số, luôn đối chiếu bản backup `real/params/fc_backup/micoair743v2_ap480_20261119_1842.param`. Cảm biến MTF-01P phải đặt chế độ **`mav-apm` (`mav_id 200`)** bằng MicoAssistant hoặc `real/mtf01/mtf01_tool.py`. Ghi log DataFlash qua MAVLink về Jetson (`LOG_BACKEND_TYPE 2`) vì khe thẻ SD hỏng. Nạp tham số bằng `python3 real/params/ap_set_params.py <file.param>`.

### 6.4 Công cụ Kiểm tra FC & Phân tích Log Bay (ULog)

```bash
# Đọc/ghi tham số và chạy lệnh shell PX4 không cần QGC (qua USB hoặc TCP relay --port tcp:192.168.55.1:5760)
python3 real/laptop/px4_params.py dump|get <NAME>|apply <file.params> [--dry-run]|shell "<cmd>"|reboot

# Kiểm tra sức khỏe, tải CPU, điện áp FC ArduPilot
python3 real/laptop/fc_health.py --stress --threads

# Kiểm tra BEC Kakute H7 (không có chân đo 5V nội bộ): tháo cánh, cắm pin, đo đồng hồ trên pad 5V/9V khi quay motor,
# đồng thời theo dõi ngắt USB kernel: journalctl -k | grep KakuteH7

# Kiểm tra chiều quay cảm biến quang lưu (tháo cánh, lắc tay kiểm tra tương quan ~+0.97, tỷ số ~+1.0)
python3 real/laptop/px4_flow_rot_check.py flow

# Phân tích ULog bay thật (rung, motor, EKF, baro, so sánh 2 IMU, đánh giá giữ vị trí/đẩy tay/supervisor)
python3 scripts/flight_summary.py <log.ulg>
python3 real/laptop/px4_imu_compare.py <log.ulg>
python3 -W ignore real/laptop/px4_hover_hold.py <log.ulg> --events
python3 real/laptop/px4_push_response.py <log.ulg>
python3 scripts/supervisor_plot.py --ulog <log.ulg> --out-dir diag_plots/
```
*(Lưu ý phân tích ULog: `estimator_event_flags` lặp lại cờ cũ mỗi `1,0 s` gây ảo giác 38–146 lần reset; luôn đếm bằng `vehicle_local_position.*_reset_counter` hoặc `information_event_changes`.)*

---

## Chương 7: Hệ thống VIO (OpenVINS), Hợp nhất Cảm biến & Relocalisation Twin

### 7.1 OpenVINS trên Bench & Drone (`docs/bench-vio.md`)

**Cấu hình cốt lõi (`real/openvins_bench/estimator_config.yaml`):**
- `track_frequency: 16.0` (bắt buộc cao hơn tần số camera `15 Hz`; đặt `15.0` bị rớt nửa khung hình còn `7,5 Hz` do chu kỳ D430 là `66,59 ms < 1/15 s`).
- `num_pts: 200` điểm/camera (theo dõi ở độ phân giải nửa `320×240`, `max_clones: 8`, `max_slam_in_update: 15`, `max_msckf_in_update: 30`, `fi_max_baseline: 1000`, `fi_max_cond_number: 1000000`, `up_msckf_sigma_px: 1.5`, `OMP_NUM_THREADS=2`, `OPENBLAS_NUM_THREADS=1` cho Python).
- `zupt_only_at_beginning`: `false` trên bench (giữ yên sau khi đi không bị trôi), `true` khi chạy `--px4` / `--to-fc` trên drone.
- `histogram_method: "NONE"` (khi dùng `--tone-map`).
- **Quy tắc YAML OpenCV:** Tuyệt đối **không viết dấu hai chấm `:` bên trong chú thích trên dòng giá trị** (`key: false # note: x`), nếu không bộ đọc OpenCV sẽ biến khóa thành map làm OpenVINS segfault ngay khi khởi động. Kiểm tra nhanh:
  ```bash
  python3 -c "import cv2; f=cv2.FileStorage('real/openvins_bench/estimator_config.yaml',0); r=f.root(); print([k for k in r.keys() if r.getNode(k).type() in (5,6)])"
  # Phải in ra: []
  ```

**Quy trình Chạy sống — Ghi dữ liệu — Phát lại — Chấm điểm Bench VIO:**
```bash
# 1. Chạy VIO sống trên bàn thử (giữ yên ~2 s đầu để ZUPT khởi tạo; không xuất pose khi đứng yên là bình thường)
ssh jetson 'cd ~/drone_ws && (setsid sh -c "./vio_bench.sh > data/vio_live.log 2>&1" </dev/null >/dev/null 2>&1 &)'
ssh -N -L 8091:localhost:8091 jetson   # Xem tại http://localhost:8091 (hoặc curl localhost:8091/state.json)
# Tắt: ssh jetson docker stop drone-ros-vio

# 2. Ghi vòng khép kín có giọng nói hướng dẫn (dán băng dính đánh dấu điểm đầu/cuối trước khi đi!)
real/laptop/record_loop.sh [--seconds 180]
# Hoặc ghi cố định N giây (TUYỆT ĐỐI không ghi vô hạn song song với live OpenVINS -> tràn 5 GB treo Jetson)
ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --record 90'
# Copy bag về laptop qua cáp USB (~36 MB/s)
scp -r jetson:drone_ws/data/rec_<t> data_bench/

# 3. Kiểm tra chất lượng bag trước khi replay (phải đứng yên lúc đầu, KLT median >= 150)
source /opt/ros/jazzy/setup.bash
python3 real/laptop/cam_imu_check.py data_bench/rec_<t>

# 4. Replay trên Laptop (chạy tối đa 4 tiến trình song song với ROS_DOMAIN_ID khác nhau; mỗi cấu hình chạy >= 2 lần)
# Lưu ý: kiểm tra không còn node OpenVINS cũ treo: pgrep -af "[r]un_subscribe_msckf"
real/laptop/replay_laptop.sh data_bench/rec_<t> <thu_muc_cfg> <thu_muc_out> <domain_id>

# 5. Chấm độ trôi vòng kín (bỏ qua chênh lệch nhỏ hơn độ tản ~0,15 m trên vòng 56 m)
python3 real/laptop/ov_loop_score.py <thu_muc_out>

# 6. Vẽ biểu đồ chẩn đoán IR, KLT tracks, quỹ đạo, loop closure
python3 real/laptop/vio_diag_plot.py --ir --bag data_bench/rec_<t> --out diag_plots/ir.png
python3 real/laptop/vio_diag_plot.py --traj --runs <dir1> <dir2> --labels r1 r2 --out diag_plots/traj.png
```
**Kết quả chuẩn đã đo (2026-12-05, `num_pts=200` + `ToneMapper`):** Vòng drone `26,6 m` (`rec_20261202_111348`): trôi **`0,08–0,24 m` (`0,3–0,9%`)**, `0` bước nhảy `> 0,20 m`. Chuyến bay `572 s` (`rec_20261204_131232`): `0` bước nhảy `> 0,20 m`, `max_dz = 0,048 m`. Sảnh bóng `137 m` (`rec_20261202_121922`): vòng hở `4,6–4,9%`, vòng kín (`lc.py` + `fuse.py`) đạt **`0,03 m` (`0,0%`)**.

### 7.2 Position Supervisor (`pos_supervisor.py`) & VIO → PX4 EKF2 (`docs/vio-px4.md`)

Thay vì đổ trực tiếp OpenVINS vào EKF2 (từng gây bước nhảy ga `0,27` trong `20 ms` ở `log67`), trên drone Kakute H7 sử dụng bộ giám sát **`real/jetson/pos_supervisor.py`** (chạy mặc định cùng `vio_bench.sh --px4 --supervisor`):

- **Thứ tự ưu tiên nguồn định vị:** `LiDAR ICP (rank-3) > LiDAR hành lang (rank-2 + VIO dọc trục) > OpenVINS VIO > Holdover (<= 2,5 s) > Không có (hạ về Optical Flow)`.
- **Đầu ra an toàn cho PX4 EKF2:**
  - Xuất `/fmu/in/vehicle_visual_odometry` đều đặn **`10 Hz`** (`100 ms < EV_MAX_INTERVAL = 200 ms`), khung `POSE_FRAME_NED`, **chỉ gửi vị trí XY + Yaw** (`velocity = NaN`, `z` lặp lại EKF `z` với phương sai `100 m²`).
  - **Giới hạn tốc độ dịch chuyển `<= 5 cm/s`** (`0,0063 m/nhịp`) và giữ **`reset_counter = 0` vĩnh viễn** để không bao giờ gây cú giật reset trong EKF2.
  - Mọi nguồn đều được lan truyền bằng độ biến thiên EKF tới thời điểm `now` (đồng nhất `timestamp_sample`, triệt tiêu hoàn toàn `20` lần reset do nhảy `> 400 ms` giữa `vio` và `holdover` trong `log86`).
  - Tự neo lại (re-anchor) êm ái vào EKF khi VIO nhảy `> 0,25 m`/khung, vận tốc `> 2,5 m/s`, lệch EKF `> max(0,35 m; 45%)`, hoặc đổi nguồn.
  - Chế độ **Hover-hold** (cần điều khiển ở giữa, tốc độ `< 0,10 m/s`, nghiêng `< 5°`, LiDAR rank-3 `>= 28` điểm trong `>= 0,5 s`): siết độ lệch chuẩn xuống `pos_std = 0,20 m, yaw_std = 0,10 rad` để ghim vị trí cực chắc (`p50 = 0,011–0,013 m` khi hover 3 phút trong SITL).
  - **Chống treo do ghi thẻ SD:** Mọi file JSON trạng thái sống ghi vào RAM `/dev/shm/drone_vio/` (`tmpfs`), log CSV ghi bất đồng bộ bằng `AsyncLogWriter`.
- **Khởi động lại OpenVINS giữa không trung (`openvins-init-state.patch`):** Khi `/ov_msckf/poseimu` mất tín hiệu `> 0,3 s`, bridge phát tư thế/vận tốc của FC ra `/ov_msckf/init_state` (`20 Hz`) để OpenVINS tái khởi tạo ngay trên không không cần đứng yên.
- **Lệnh chạy trên Drone:**
  ```bash
  ssh jetson 'cd ~/drone_ws && ./vio_bench.sh --px4 --lidar --supervisor --lidar-map hall_flight_map_20261205_r11.npz'
  ```
  *(Lưu ý: Nếu FC reboot, **bắt buộc khởi động lại stack trên Jetson** để tránh nhảy dấu thời gian `25 s`.)*

### 7.3 VIO + Quang lưu + Độ sâu cho ArduPilot (`docs/vio-flow-fusion.md`)

Dành cho drone ArduPilot (MicoAir743v2 + MTF-01P):
- Đường dữ liệu: `vio_mavlink.py` (`ODOMETRY`) + `depth_obstacle.py` (`OBSTACLE_DISTANCE`) → UDP `:14600` → `fc_mavlink_imu.py` → USB → FC.
- Nạp tham số (`ap_vio_flow.param` + `ap_depth_avoid.param`, nạp 2 lần kèm reboot giữa chừng để hiện nhóm `VISO_*`): `VISO_TYPE 1`, `VISO_QUAL_MIN 50`, `EK3_SRC1_POSXY 6`, `EK3_SRC1_VELXY 6`, `EK3_SRC1_POSZ 2`, `EK3_SRC_OPTIONS 3` (`FuseAllVelocities`), `PRX1_TYPE 2`, `AVOID_ENABLE 2` (dừng cách tường `1,0 m`).
- Chạy trên Jetson: `ssh jetson 'cd ~/drone_ws && (setsid sh -c "./vio_bench.sh --to-fc > data/vio_live.log 2>&1" </dev/null >/dev/null 2>&1 &)'`. Kết nối GCS (Mission Planner/QGC) bằng UDP client tới `<IP_Jetson>:14600` và bấm **"Set EKF Origin Here"** trước khi bay GUIDED/AUTO.
- Kiểm thử SITL: `python3 real/laptop/sitl_vio_test.py` (giữ vị trí `0,06–0,16 m` dưới gió `3 m/s`, tự chuyển sang flow khi mất VIO `10 s`). *Trạng thái: đã test SITL, chưa bay thật.*

### 7.4 Relocalisation Twin qua WFB-NG (`docs/reloc-twin.md`)

*Trạng thái: Đã hoàn tất thiết kế, đánh giá offline và xuất ONNX (`sp_onnx.py`); **chưa chạy live trên Jetson**.*
- **Nguyên lý:** Khử độ trôi `1–3%` của OpenVINS bằng hai bộ định vị lại chạy song song đổ về một bộ lọc 4-DoF duy nhất trên Jetson (`fuse.py`, giới hạn dịch `0,3 m/s`):
  - **Laptop (chính, qua WFB-NG):** Ảnh IR trái JPEG `1 Hz` → SuperPoint `640×480` + LightGlue + DINOv2 (tìm toàn cục khi lạc) → PnP RANSAC (`0,65 s` trung vị).
  - **Jetson (song sinh dự phòng khi mất sóng WFB `> 3 s`):** SuperPoint TensorRT FP16 trên GPU Nano + so khớp Mutual Nearest Neighbour (`cosine >= 0,75`) trên 3 keyframe bản đồ gần nhất (`~140 MB` cho bản đồ 70 m). Thử nghiệm offline cắt sóng WFB `80 s`: sai số trung vị giữ ở **`0,23–0,29 m`** (so với `1,25 m` nếu chỉ dùng laptop).
- **Lệnh biên dịch TensorRT trên Jetson (bước tiếp theo):**
  ```bash
  scp data_bench/opt_lc/superpoint_480x640.onnx data_bench/opt_lc/superpoint_240x320.onnx jetson:drone_ws/
  ssh jetson 'cd ~/drone_ws && /usr/src/tensorrt/bin/trtexec --onnx=superpoint_480x640.onnx --fp16 --workspace=512 --saveEngine=sp_480x640_fp16.engine'
  ssh jetson 'cd ~/drone_ws && /usr/src/tensorrt/bin/trtexec --loadEngine=sp_480x640_fp16.engine --iterations=50'
  ```

---

## Chương 8: Liên kết Thực địa (WFB-NG, Hotspot 5 GHz), Camera Bụng & Raspberry Pi 5

### 8.1 Liên kết Radio WFB-NG (`docs/wfb-field.md`)

- **Phần cứng:** Card USB RTL8812EU (`0bda:a81a`, driver `rtl88x2eu` cài qua `real/jetson/install_8812eu.sh`) ở cả hai đầu. *(Lưu ý: card USB RTL8812EU phía laptop hiện bị hỏng nên dự án chuyển sang dùng Hotspot 5 GHz trực tiếp cho tới khi thay card.)*
- **Thông số RF & Cổng:** Kênh **`165` (`5825 MHz`)**, độ rộng `20 MHz` (không DFS), MCS `1` / STBC `1` / LDPC `1` (`~13 Mbit/s`), Link ID **`7669`**, công suất **`10 dBm`** (`WFB_TXPOWER=1000` để giữ nhiệt chip `74 °C` thay vì `82 °C` ở `16 dBm`). Khóa mã hóa lưu tại `~/.config/wfb/{gs,drone}.key` (laptop) và `~/wfb/drone.key` (Jetson — không commit lên git).
  - Video camera bụng: `belly_cam.sh` (`127.0.0.1:5602`) → `wfb_tx` cổng `0x00` (FEC `8/12`) → laptop UDP `:5600`.
  - Đường hầm IP (`wfb-tun`, FEC `1/2`): Jetson `10.5.0.2` ↔ `tx 0x20 / rx 0xa0` ↔ Laptop `10.5.0.1` (mang SSH, HTTP `:8093`, và IR H.264 UDP `:5601`).
  - **Cảnh báo `atoi`:** `wfb-ng` đọc `-p` và `-i` bằng `atoi`, nên `-p 0x20` sẽ bị biến thành `0` — luôn dùng số thập phân khi gọi tay và đặt cùng `-i 7669` cho cả TX/RX.
- **Cài đặt & Vận hành:**
  ```bash
  # Cài 1 lần trên Jetson (kích hoạt wfb-link, belly-cam, bench-ctl):
  ssh -t jetson 'sudo bash ~/drone_ws/scripts/install_wfb.sh'
  # Cài 1 lần tự khởi động trên Laptop (udev + wfb-gs.service):
  sudo real/laptop/install_wfb_gs_autostart.sh
  # Điều khiển thủ công trên Laptop:
  sudo real/laptop/wfb_gs.sh start|stop|status
  ```

### 8.2 Hotspot 5 GHz Trực tiếp từ Laptop (`DroneLink5G`, 2026-12-05)

Chạy trên card Wi-Fi tích hợp MediaTek MT7922 (`wlp1s0`) của laptop, tạo kết nối 1 chặng `10.42.0.1/24` (tắt tiết kiệm điện `powersave = 2`), đạt **`156/117 Mbit/s`**, ping **`1,74 ms` TB**, **`0%` mất gói** (loại bỏ hoàn toàn jitter `100–500 ms` của hotspot điện thoại).

```bash
# 1. Cài tự khởi động trên Laptop (1 lần: đặt vùng VN mở kênh 165/149, watchdog 10 s):
sudo real/laptop/wifi_ap.sh install-autostart
#    Hoặc bật/tắt thủ công (không cần sudo):
real/laptop/wifi_ap.sh start|stop

# 2. Ghép Jetson vào DroneLink5G (1 lần qua cáp USB: tắt wfb-link, lưu mạng ưu tiên 100, bật wifi-watchdog 5 s):
real/laptop/wifi_ap.sh jetson-join

# 3. Chuyển Jetson quay lại chế độ WFB-NG sau này:
ssh -t jetson 'sudo systemctl enable wfb-link && sudo bash ~/drone_ws/scripts/wifi_mode.sh wfb'
```

### 8.3 Camera Bụng, Luồng IR Preview & Daemon `bench_ctl.py` (`:8093`)

- **Camera bụng (`real/jetson/belly_cam.sh`, dịch vụ `belly-cam`):** Camera UVC góc rộng 150° (`icSpring 32e6:9221`), thu `1280×720 MJPEG @ 30 fps` → giải mã + mã hóa H.264 phần cứng (`nvv4l2decoder` + `nvv4l2h264enc`, chỉ tốn `~11%` 1 nhân Nano) ra RTP UDP `127.0.0.1:5602` (`3000 kbit/s` trên WFB, `1200 kbit/s` trên Wi-Fi/cáp), tự đặt chống nháy `50 Hz`.
- **Luồng xem trước IR (`ir_tap.py`):** Tách ảnh IR trái `640×480 @ 15 Hz` (`--raw`, không CLAHE lại) qua TCP `:5610` tới `bench_ctl.py` để mã hóa H.264 phần cứng (`1 Mbit/s` trên WFB/cáp, `600 kbit/s` trên Wi-Fi) → laptop UDP `:5601`.
- **Daemon `bench_ctl.py` (`bench-ctl.service`, HTTP/1.1 Keep-Alive trên cổng `:8093`):**
  - Nhận kết nối từ subnet `10.5.0.x`, `192.168.55.x`, `10.42.0.x`, `127.x` và `/24` của `wlan0`.
  - Các endpoint chính: `GET /status` (kèm danh sách bản đồ `*.npz`), `POST /apply` (bật/tắt VIO chế độ `flight` hoặc `bench`), `GET /flight` (đọc JSON từ `/dev/shm/drone_vio/` ở `5 Hz`), `GET /checks` (kiểm tra phần cứng/Docker/service).
  - Tự động phát relay video UDP `:5600`/`:5601` khi có client poll trong vòng `10 s` và tự dừng khi đóng cửa sổ GUI.

### 8.4 Raspberry Pi 5 + Camera Module 3 (`real/camera/README.md`)

- **Kết nối mạng:** Cắm dây Ethernet trực tiếp từ laptop (`enx98fc84e3c257` = `10.42.0.1`) tới Pi 5 (`eth0` = `10.42.0.27/24`; Wi-Fi dự phòng `192.168.0.27`).
- **Truy cập hình ảnh:** Trình duyệt `http://10.42.0.27:8000/`, luồng MJPEG thô `http://10.42.0.27:8000/stream.mjpg` (VLC / OpenCV), ảnh chụp đơn `/snapshot.jpg`. Trên Ethernet 1 Gbit đạt `29,3/30 fps`, độ trễ `23 ms` trung vị (`0%` mất gói).
- **Cấu hình chống rung động cơ:** Cảm biến `1536×864 @ 120 fps`, phơi sáng cố định **`1 ms`** (`--exposure-us 1000`, đóng băng rung `100–245 Hz`), gain cố định **`8`**, lấy nét tay **`2 m`** (`0,50 dioptres`, nét từ `1,4–3,6 m`), chọn khung nét nhất trong mỗi 4 khung (`--send-every 4 --pick`) → `30 fps`.
- **Cài đặt & Quản lý dịch vụ (`drone-cam.service`):**
  ```bash
  scp real/camera/cam_stream.py real/camera/drone-cam.service duonganthinh@10.42.0.27:drone_cam/
  ssh -t duonganthinh@10.42.0.27 'pkill -f "^python3 cam_stream.py"; sudo install -m 644 ~/drone_cam/drone-cam.service /etc/systemd/system/ && sudo systemctl daemon-reload && sudo systemctl enable --now drone-cam'
  # Kiểm tra / dừng: ssh duonganthinh@10.42.0.27 'systemctl status drone-cam'
  ```
  *(Lưu ý: `drone-cam.service` xung đột với `aruco-mission` và `aruco-recorder`.)*

---

## Chương 9: Quy trình Vận hành Ngày bay (Flight Console & Pre-flight)

### 9.1 Điểm Khởi chạy Nhanh (`docs/flight-console.md`, `docs/wfb-field.md`)

- **Biểu tượng Desktop "Drone Flight Console"** = `real/laptop/field_start.sh --flight`: tự chờ Jetson khởi động (tối đa `90 s`), đồng bộ giờ Jetson (chỉ khi VIO tắt), bật dịch vụ/liên kết hai đầu và mở `flight_console.py` (chạy trong `systemd-run --user --scope` để không bị chết khi đóng cửa sổ terminal).
- **Biểu tượng Desktop "Bench Field Test"** (`~/Desktop/bench-field.desktop`) = `real/laptop/field_start.sh`: mở `bench_gui.py` cho bài đi bộ cầm tay đo VIO.
- **Chạy từ terminal:**
  ```bash
  python3 real/laptop/flight_console.py                 # Chỉ mở cửa sổ Flight Console
  python3 real/laptop/bench_gui.py                      # Chỉ mở cửa sổ Bench Walk GUI
  python3 real/laptop/preflight.py [--no-fc]            # Chạy kiểm tra trước bay (exit 1 nếu có FAIL)
  python3 real/laptop/preflight.py --fix <ten_fix>      # Tự sửa: wfb_gs|wifi_ap|jetson_services|jetson_clock|sync|start_vio|apply_profile
  python3 real/laptop/preflight.py motortest            # Thử từng động cơ (THÁO CÁNH!)
  python3 real/laptop/preflight.py fclog [--id N]       # Tải ULog mới nhất từ FC qua USB -> data_bench/fclog/
  ```

### 9.2 Quy trình 2 Bước cho Ngày bay (Kakute H7 + Jetson)

#### Bước A: Tại bàn (Cắm USB-C vào FC — làm 1 lần mỗi ngày và sau mọi lần sửa/va chạm)
1. **Tháo hết cánh quạt**, cắm pin, bật tay cầm RC. Mở **Drone Flight Console** và bấm **Run checks**. Tool đọc toàn bộ tham số FC qua USB và lưu ảnh chụp tham số vào `data_bench/flight_sessions/last_fc_usb.json` (sẽ được dùng lại khi ra bãi không cắm dây).
2. Bấm **Motor test (props OFF)**: quay lần lượt từng motor ở `15%` ga trong `2 s`; mỗi motor bắt buộc làm dòng pin tăng **`>= 0,08 A`** (phát hiện lỗi đứt pha/mất motor như `log67`).
3. Nếu mục Profile báo `WARN`, bấm **Fix (Apply profile)**: đây là **nơi duy nhất** cho phép ghi tham số lên FC (có hộp xác nhận và tự động sao lưu đầy đủ vào `real/params/fc_backup/`). Reboot FC sau khi áp dụng.

#### Bước B: Ngoài bãi bay (Không dây, drone đặt yên trên mặt đất)
1. Mở `flight_console.py` (tự động bật `DroneLink5G` nếu `wfb-gs` đang tắt). Bấm **Run checks** kiểm tra kết nối, đồng hồ Jetson, mã băm `md5` của 16 file script và snapshot tham số FC.
2. Chọn bản đồ LiDAR ở ô **Map** (tự chọn `hall_flight_map_20261205_r11.npz` nếu có sẵn trong `~/drone_ws/data`, hoặc `none`), giữ mặc định `lidar` / `dots` / `sup` đang tick và bấm **Start VIO (flight)** → chạy `vio_bench.sh --px4 --lidar --supervisor [--lidar-map <map>]`. **Giữ máy bay hoàn toàn đứng yên** cho tới khi OpenVINS báo khởi tạo xong.
3. Quan sát **HUD sống `5 Hz`**: Điện áp pin (`V`, `V/cell`, `A`, `%`), trạng thái `DISARMED`/`ARMED`, chế độ bay, độ cao PB04 (`cm`), cờ EKF2 (`flow`/`EV pos`/`EV yaw`), nguồn supervisor (`lidar`/`lidar_r2`/`vio`/`holdover`/`hover_hold`), VIO → FC, và Obstacles.
4. Bấm **Start flight log** (ghi ROS 2 bag trên Jetson, giới hạn `600 s`, mặc định `~120 KB/s` không ghi IR thô để tránh nghẽn thẻ SD; chỉ tick **+IR** khi cần debug ảnh). Bay thử → bấm **Stop flight log**.
5. *Lưu ý sau khi vừa boot:* PX4 Collision Prevention có thể giữ Hold `5 s` nếu chưa nhận dữ liệu vật cản; sau khi DDS Jetson lên (`~18–29 s`), gạt chế độ Position 1 lần. **Nếu có bất kỳ hành vi bất thường nào trên không, gạt ngay sang chế độ Altitude** để tắt hoàn toàn VIO và Collision Prevention.
6. *Tính tự lập hoàn toàn:* Vòng bay không phụ thuộc Laptop (VIO, LiDAR, tránh vật cản, DDS và ghi bag chạy tách phiên trên Jetson). Nếu mất Wi-Fi/WFB, máy bay vẫn bay bình thường và bag vẫn ghi đủ.
7. Quay về bàn: cắm cáp USB → bấm **Copy rec (cable)** và **FC log (USB)**.

### 9.3 Bảng Ngưỡng Kiểm tra Trước bay (`preflight.py`)

| Nhóm | Hạng mục kiểm tra | Ngưỡng WARN / FAIL | Ý nghĩa & Khắc phục |
|---|---|---|---|
| **Link** | `wfb-ng` / `DroneLink5G`, video bụng | Supervisor tắt / không có gói | Bấm Fix `wfb_gs` hoặc `wifi_ap` |
| **Jetson** | `bench_ctl`, đồng hồ, `md5` 16 script, D430, USB-TTL (đúng 1 `-port0`), LiDAR UART, `drone-ros:vio`, ổ đĩa `>= 8 GB`, nhiệt `< 70 °C` | Lệch giờ `> 2 s`, sai `md5`, thiếu thiết bị, nóng | Bấm Fix `jetson_clock` (khi VIO tắt), `sync`, `jetson_services` |
| **Jetson (VIO bật)** | Phiên uXRCE-DDS, OpenVINS đã init | Không có `"session established"` hoặc `"successful initialization"` | Khởi động lại VIO; kiểm tra dây TELEM1 |
| **Jetson (VIO bật)** | VIO → FC, lệch EKF vs VIO | `< 8 Hz`, trễ `> 150 ms` (FAIL `> 200 ms`), `quality < 50`, lệch `> 0,3 m` (FAIL `> 1 m`) | Kiểm tra ánh sáng/chuyển động/bản đồ |
| **Jetson (VIO bật)** | Obstacles → FC | `< 6 Hz`, depth `< 3 Hz`, mất 1 nguồn | Quan trọng vì `CP_DIST > 0` sẽ khóa bay ngang |
| **FC (USB)** | Disarmed, Position mode, Pin, cảm biến, PB04 `12–35 cm`, RC, Kill switch (`RC_MAP_KILL_SW`) | Pin `< 3,85 V/cell` WARN, `< 3,7 V/cell` FAIL | Sạc pin, kiểm tra công tắc `SB`/`SD` |
| **FC (USB)** | Tham số bắt buộc: `SENS_FLOW_ROT 0`, `EKF2_BARO_CTRL 1`, `EKF2_EV_QMIN 50`, `UXRCE_DDS_CFG 101`, `SER_TEL1_BAUD 921600`, `UXRCE_DDS_PTCFG 1`, `EKF2_EV_CTRL` **không bật bit `4`** | Bất kỳ sai khác nào = FAIL | Tránh lặp lại lỗi `log67`; đối chiếu `kakuteh7_px4_smooth_move.params` |
| **FC (USB)** | Kết quả Motor Test | Chưa test / lỗi / cũ `> 12 h` | Chạy `preflight.py motortest` (tháo cánh) |
| **FC qua DDS (bãi bay)** | `vehicle_status`, cờ failsafe, EKF2, snapshot param | Mất `vehicle_status > 3 s`, lỗi motor/ESC/IMU/pin/RC, snapshot `> 48 h` | DDS không đọc được param nên dùng lại `last_fc_usb.json` |

### 9.4 Quy trình Đi bộ Đo Bench (`bench_gui.py`) & Hệ thống 3 Nguồn Log

**Quy trình 5 nút trên `bench_gui.py`:**
1. Để mặc định **auto** exposure + tick **dots** (`30 fps` luân phiên trên USB 3), bấm **1 Apply**. Đảm bảo "IR brightness" báo xanh (mức xám `40–140`, bão hòa `< 1%`). Giữ yên tới khi OpenVINS báo `"tracking"` (`"initialised, still"` khi đứng yên là bình thường do ZUPT).
2. Rút cáp USB. Bấm **2 Start recording** và đứng yên trên vạch băng dính (`"STARTING RECORDER"` trong `1,5–6 s` rồi đếm ngược `5 s`).
3. Bấm **3 Go** và đi hết vòng. Về đúng vạch băng dính bấm **4 Stop at start**, đứng yên `3 s`, bấm **5 Stop recording** (tự dừng nếu đạt `900 s`, còn `< 3 GB` ổ đĩa, hoặc `< 300 MB` RAM).
4. Cắm lại cáp USB → bấm **Copy last recording to laptop** (`rsync` về `data_bench/` kèm `marks.csv` và `meta.json`).

**3 nguồn Log của mỗi chuyến bay:**
1. **Console JSONL (trên Laptop):** `data_bench/flight_sessions/<YYYYMMDD_HHMMSS>/console.jsonl` + `motor_test_*.json` (lưu toàn bộ check, thao tác và `/flight` `1 Hz` — sống sót ngay cả khi Jetson sập).
2. **Jetson ROS 2 Bag:** `~/drone_ws/data/rec_<UTC>` (`FLIGHT_TOPICS`: IMU, exposure, poseimu, trạng thái FC, visual odometry, obstacle_distance, `/scan`; `~120 KB/s`, giới hạn `600 s`).
3. **FC ULog:** Thẻ nhớ Kakute H7, tải về `data_bench/fclog/` (hoặc lưu trữ tại `~/Documents/log_bay/`).

---

## Chương 10: Hệ thống Mô phỏng (PX4 + Gazebo Harmonic & ArduPilot + Gazebo)

### 10.1 PX4 v1.17.0 SITL + Gazebo Harmonic + ROS 2 Jazzy (`docs/sim.md`)

> **Quy tắc bắt buộc:** Tuyệt đối **không build hoặc khởi chạy PX4 trong shell đã `source` ROS 2** (xung đột 2 bản Gazebo). Luôn giữ `NumPy < 2` (`1.26.4`, ghim `pandas<2.3`) vì NumPy 2 làm hỏng `cv_bridge`. Các topic PX4 ROS 2 có hậu tố phiên bản (VD: `/fmu/out/vehicle_status_v1`). Không có `--no-gcs`, PX4 sẽ không cho arm trừ khi mở QGC.

**Các lệnh vận hành mô phỏng PX4 hàng ngày:**
```bash
# 1. Bay hover cơ bản (mô hình x500, cất cánh 3 m, giữ 8 s, hạ cánh, in PASS/FAIL)
scripts/sim.sh x500 --no-gcs
# Terminal 2:
source scripts/env.sh && python3 scripts/offboard_hover_test.py

# 2. Mô hình đầy đủ cảm biến (x500_full trong phòng indoor 20x14x3 m không GPS: MTF-01P, D430 IR+Depth, YDLIDAR)
scripts/sim.sh x500_full --world indoor --no-gcs
# Terminal 2:
scripts/bridge.sh
# Terminal 3 (kiểm tra cảm biến & bay thử):
source scripts/env.sh && python3 scripts/check_sensors.py
source scripts/env.sh && python3 scripts/offboard_pattern_test.py --alt 1.5 --side 3.0

# 3. Kiểm thử OpenVINS Stereo VIO trọn gói (hỗ trợ tạo nhiễu rung, ánh sáng yếu, tường trơn)
scripts/vio_test.sh --imu fc --fc-source filtered --vibration sess014 --world indoor_1k --speed 1.5 --light 0.1

# 4. Kiểm thử VIO -> PX4 EKF2 & bộ 5 kịch bản stress Position Supervisor (s1–s5)
scripts/vio_px4_test.sh --ev vio --mag-type 6 --ev-ctrl 13 --route room
OMP_NUM_THREADS=2 ROS_DOMAIN_ID=11 ROS_LOCALHOST_ONLY=1 GZ_PARTITION=px4_sitl_11 UXRCE_PORT=8899 \
    bash scripts/vio_px4_test.sh --suite

# 5. Mô hình khớp thực tế Kakute H7 / khung T810 tải đầy (3,087 kg, airframe 4052, rung ICM42688P)
python3 sim/tools/make_kakute_airframe.py && scripts/install_model.sh
scripts/sim.sh gz_t810_loaded_quad --world indoor_1k --no-gcs --vibration kakute

# 6. Chạy hàng loạt song song không giao diện (KHÔNG chạy 2 lệnh sim_batch.sh cùng lúc vì trùng instance ID!)
scripts/sim_batch.sh logs/kakute_sim/out sim/kakute_cases_hover.txt 4

# 7. Tối ưu PID tự động bằng CEM (~1 giờ với --par 3)
python3 -W ignore scripts/kakute_param_opt.py rate logs/kakute_sim/opt_loaded/rate --gens 5 --pop 6 --par 3
```
*(Ghi chú cài mới từ đầu: `scripts/install_system.sh`, build `Micro-XRCE-DDS-Agent v2.4.3`, `colcon build` trong `ros2_ws` gồm `px4_msgs release/1.17` và `open_vins` + 2 patch `open_vins-jazzy-headers.patch` & `openvins-init-state.patch`, `scripts/install_model.sh`, `make px4_sitl_default`.)*

### 10.2 ArduPilot SITL + Gazebo + OpenVINS (`docs/sim-ap.md`, `docs/autonomy-plan.md`)

Môi trường vòng kín dùng mã bay ArduCopter 4.8.0 SITL thật + mô phỏng nhiễu ảnh/đèn chói (`sensor_noise.py`) + mô phỏng MTF-01P Lucas-Kanade (`mtf01_sim.py`) + gió giật (`gust_plugin`) + OpenVINS thật + `vio_mavlink.py`.

```bash
# Chạy 1 kịch bản (~3 phút, ~0.9x thời gian thực: cất cánh 1,5 m, hover 20 s, bay vuông 3 m, hover 20 s, hạ cánh)
source scripts/env.sh
python3 sim/ap/run_test.py --scenario shiny   # Các kịch bản: nominal, lowlight, verydark, lowtex, shiny, epoxy, shiny_dim, lowtex_dim, painted, worst

# Chạy hàng loạt (khuyến nghị --parallel 3; 4+ dễ treo khi khởi tạo) và in bảng kết quả
python3 sim/ap/batch.py sim/ap/cases_sweep.txt --parallel 3
python3 sim/ap/batch.py --table
```

**Các phát hiện quan trọng từ mô phỏng (cơ sở cho kế hoạch tự hành 5 pha trong `docs/autonomy-plan.md`):**
- **Trung bình hóa Flow (`FLOW_OPTIONS 2`, `53 ms`):** Giảm sai số giữ vị trí xuống 2–3 lần (`0,24–0,30 m` so với `0,57–0,71 m` khi dùng flow thô `100 Hz`).
- **Kết hợp VIO + Flow:** Giảm sai số giữ vị trí xuống **`0,09–0,14 m`** và độ trôi vòng kín còn **`0,03–0,06 m`** (flow đơn lẻ trôi `3–4%` quãng đường và **rơi** trên sàn bóng `shiny` vì đèn trần tạo chất lượng ảo `~205/255`).
- **Giới hạn mặt sàn xấu & thiếu sáng:** Sàn `epoxy`, `lowtex`, ánh sáng `<= 8%` vẫn làm rớt nếu thiếu đèn chiếu phụ trợ → cần lắp đèn pha IR `850 nm` (không chấm) cho D430 và vòng LED chiếu sàn cho MTF-01P.

---

## Chương 11: Tự hành Cuộc thi UAV 2026 (Bảng C) & Chính sách Điều hướng RL

### 11.1 Đường bay Cuộc thi UAV 2026 Bảng C & Pipeline P2P (`docs/competition-p2p.md`)

- **Nhiệm vụ:** Giao **`3` hộp hàng** (`0,25 / 0,5 / 1,0 kg`, `150×120×100 mm`, dán mã ArUco trên nắp) trong `< 5 phút` trên sân `~24 × 99 m`: quét mã → gắp hộp tại `(0; 5,4)` → luồn hành lang gồm 4 tòa nhà cao `6 m` (khe `2,6 m`), 2 cổng lệch `2×2 m` (lệch ngang `1,8 m`, gió quạt `6 m/s`), đường hầm `3×3×3 m` → nhận diện bãi đích ArUco `id 10` tại `(90,6; 4,4)` → đặt hộp (không thả rơi) → bay về xuất phát `(0; 0)`. Giới hạn máy bay `<= 4 kg`, kích thước `<= 800 mm`.
- **Pipeline P2P 9 thành phần (`sim/ap/p2p_test.py`):**
  - EKF3 chạy cục bộ (VIO + Flow + Rangefinder); node nhiệm vụ giữ riêng phép biến đổi `World ← EKF (x, y, yaw)` (tuyệt đối không bơm ngược bước nhảy vào EKF).
  - Hợp nhất 3 nguồn neo bản đồ: **ArUco `solvePnP`** (camera bụng), **LiDAR ICP 2D** (`6 Hz`, khử méo quay `167 ms`), và **Depth Anchor 3D** (`5 Hz`, `<= 6 m`, thấy trọn khung cổng & đường hầm) cùng cơ chế **VIO re-align** (`--realign-after 1`).
- **Các lệnh chạy mô phỏng bài thi (`T1` hover → `T4` một chiều → `T5` khứ hồi → `T6` trọn 3 chuyến):**
  ```bash
  # Chạy T4 chuẩn (đạt 10/10 sạch, sai số cổng 0,09–0,15 m, hạ cánh 0,01–0,20 m)
  python3 sim/ap/p2p_test.py --task t4 --anchors both --depth-anchor --vio-realign

  # Chạy T6 tốc độ thi đấu (--fast: cung tròn R=2,7 m, 3 m/s trong sân / 4 m/s ngoài trống -> 6/6 sạch trong 276–286 s!)
  python3 sim/ap/p2p_test.py --task t6 --fast --speed 3 --speed-open 4 --a-lat 2.5 --flow-max 4 \
      --anchors both --depth-anchor --vio-realign

  # Chạy hàng loạt (4 song song) & in bảng
  python3 sim/ap/batch.py sim/ap/cases_p2p_depth2.txt --p2p --parallel 4
  ```
- **Điểm tồn đọng:** Chế độ bay thẳng về (`straight return`, mặc định mới) bị trôi flow `3,3–4,7 m` qua bãi trống khiến không thấy mã ArUco hộp ở lượt 2 (tỷ lệ đạt giảm còn `3/10` hoặc `1/10` khi camera chúc `12°`). Cần bổ sung mẫu tìm kiếm mã hộp hoặc bay về bám dọc tòa nhà (`--return-course`).

### 11.2 Chính sách Điều hướng Học tăng cường (RL Navigation Policy) (`docs/rl-policy.md`)

Mục tiêu: Điều hướng tránh vật cản theo mục tiêu kế tiếp **không cần bản đồ sân** (chạy `15 Hz`, xuất lệnh vận tốc ngang cố định hướng mũi `+x`).

- **Mô hình đang triển khai (2026-12-05):** `real/jetson/rl_policy.npz` (`352.772 B`, bản **`301M`** từ `rl-nav-px4-c2`). Mạng MLP `81 -> 256 -> 256 -> 2` (`tanh`), đầu vào `OBS_DIM = 81` (vận tốc, roll/pitch, mục tiêu kế & mục tiêu sau, `vmax`, hành động trước, `32` bin độ sâu `±40° <= 6 m`, `32` cung LiDAR `<= 8 m` + cờ có LiDAR). Huấn luyện bằng PPO (`16.384` môi trường song song, preset động lực học `FC_PX4` khớp Kakute H7 `MPC_TILTMAX_AIR 15°`).
- **Kết quả kiểm chứng:** Đạt **`80,0%`** số màn giải được dưới điều kiện trôi `px4_drift`, và vượt qua **`4/4` lượt Gazebo vòng kín (`T4`)** với khoảng cách an toàn xấu nhất `0,244 m`, hạ cánh `<= 0,424 m` ngay cả khi VIO+flow trôi `2,0 m`.
- **Quy tắc an toàn & Chạy chế độ Bóng (Shadow Mode) trên Jetson:** `real/jetson/rl_shadow.py` **chỉ ghi log CSV vào `~/drone_ws/data/rl_shadow/`, tuyệt đối không mở socket MAVLink hay phát lệnh điều khiển tới FC**.

```bash
# 1. Kiểm thử đơn vị & huấn luyện thử trên CPU Laptop
PYTHONPATH=rl/.torch python3 rl/tests/test_obs.py
PYTHONPATH=rl/.torch python3 rl/train.py --easy --steps 1.5e6 --n-envs 128 --threads 8 --pool 2000 --out rl/runs/test

# 2. Huấn luyện trên Kaggle GPU T4 (~30 giờ/tuần) & kéo kết quả về
python3 rl/kaggle/build.py --slug rl-nav-t2 -- --steps 1.5e8 --n-envs 16384 --horizon 32 --minibatches 8 --pool 12000 --eval-every 5e7
kaggle kernels push -p rl/kaggle
rl/kaggle/wait_pull.sh rl-nav-t2 rl/runs/2026-12-07/rl-nav-t2 120

# 3. Đánh giá chính sách trên Gazebo SITL
python3 sim/ap/p2p_test.py --task t4 --anchors aruco --vio-realign --policy real/jetson/rl_policy.npz

# 4. Chạy SHADOW MODE trên Jetson Nano (khi vio_bench.sh --px4 --lidar --supervisor đang chạy)
ssh jetson 'docker exec drone-ros-vio python3 /scripts/rl_shadow.py --px4 --lidar --policy /scripts/rl_policy.npz --goal 3,0'
#    Đo tốc độ suy luận trên Jetson (trên laptop mất 0,067 ms + 1,10 ms binning; CHƯA đo thực tế trên Nano):
ssh jetson 'cd ~/drone_ws/scripts && python3 rl_shadow.py --bench --policy rl_policy.npz'
```

---

## Chương 12: Công cụ Phát triển, Danh mục Script & Xử lý Sự cố (Gotchas)

### 12.1 Trợ lý Phát triển Gemini (`scripts/gemini.sh`) & Google Colab (`rl/colab_run.py`) (`docs/gemini-colab.md`)

- **`scripts/gemini.sh` (gọi `agy` CLI `1.5.11`, mặc định `gemini-4-neon-medium`):** Dùng để giao việc đọc hàng loạt file/log, kiểm tra diff (`git diff | scripts/gemini.sh -`), rà soát tham số (chỉ đọc; nối tiếp phiên bằng `--continue <id>`). Không dùng để đụng phần cứng, SSH, hay sửa tham số bay.
- **`colab` CLI (`0.8.0`) & `rl/colab_run.py`:** Chạy huấn luyện RL trên GPU Colab (`T4`, `L4`, `G4`, `A100`, `H100` — lưu ý ghi đúng tên `--gpu` vì gõ sai sẽ tự cấp `A100` tốn compute unit; luôn dùng `colab stop` để tắt VM nhàn rỗi). Kiểm tra trạng thái bằng `python3 rl/colab_run.py --check`. *(Nếu gặp lỗi `HTTP 503` từ Colab assign như ngày 2026-12-04/05, chuyển sang dùng Kaggle.)*

### 12.2 Bảng Tra cứu Nhanh Lỗi Thường Gặp & Cách Khắc phục (`docs/gotchas.md`)

| Vấn đề / Triệu chứng | Nguyên nhân gốc | Cách khắc phục ngay |
|---|---|---|
| Lệnh `pkill -f` làm chết luôn phiên SSH/terminal hoặc giết nhầm container VIO | Mẫu chuỗi nằm trong chính dòng lệnh bash hoặc trong lệnh `docker run` của `vio_bench.sh` | Dùng `pgrep -f "[x]yz" \| xargs -r kill`, hoặc giết theo PID chính xác: `systemctl show -p MainPID --value <unit>` |
| `setsid -f` không chạy ngầm; rút cáp USB là tiến trình trên Jetson chết | Ubuntu 18.04 bỏ qua `setsid -f`; `neifui-desktop.local` phân giải về `192.168.55.1`; CycloneDDS bám USB | Dùng `(setsid sh -c "..." </dev/null >/dev/null 2>&1 &)`; đặt `ROS_LOCALHOST_ONLY=1`; SSH qua IP Wi-Fi/WFB |
| `ros2 bag record` qua `ssh -t` ghi 0 byte | Nhận tín hiệu `SIGTTIN` khi chạy không có stdin | Thêm `< /dev/null` vào cuối lệnh `timeout ... ros2 bag record` |
| Jetson treo cứng khi vừa chạy live VIO vừa quay bag | Ghi bag không giới hạn làm đầy `5 GB` trong 10 phút + nghẽn thẻ SD | Luôn dùng `--record <giây>` cố định; khi bay tắt ghi IR thô (chỉ `~120 KB/s`) |
| OpenVINS báo `"VIO RESET: speed 69586 m/s"` hoặc nhảy loạn | Đồng bộ đồng hồ Jetson **trong khi** VIO đang chạy | Luôn sync đồng hồ Jetson **trước** khi bấm Start VIO |
| OpenVINS không xuất pose ngay sau khi khởi động | Tính năng ZUPT (không xuất pose khi bàn thử đứng yên) | Bình thường — di chuyển bàn thử/drone là pose bắt đầu chạy |
| OpenVINS segfault ngay khi khởi động (`unable to parse all parameters`) | Có dấu hai chấm `:` trong phần chú thích trên dòng giá trị YAML | Xóa dấu `:` trong comment YAML và kiểm tra bằng `cv2.FileStorage` |
| Độ trễ VIO trên Nano vọt lên `1,55 s`, nhảy vị trí vài mét | Bật `CLAHE` trong OpenVINS chồng lên `rs_ir_pub.py --tone-map` | Đặt `histogram_method: "NONE"` trong OpenVINS (mặc định `vio_bench.sh` tự đặt) |
| Trễ ghi trạng thái/gián đoạn `> 1 s` mỗi `~37 s` khi quay bag | Ghi file JSON trạng thái sống đồng bộ vào `/data/` (thẻ SD) | Đã chuyển sang RAM `/dev/shm/drone_vio/` + ghi CSV bất đồng bộ |
| EKF2 reset XY liên tục khi chuyển `vio -> holdover` | Trộn `timestamp_sample` có trễ và không trễ vượt `400 ms` | Dùng `pos_supervisor.py` (lan truyền mọi nguồn về `now`, phát đều `10 Hz`) |
| `EKF2_HGT_REF=0` trôi độ cao `-2,9 m` theo nhiệt; `HGT_REF=2` gây reset Z | `HGT_REF=0` đóng băng `baro_bias`; `HGT_REF=2` cần `RNG_CTRL=2` | Áp dụng `kakuteh7_px4_rng_hgt_ref.params` (`HGT_REF 2`, `RNG_CTRL 2`, `BARO_CTRL 1`) |
| Motor 3 & 4 không quay trên Kakute H7 sau khi bật Bidir DShot | Driver STM32 PX4 v1.17 chỉ hỗ trợ Bidir trên 1 timer (motor trải trên TIM2 & TIM3) | Trên v1.17: giữ `DSHOT_BIDIR_EN = 0`. Trên v1.18 (đang nạp): giữ `PWM_MAIN_TIM0/1 -4` (DShot300 một chiều) |
| `battery_status` bị đứng im sau khi sửa tham số PX4 v1.17 | Lỗi `DynamicSparseLayer` ghi đè slot `BAT1_*` khi đang chạy | Luôn **reboot FC** sau mọi lần đổi tham số và kiểm tra điện áp sống |
| Không thấy topic `/fmu/*` trên Jetson dù DDS đã nối | Thiếu `UXRCE_DDS_PTCFG 1` hoặc quá 10 participant CycloneDDS | Đặt `UXRCE_DDS_PTCFG 1` trên FC; `MaxAutoParticipantIndex 32` trong `CYCLONEDDS_URI` |
| YDLIDAR nhận toàn gói lỗi hoặc byte `2A 55` thay vì `AA 55` | Thiếu dây GND xoắn đôi về pin 9; `/dev/ttyTHS1` khởi động ở 7-bit | Xoắn đôi GND pin 9 với TX pin 10; chạy `stty -F /dev/ttyTHS1 115200 cs8 raw` |
| WFB-NG không nhận được gói nào khi gọi bằng dòng lệnh | `wfb-ng` parse `-p` và `-i` bằng `atoi` (`0x20` bị thành `0`) | Truyền số thập phân (VD `-p 32`) và dùng cùng `-i 7669` ở hai đầu |
| Kalibr không nhận diện được góc bảng AprilGrid / lỗi `cam1` | Ảnh quá tối (25–44 DN), in mực phun thay vì laser, hoặc `cam1` auto-init lỗi | In laser dán phẳng; dùng `--stretch`/`--clahe 4`; pipe `printf '385\n385\n' \|` |
| Replay trên Laptop kết quả tản loạn / xung đột `/ov_msckf/poseimu` | Node OpenVINS cũ còn sót lại; bag `bench_ctl` có sẵn `/ov_msckf/poseimu` | Kiểm tra `pgrep -af "[r]un_subscribe_msckf"`; luôn dùng `replay_laptop.sh` (tự lọc `--topics`) |

### 12.3 Danh mục Tra cứu Nhanh các Script Chính

- **Trên Jetson (`real/jetson/` → đồng bộ tới `~/drone_ws/scripts/`):**
  `vio_bench.sh` (khởi chạy tổng), `rs_ir_pub.py` (D430 IR/Depth/AE/ToneMapper), `px4_imu_to_ros.cpp` (IMU C++ DDS), `pos_supervisor.py` (giám sát định vị `10 Hz`), `vio_px4.py` / `vio_mavlink.py` (cầu VIO PX4/AP), `ydlidar_s2.py` (LiDAR `/scan`), `lidar_loc.py` (ICP sống), `obstacle_px4.py` / `depth_obstacle.py` (tránh vật cản), `bench_ctl.py` (daemon `:8093`), `belly_cam.sh` (H.264 bụng), `ir_tap.py` (H.264 IR), `wfb_drone.sh` / `install_wfb.sh` / `wifi_mode.sh` / `wifi_watchdog.sh` / `wifi_cap.sh` (mạng/radio), `setup_lidar_pins.sh`, `rl_shadow.py` (RL bóng), `sync.sh` (đẩy code từ laptop).
- **Trên Laptop (`real/laptop/`):**
  `field_start.sh` (khởi chạy thực địa tất cả-trong-một), `flight_console.py` (giao diện ngày bay), `preflight.py` (kiểm tra & tự sửa + `motortest` + `fclog`), `bench_gui.py` (giao diện đi bộ bench), `jetson_link.py` (chọn đường truyền), `wfb_gs.sh` / `wifi_ap.sh` (trạm mặt đất WFB & Hotspot 5 GHz), `px4_params.py` (đọc/ghi param & shell PX4), `record_loop.sh` / `record_calib.sh` (quay dữ liệu có giọng nói), `replay_laptop.sh` / `ov_loop_score.py` / `cam_imu_check.py` / `vio_diag_plot.py` (replay & chấm VIO), `px4_flow_rot_check.py` / `px4_imu_compare.py` / `px4_hover_hold.py` / `px4_sysid.py` (phân tích ULog).
- **Mô phỏng & Tự hành (`scripts/`, `sim/ap/`, `rl/`):**
  `scripts/sim.sh`, `scripts/bridge.sh`, `scripts/vio_test.sh`, `scripts/vio_px4_test.sh`, `scripts/sim_batch.sh`, `scripts/flight_summary.py`, `scripts/supervisor_plot.py`, `scripts/kakute_param_opt.py`, `sim/ap/run_test.py`, `sim/ap/p2p_test.py`, `sim/ap/batch.py`, `rl/train.py`, `rl/kaggle/build.py`, `rl/colab_run.py`.
