// RealSense D430 DJI-Style ActiveTrack + 3D Depth Lock (Shadow Follow-Me)
//
// Why this works on 850 nm monochrome IR where COCO YOLO struggles:
//   1. Lock-on (once, or auto re-acquire):
//      - Auto Face Lock: OpenCV YuNet (FaceDetectorYN) detects face geometry
//        (eyes/nose/mouth) in ~3-5 ms even on noisy monochrome IR.
//      - Manual Box Lock: Click & drag a rectangle on the IR panel to track
//        ANY object (person, cup, hand, drone, gate) — no COCO class needed.
//   2. Every-frame tracking (30 fps):
//      - OpenCV TrackerDaSiamRPN (Siamese RPN, same family as DJI ActiveTrack)
//        tracks the locked appearance patch even when you turn away or move fast.
//      - D430 Depth Gate: filters depth pixels within +-0.45 m of the tracked
//        depth Z_lock so the 3D position never jumps onto the background wall.
//
// Defaults:
//   --width 640 --height 480 --fps 60   (30 fps Depth Laser ON + 30 fps IR OFF)
//   --exposure 10000 --gain 120 --laser 60 --gamma 0.50
//   --standoff 1.8
//
// Controls:
//   Mouse drag (IR panel) : lock onto ANY object (DJI ActiveTrack style)
//   f                     : toggle Auto Face Lock (YuNet) on/off
//   r                     : release current target
//   e                     : toggle IR gamma + CLAHE enhancement
//   [ / ]                 : decrease / increase follow standoff distance (m)
//   s                     : save snapshot PNG
//   q / ESC               : quit
//
// Build (Ubuntu 24.04 + ROS 2 Jazzy librealsense2 + OpenCV 4.6):
//   g++ -O3 -std=c++17 real/laptop/d430_activetrack.cpp -o d430_activetrack \
//       -I/opt/ros/jazzy/include -I/usr/include/opencv4 \
//       -L/opt/ros/jazzy/lib/x86_64-linux-gnu -Wl,-rpath,/opt/ros/jazzy/lib/x86_64-linux-gnu \
//       -lrealsense2 -lopencv_core -lopencv_imgproc -lopencv_highgui \
//       -lopencv_imgcodecs -lopencv_video -lopencv_objdetect -lopencv_dnn -lpthread

#include <librealsense2/rs.hpp>
#include <librealsense2/rsutil.h>
#include <opencv2/objdetect/face.hpp>
#include <opencv2/opencv.hpp>
#include <opencv2/video/tracking.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

struct MouseSelect {
    bool dragging = false;
    bool ready = false;
    cv::Point p0, p1;
    cv::Rect box;
    int max_x = 640;
    int max_y = 480;
};

static void on_mouse(int event, int x, int y, int, void* userdata) {
    auto* ms = reinterpret_cast<MouseSelect*>(userdata);
    int cx = std::clamp(x, 0, ms->max_x - 1);
    int cy = std::clamp(y, 0, ms->max_y - 1);
    if (event == cv::EVENT_LBUTTONDOWN && x < ms->max_x) {
        ms->dragging = true;
        ms->ready = false;
        ms->p0 = cv::Point(cx, cy);
        ms->p1 = ms->p0;
    } else if (event == cv::EVENT_MOUSEMOVE && ms->dragging) {
        ms->p1 = cv::Point(cx, cy);
    } else if (event == cv::EVENT_LBUTTONUP && ms->dragging) {
        ms->dragging = false;
        ms->p1 = cv::Point(cx, cy);
        int x1 = std::min(ms->p0.x, ms->p1.x);
        int y1 = std::min(ms->p0.y, ms->p1.y);
        int x2 = std::max(ms->p0.x, ms->p1.x);
        int y2 = std::max(ms->p0.y, ms->p1.y);
        if (x2 - x1 >= 16 && y2 - y1 >= 16) {
            ms->box = cv::Rect(x1, y1, x2 - x1, y2 - y1);
            ms->ready = true;
        }
    }
}

static void build_gamma_lut(double gamma_val, cv::Mat& lut, double black_level = 16.0) {
    lut.create(1, 256, CV_8U);
    uchar* p = lut.ptr<uchar>();
    for (int i = 0; i < 256; ++i) {
        double v = std::max(0.0, (i - black_level) / (255.0 - black_level));
        v = std::pow(v, gamma_val);
        p[i] = static_cast<uchar>(std::clamp(std::lround(v * 255.0), 0L, 255L));
    }
}

static void enhance_ir(const cv::Mat& gray_in, cv::Mat& bgr_out, bool enable_enhance,
                       const cv::Mat& gamma_lut, cv::Ptr<cv::CLAHE>& clahe) {
    if (!enable_enhance) {
        cv::cvtColor(gray_in, bgr_out, cv::COLOR_GRAY2BGR);
        return;
    }
    cv::Mat tmp1, tmp2;
    cv::LUT(gray_in, gamma_lut, tmp1);
    clahe->apply(tmp1, tmp2);
    cv::cvtColor(tmp2, bgr_out, cv::COLOR_GRAY2BGR);
}

// Depth-gated median depth in the inner 50% of box.
// If z_hint > 0, prefers depth pixels within +-gate_m of z_hint to reject background wall.
static bool gated_box_depth(const cv::Mat& depth_z16, float depth_scale,
                            const cv::Rect& box, float z_hint, float gate_m,
                            float& z_out) {
    if (depth_z16.empty()) return false;
    int cx = box.x + box.width / 2;
    int cy = box.y + box.height / 2;
    int rw = std::max(6, static_cast<int>(box.width * 0.5f));
    int rh = std::max(6, static_cast<int>(box.height * 0.5f));
    cv::Rect roi(cx - rw / 2, cy - rh / 2, rw, rh);
    roi &= cv::Rect(0, 0, depth_z16.cols, depth_z16.rows);
    if (roi.width <= 0 || roi.height <= 0) return false;

    std::vector<uint16_t> all_vals, gated_vals;
    all_vals.reserve(static_cast<size_t>((roi.width / 2 + 1) * (roi.height / 2 + 1)));
    gated_vals.reserve(all_vals.capacity());

    for (int r = roi.y; r < roi.y + roi.height; r += 2) {
        const uint16_t* row = depth_z16.ptr<uint16_t>(r);
        for (int c = roi.x; c < roi.x + roi.width; c += 2) {
            uint16_t d = row[c];
            if (d > 150 && d < 10000) {
                all_vals.push_back(d);
                if (z_hint > 0.0f) {
                    float zm = d * depth_scale;
                    if (std::fabs(zm - z_hint) <= gate_m) {
                        gated_vals.push_back(d);
                    }
                }
            }
        }
    }

    auto& use = (gated_vals.size() >= 12) ? gated_vals : all_vals;
    if (use.size() < 8) return false;
    size_t mid = use.size() / 2;
    std::nth_element(use.begin(), use.begin() + mid, use.end());
    z_out = use[mid] * depth_scale;
    return true;
}

int main(int argc, char** argv) {
    std::string model_dir;
    int width = 640, height = 480, raw_fps = 60;
    int exposure_us = 10000;
    int gain_val = 120;
    int laser_mw = 60;
    double gamma_val = 0.50;
    float standoff_m = 1.8f;
    bool auto_face = true;
    bool enable_enhance = true;
    int check_seconds = 0;
    std::string snapshot_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--models" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--width" && i + 1 < argc) width = std::stoi(argv[++i]);
        else if (a == "--height" && i + 1 < argc) height = std::stoi(argv[++i]);
        else if (a == "--fps" && i + 1 < argc) raw_fps = std::stoi(argv[++i]);
        else if (a == "--exposure" && i + 1 < argc) exposure_us = std::stoi(argv[++i]);
        else if (a == "--gain" && i + 1 < argc) gain_val = std::stoi(argv[++i]);
        else if (a == "--laser" && i + 1 < argc) laser_mw = std::stoi(argv[++i]);
        else if (a == "--gamma" && i + 1 < argc) gamma_val = std::stod(argv[++i]);
        else if (a == "--standoff" && i + 1 < argc) standoff_m = std::stof(argv[++i]);
        else if (a == "--no-auto-face") auto_face = false;
        else if (a == "--check" && i + 1 < argc) check_seconds = std::stoi(argv[++i]);
        else if (a == "--snapshot" && i + 1 < argc) snapshot_path = argv[++i];
    }

    if (model_dir.empty()) {
        std::cerr << "Usage: d430_activetrack --models <dir_with_yunet_and_dasiamrpn>\n";
        return 1;
    }

    std::string yunet_path = model_dir + "/yunet_2022mar.onnx";
    cv::TrackerDaSiamRPN::Params siam_params;
    siam_params.model = model_dir + "/dasiamrpn_model.onnx";
    siam_params.kernel_cls1 = model_dir + "/dasiamrpn_kernel_cls1.onnx";
    siam_params.kernel_r1 = model_dir + "/dasiamrpn_kernel_r1.onnx";
    siam_params.backend = cv::dnn::DNN_BACKEND_OPENCV;
    siam_params.target = cv::dnn::DNN_TARGET_CPU;

    std::printf("Loading YuNet (%s) + DaSiamRPN (%s) ...\n", yunet_path.c_str(), model_dir.c_str());
    std::fflush(stdout);
    cv::Ptr<cv::FaceDetectorYN> face_det =
        cv::FaceDetectorYN::create(yunet_path, "", cv::Size(width, height), 0.6f, 0.3f, 50);

    cv::Ptr<cv::TrackerDaSiamRPN> tracker;
    bool tracking = false;
    std::string track_source = "IDLE";
    cv::Rect track_box;
    float track_score = 0.0f;
    float z_lock = -1.0f;
    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
    bool has_3d = false;
    int low_score_frames = 0;

    try {
        rs2::context ctx;
        auto devs = ctx.query_devices();
        if (devs.size() == 0) {
            std::cerr << "ERROR: No RealSense device found\n";
            return 1;
        }
        rs2::device dev0 = devs[0];
        rs2::depth_sensor sensor0 = dev0.first<rs2::depth_sensor>();
        if (!sensor0.supports(RS2_OPTION_EMITTER_ON_OFF)) {
            std::cerr << "ERROR: Device does not support RS2_OPTION_EMITTER_ON_OFF\n";
            return 1;
        }

        if (sensor0.get_option(RS2_OPTION_EMITTER_ON_OFF) != 0.0f) {
            sensor0.set_option(RS2_OPTION_EMITTER_ON_OFF, 0.0f);
        }
        if (exposure_us > 0) {
            if (sensor0.supports(RS2_OPTION_ENABLE_AUTO_EXPOSURE))
                sensor0.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 0.0f);
            if (sensor0.supports(RS2_OPTION_EXPOSURE))
                sensor0.set_option(RS2_OPTION_EXPOSURE, static_cast<float>(exposure_us));
            if (sensor0.supports(RS2_OPTION_GAIN))
                sensor0.set_option(RS2_OPTION_GAIN, static_cast<float>(gain_val));
        } else if (sensor0.supports(RS2_OPTION_ENABLE_AUTO_EXPOSURE)) {
            sensor0.set_option(RS2_OPTION_ENABLE_AUTO_EXPOSURE, 1.0f);
        }
        if (sensor0.supports(RS2_OPTION_EMITTER_ENABLED))
            sensor0.set_option(RS2_OPTION_EMITTER_ENABLED, 1.0f);
        if (laser_mw >= 0 && sensor0.supports(RS2_OPTION_LASER_POWER))
            sensor0.set_option(RS2_OPTION_LASER_POWER, static_cast<float>(laser_mw));
        sensor0.set_option(RS2_OPTION_EMITTER_ON_OFF, 1.0f);

        rs2::pipeline pipe(ctx);
        rs2::config cfg;
        cfg.enable_stream(RS2_STREAM_DEPTH, width, height, RS2_FORMAT_Z16, raw_fps);
        cfg.enable_stream(RS2_STREAM_INFRARED, 1, width, height, RS2_FORMAT_Y8, raw_fps);

        rs2::pipeline_profile profile = pipe.start(cfg);
        rs2::depth_sensor sensor = profile.get_device().first<rs2::depth_sensor>();
        float depth_scale = sensor.get_depth_scale();
        rs2_intrinsics intrin = profile.get_stream(RS2_STREAM_DEPTH)
                                    .as<rs2::video_stream_profile>()
                                    .get_intrinsics();

        std::printf("Started %s %dx%d @ %d Hz raw | depth_scale=%.5f | fx=%.1f fy=%.1f\n",
                    profile.get_device().get_info(RS2_CAMERA_INFO_NAME),
                    width, height, raw_fps, depth_scale, intrin.fx, intrin.fy);
        std::fflush(stdout);

        rs2::colorizer colorizer;
        colorizer.set_option(RS2_OPTION_COLOR_SCHEME, 0.0f);

        cv::Mat gamma_lut;
        build_gamma_lut(gamma_val, gamma_lut);
        cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.5, cv::Size(8, 8));

        cv::Mat depth_z16(height, width, CV_16UC1, cv::Scalar(0));
        cv::Mat depth_bgr(height, width, CV_8UC3, cv::Scalar(0, 0, 0));
        cv::Mat ir1_raw(height, width, CV_8UC1, cv::Scalar(0));
        cv::Mat ir1_bgr(height, width, CV_8UC3, cv::Scalar(0, 0, 0));
        bool have_depth = false, have_ir = false;

        int raw_cnt = 0, depth_cnt = 0, ir_cnt = 0, trk_cnt = 0;
        double fps_depth = 0.0, fps_ir = 0.0, fps_trk = 0.0;
        double avg_trk_ms = 0.0;
        int calib_cnt[2] = {0, 0};
        double calib_valid[2] = {0.0, 0.0};
        long long laser_on_val = -1;

        auto t_start = std::chrono::steady_clock::now();
        auto t_last_stat = t_start;
        bool saved_snapshot = false;

        const std::string win_name = "D430 ActiveTrack 3D (Drag box or Auto-Face)";
        MouseSelect mouse_sel;
        mouse_sel.max_x = width;
        mouse_sel.max_y = height;
        if (check_seconds == 0) {
            cv::namedWindow(win_name, cv::WINDOW_NORMAL);
            cv::resizeWindow(win_name, 1280, 520);
            cv::setMouseCallback(win_name, on_mouse, &mouse_sel);
        }

        auto start_lock = [&](const cv::Mat& frame, const cv::Rect& box, const std::string& src) {
            cv::Rect b = box & cv::Rect(0, 0, width, height);
            if (b.width < 16 || b.height < 16) return;
            tracker = cv::TrackerDaSiamRPN::create(siam_params);
            tracker->init(frame, b);
            track_box = b;
            tracking = true;
            track_source = src;
            track_score = 1.0f;
            low_score_frames = 0;
            float z0 = -1.0f;
            if (gated_box_depth(depth_z16, depth_scale, b, -1.0f, 0.45f, z0)) {
                z_lock = z0;
            } else {
                z_lock = -1.0f;
            }
            std::printf("LOCKED [%s] box=(%d,%d %dx%d) z_lock=%.2fm\n",
                        src.c_str(), b.x, b.y, b.width, b.height, z_lock);
            std::fflush(stdout);
        };

        while (true) {
            rs2::frameset fs = pipe.wait_for_frames(5000);
            raw_cnt++;

            rs2::depth_frame depth = fs.get_depth_frame();
            rs2::video_frame ir1 = fs.get_infrared_frame(1);

            long long emitter_mode = -1;
            if (ir1 && ir1.supports_frame_metadata(RS2_FRAME_METADATA_FRAME_EMITTER_MODE))
                emitter_mode = ir1.get_frame_metadata(RS2_FRAME_METADATA_FRAME_EMITTER_MODE);
            else if (depth && depth.supports_frame_metadata(RS2_FRAME_METADATA_FRAME_EMITTER_MODE))
                emitter_mode = depth.get_frame_metadata(RS2_FRAME_METADATA_FRAME_EMITTER_MODE);

            if (emitter_mode < 0 || emitter_mode > 1) continue;

            if (laser_on_val < 0) {
                if (raw_cnt > 10 && depth) {
                    cv::Mat dm(height, width, CV_16UC1, (void*)depth.get_data(), cv::Mat::AUTO_STEP);
                    calib_valid[emitter_mode] += 100.0 * cv::countNonZero(dm) / (width * height);
                    calib_cnt[emitter_mode]++;
                    if (calib_cnt[0] >= 6 && calib_cnt[1] >= 6) {
                        double a0 = calib_valid[0] / calib_cnt[0];
                        double a1 = calib_valid[1] / calib_cnt[1];
                        laser_on_val = (a0 >= a1) ? 0 : 1;
                        std::printf("Parity calibrated: emitter_mode=%lld is Laser ON (valid: %.1f%% vs %.1f%%)\n",
                                    laser_on_val, a0, a1);
                        std::fflush(stdout);
                        raw_cnt = depth_cnt = ir_cnt = trk_cnt = 0;
                        t_last_stat = std::chrono::steady_clock::now();
                    }
                }
                continue;
            }

            if (emitter_mode == laser_on_val) {
                if (depth) {
                    cv::Mat dm(height, width, CV_16UC1, (void*)depth.get_data(), cv::Mat::AUTO_STEP);
                    dm.copyTo(depth_z16);
                    rs2::video_frame col = colorizer.colorize(depth);
                    cv::Mat rgb(height, width, CV_8UC3, (void*)col.get_data(), cv::Mat::AUTO_STEP);
                    cv::cvtColor(rgb, depth_bgr, cv::COLOR_RGB2BGR);
                    have_depth = true;
                    depth_cnt++;
                }
                continue; // only run tracker & draw on the clean IR frame (30 fps)
            }

            if (!ir1) continue;
            cv::Mat g1(height, width, CV_8UC1, (void*)ir1.get_data(), cv::Mat::AUTO_STEP);
            g1.copyTo(ir1_raw);
            enhance_ir(ir1_raw, ir1_bgr, enable_enhance, gamma_lut, clahe);
            have_ir = true;
            ir_cnt++;

            // Handle manual box draw
            if (mouse_sel.ready) {
                mouse_sel.ready = false;
                start_lock(ir1_bgr, mouse_sel.box, "MANUAL");
            }

            auto t_trk0 = std::chrono::steady_clock::now();
            cv::Mat faces_draw;

            if (tracking && tracker) {
                cv::Rect new_box;
                bool ok = tracker->update(ir1_bgr, new_box);
                track_score = tracker->getTrackingScore();
                if (ok && new_box.width >= 12 && new_box.height >= 12) {
                    track_box = new_box & cv::Rect(0, 0, width, height);
                    if (track_score < 0.35f) low_score_frames++;
                    else low_score_frames = 0;
                } else {
                    low_score_frames += 5;
                }
                if (low_score_frames > 45) { // lost for ~1.5s
                    tracking = false;
                    track_source = "LOST";
                    has_3d = false;
                    z_lock = -1.0f;
                }
                trk_cnt++;
            } else if (auto_face && have_depth) {
                cv::Mat faces;
                face_det->detect(ir1_bgr, faces);
                faces_draw = faces;
                if (faces.rows > 0) {
                    // Pick highest-confidence / largest face
                    int best_r = 0;
                    float best_area = 0.0f;
                    for (int r = 0; r < faces.rows; ++r) {
                        float area = faces.at<float>(r, 2) * faces.at<float>(r, 3);
                        if (area > best_area) {
                            best_area = area;
                            best_r = r;
                        }
                    }
                    int fx = static_cast<int>(faces.at<float>(best_r, 0));
                    int fy = static_cast<int>(faces.at<float>(best_r, 1));
                    int fw = static_cast<int>(faces.at<float>(best_r, 2));
                    int fh = static_cast<int>(faces.at<float>(best_r, 3));
                    // Expand slightly around head for stable Siamese tracking
                    cv::Rect head_box(fx - fw / 5, fy - fh / 5,
                                      static_cast<int>(fw * 1.4f), static_cast<int>(fh * 1.4f));
                    start_lock(ir1_bgr, head_box, "FACE-LOCK");
                }
                trk_cnt++;
            }

            auto t_trk1 = std::chrono::steady_clock::now();
            double trk_ms = std::chrono::duration<double, std::milli>(t_trk1 - t_trk0).count();
            avg_trk_ms = (avg_trk_ms == 0.0) ? trk_ms : (0.85 * avg_trk_ms + 0.15 * trk_ms);

            // Compute depth-gated 3D position
            if (tracking && have_depth) {
                float z = 0.0f;
                if (gated_box_depth(depth_z16, depth_scale, track_box, z_lock, 0.45f, z)) {
                    z_lock = (z_lock < 0.0f) ? z : (0.75f * z_lock + 0.25f * z);
                    float px[2] = {
                        track_box.x + track_box.width * 0.5f,
                        track_box.y + track_box.height * 0.5f
                    };
                    float pt[3] = {0, 0, 0};
                    rs2_deproject_pixel_to_point(pt, &intrin, px, z_lock);
                    tx = pt[0];
                    ty = pt[1];
                    tz = pt[2];
                    has_3d = true;
                } else {
                    has_3d = false;
                }
            }

            auto now = std::chrono::steady_clock::now();
            double dt_stat = std::chrono::duration<double>(now - t_last_stat).count();
            if (dt_stat >= 1.0) {
                fps_depth = depth_cnt / dt_stat;
                fps_ir = ir_cnt / dt_stat;
                fps_trk = trk_cnt / dt_stat;
                depth_cnt = ir_cnt = trk_cnt = 0;
                t_last_stat = now;
            }

            if (!have_depth || !have_ir) continue;

            cv::Mat p_ir = ir1_bgr.clone();
            cv::Mat p_dep = depth_bgr.clone();

            // Draw drag box preview
            if (mouse_sel.dragging) {
                cv::rectangle(p_ir, mouse_sel.p0, mouse_sel.p1, cv::Scalar(0, 255, 255), 2);
            }

            if (tracking) {
                cv::Scalar col = (track_score >= 0.55f) ? cv::Scalar(0, 255, 0)
                                                        : cv::Scalar(0, 180, 255);
                cv::rectangle(p_ir, track_box, col, 3);
                cv::rectangle(p_dep, track_box, col, 3);
                int cx = track_box.x + track_box.width / 2;
                int cy = track_box.y + track_box.height / 2;
                cv::drawMarker(p_dep, cv::Point(cx, cy), col, cv::MARKER_CROSS, 16, 2);

                char lbl[128];
                if (has_3d) {
                    std::snprintf(lbl, sizeof(lbl), "%s %.0f%% | %.2fm (x=%+.2f y=%+.2f)",
                                  track_source.c_str(), track_score * 100.0f, tz, tx, ty);
                } else {
                    std::snprintf(lbl, sizeof(lbl), "%s %.0f%% | no depth",
                                  track_source.c_str(), track_score * 100.0f);
                }
                int ty_txt = std::max(60, track_box.y - 6);
                cv::putText(p_ir, lbl, cv::Point(track_box.x, ty_txt),
                            cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
                cv::putText(p_ir, lbl, cv::Point(track_box.x, ty_txt),
                            cv::FONT_HERSHEY_SIMPLEX, 0.50, col, 1, cv::LINE_AA);
            }

            char cmd_line[180];
            if (tracking && has_3d) {
                float err_z = tz - standoff_m;
                float vx = std::clamp(0.6f * err_z, -1.0f, 1.0f);
                float yaw_deg_s = std::clamp(std::atan2(tx, std::max(0.2f, tz)) * 57.2958f * 1.2f,
                                             -45.0f, 45.0f);
                std::snprintf(cmd_line, sizeof(cmd_line),
                              "SHADOW FOLLOW (%.1fm): Z=%.2fm X=%+.2fm -> vx=%+.2f m/s  yaw=%+.0f deg/s",
                              standoff_m, tz, tx, vx, yaw_deg_s);
                int bx = width / 2, by = height - 24;
                int dx = std::clamp(static_cast<int>(yaw_deg_s * 3.0f), -140, 140);
                cv::line(p_ir, cv::Point(bx, by), cv::Point(bx + dx, by), cv::Scalar(0, 255, 255), 4);
                cv::circle(p_ir, cv::Point(bx, by), 5, cv::Scalar(255, 255, 255), cv::FILLED);
            } else {
                std::snprintf(cmd_line, sizeof(cmd_line),
                              "IDLE: Drag a box on IR to lock ANY target (or wait for Auto-Face)");
            }

            cv::rectangle(p_ir, cv::Point(0, 0), cv::Point(width, 46), cv::Scalar(0, 0, 0), cv::FILLED);
            char h1[180];
            std::snprintf(h1, sizeof(h1), "ACTIVETRACK (DaSiamRPN + YuNet) | %.0f fps | trk %.1f ms | face:%s",
                          fps_ir, avg_trk_ms, auto_face ? "AUTO" : "OFF");
            cv::putText(p_ir, h1, cv::Point(8, 18), cv::FONT_HERSHEY_SIMPLEX, 0.44,
                        cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
            cv::putText(p_ir, cmd_line, cv::Point(8, 38), cv::FONT_HERSHEY_SIMPLEX, 0.42,
                        cv::Scalar(180, 255, 180), 1, cv::LINE_AA);

            cv::rectangle(p_dep, cv::Point(0, 0), cv::Point(width, 46), cv::Scalar(0, 0, 0), cv::FILLED);
            char d1[180], d2[180];
            std::snprintf(d1, sizeof(d1), "DEPTH GATE (+-0.45m) | Drag box | [r] release [f] auto-face [q] quit");
            std::snprintf(d2, sizeof(d2), "State: %s | score=%.0f%% | depth_lock=%.2fm (Shadow mode only)",
                          tracking ? track_source.c_str() : "SEARCHING",
                          tracking ? track_score * 100.0f : 0.0f,
                          z_lock > 0 ? z_lock : 0.0f);
            cv::putText(p_dep, d1, cv::Point(8, 18), cv::FONT_HERSHEY_SIMPLEX, 0.42,
                        cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
            cv::putText(p_dep, d2, cv::Point(8, 38), cv::FONT_HERSHEY_SIMPLEX, 0.42,
                        cv::Scalar(220, 220, 220), 1, cv::LINE_AA);

            cv::Mat canvas;
            cv::hconcat(p_ir, p_dep, canvas);

            double elapsed = std::chrono::duration<double>(now - t_start).count();
            if (!snapshot_path.empty() && !saved_snapshot && elapsed >= 3.0 && tracking) {
                cv::imwrite(snapshot_path, canvas);
                saved_snapshot = true;
                std::printf("Saved snapshot: %s (score=%.2f, trk=%.1f ms)\n",
                            snapshot_path.c_str(), track_score, avg_trk_ms);
                std::fflush(stdout);
            }

            if (check_seconds > 0) {
                if (elapsed >= check_seconds) {
                    std::printf("CHECK DONE: %.1fs | ir=%.1f fps | depth=%.1f fps | trk=%.1f Hz (%.1f ms) | locked=%d (%s score=%.2f) pos=(%+.2f,%+.2f,%.2f)m\n",
                                elapsed, fps_ir, fps_depth, fps_trk, avg_trk_ms,
                                tracking ? 1 : 0, track_source.c_str(), track_score, tx, ty, tz);
                    break;
                }
            } else {
                cv::imshow(win_name, canvas);
                int key = cv::waitKey(1) & 0xFF;
                if (key == 'q' || key == 27) break;
                else if (key == 'r') {
                    tracking = false;
                    track_source = "IDLE";
                    has_3d = false;
                    z_lock = -1.0f;
                } else if (key == 'f') {
                    auto_face = !auto_face;
                } else if (key == 'e') {
                    enable_enhance = !enable_enhance;
                } else if (key == '[') {
                    standoff_m = std::max(0.5f, standoff_m - 0.2f);
                } else if (key == ']') {
                    standoff_m = std::min(5.0f, standoff_m + 0.2f);
                } else if (key == 's') {
                    std::string p = "d430_activetrack_snap.png";
                    cv::imwrite(p, canvas);
                    std::printf("Saved %s\n", p.c_str());
                }
            }
        }

        pipe.stop();
        return 0;
    } catch (const rs2::error& e) {
        std::cerr << "RealSense error: " << e.what() << "\n";
        return 1;
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
}
