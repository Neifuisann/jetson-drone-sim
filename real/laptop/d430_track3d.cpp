// RealSense D430 3D Target Tracker (Follow-Me prototype, shadow-mode HUD only)
//
// Pipeline:
//   1. Runs D430 stereo module at 60 fps with RS2_OPTION_EMITTER_ON_OFF=1:
//      - Laser ON  (30 fps) -> Depth (Z16)
//      - Laser OFF (30 fps) -> Clean Left IR (Y8, no laser dot pattern)
//   2. Background thread runs YOLOv5 ONNX (FP32, 640x640 letterbox) on the
//      enhanced Left IR image via OpenCV DNN so display stays at 30 fps.
//   3. For each detection, takes the median valid depth in the inner 40% of
//      the bounding box and deprojects (u, v, Z) -> 3D (X, Y, Z) in meters
//      using the D430 depth intrinsics (X right, Y down, Z forward).
//   4. Computes shadow-mode follow-me velocity/yaw commands (display only;
//      sends nothing to any flight controller).
//
// Defaults (chosen to match the user's indoor D430 emitter-alternating setup):
//   --width 640 --height 480 --fps 60   (30 fps depth + 30 fps clean IR)
//   --exposure 10000 --gain 120 --laser 60 --gamma 0.50
//   --conf 0.35 --nms 0.45 --standoff 1.8
//
// Keys:
//   q / ESC : quit
//   a       : toggle person-only vs all 80 COCO classes
//   e       : toggle IR gamma + CLAHE enhancement
//   [ / ]   : decrease / increase follow standoff distance (m)
//   s       : save snapshot PNG
//
// Build (Ubuntu 24.04 + ROS 2 Jazzy librealsense2 + OpenCV 4.6):
//   g++ -O3 -std=c++17 real/laptop/d430_track3d.cpp -o d430_track3d \
//       -I/opt/ros/jazzy/include $(pkg-config --cflags --libs opencv4) \
//       -L/opt/ros/jazzy/lib/x86_64-linux-gnu -Wl,-rpath,/opt/ros/jazzy/lib/x86_64-linux-gnu \
//       -lrealsense2 -lpthread

#include <librealsense2/rs.hpp>
#include <librealsense2/rsutil.h>
#include <opencv2/dnn.hpp>
#include <opencv2/opencv.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <iostream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

static const char* COCO_NAMES[80] = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush"
};

struct Detection {
    cv::Rect box;
    int class_id = 0;
    float conf = 0.0f;
    bool has_3d = false;
    float x = 0.0f, y = 0.0f, z = 0.0f;
};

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

// Letterbox image to square (input_size x input_size) for YOLOv5
static cv::Mat letterbox(const cv::Mat& src, int input_size, float& scale, int& pad_x, int& pad_y) {
    int w = src.cols, h = src.rows;
    scale = std::min(static_cast<float>(input_size) / w, static_cast<float>(input_size) / h);
    int nw = static_cast<int>(std::round(w * scale));
    int nh = static_cast<int>(std::round(h * scale));
    pad_x = (input_size - nw) / 2;
    pad_y = (input_size - nh) / 2;

    cv::Mat resized;
    cv::resize(src, resized, cv::Size(nw, nh), 0, 0, cv::INTER_LINEAR);
    cv::Mat out(input_size, input_size, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(out(cv::Rect(pad_x, pad_y, nw, nh)));
    return out;
}

// Median valid depth (meters) in the inner 40% of a bounding box
static bool box_median_depth(const cv::Mat& depth_z16, float depth_scale,
                             const cv::Rect& box, float& z_out) {
    if (depth_z16.empty()) return false;
    int cx = box.x + box.width / 2;
    int cy = box.y + box.height / 2;
    int rw = std::max(4, static_cast<int>(box.width * 0.4f));
    int rh = std::max(4, static_cast<int>(box.height * 0.4f));
    cv::Rect roi(cx - rw / 2, cy - rh / 2, rw, rh);
    roi &= cv::Rect(0, 0, depth_z16.cols, depth_z16.rows);
    if (roi.width <= 0 || roi.height <= 0) return false;

    std::vector<uint16_t> vals;
    vals.reserve(static_cast<size_t>((roi.width / 2 + 1) * (roi.height / 2 + 1)));
    for (int r = roi.y; r < roi.y + roi.height; r += 2) {
        const uint16_t* row = depth_z16.ptr<uint16_t>(r);
        for (int c = roi.x; c < roi.x + roi.width; c += 2) {
            uint16_t d = row[c];
            if (d > 150 && d < 10000) { // 0.15 m .. 10 m
                vals.push_back(d);
            }
        }
    }
    if (vals.size() < 8) return false;
    size_t mid = vals.size() / 2;
    std::nth_element(vals.begin(), vals.begin() + mid, vals.end());
    z_out = vals[mid] * depth_scale;
    return true;
}

static std::vector<Detection> run_yolov5(cv::dnn::Net& net, const cv::Mat& bgr,
                                         int input_size, float conf_thresh, float nms_thresh,
                                         bool person_only) {
    float scale = 1.0f;
    int pad_x = 0, pad_y = 0;
    cv::Mat lb = letterbox(bgr, input_size, scale, pad_x, pad_y);

    cv::Mat blob;
    cv::dnn::blobFromImage(lb, blob, 1.0 / 255.0, cv::Size(input_size, input_size),
                           cv::Scalar(), true, false);
    net.setInput(blob);
    std::vector<cv::Mat> outs;
    net.forward(outs, net.getUnconnectedOutLayersNames());
    if (outs.empty()) return {};

    // YOLOv5 output: [1, 25200, 85]
    cv::Mat out = outs[0];
    int rows = out.size[1];
    int dims = out.size[2];
    const float* data = reinterpret_cast<const float*>(out.data);

    std::vector<cv::Rect> boxes;
    std::vector<float> confs;
    std::vector<int> class_ids;

    for (int i = 0; i < rows; ++i) {
        const float* row = data + i * dims;
        float obj = row[4];
        if (obj < conf_thresh) continue;

        int best_cls = 0;
        float best_score = 0.0f;
        if (person_only) {
            best_cls = 0;
            best_score = row[5];
        } else {
            for (int c = 0; c < 80; ++c) {
                if (row[5 + c] > best_score) {
                    best_score = row[5 + c];
                    best_cls = c;
                }
            }
        }
        float score = obj * best_score;
        if (score < conf_thresh) continue;

        float cx = (row[0] - pad_x) / scale;
        float cy = (row[1] - pad_y) / scale;
        float w = row[2] / scale;
        float h = row[3] / scale;
        int x1 = std::clamp(static_cast<int>(std::round(cx - w * 0.5f)), 0, bgr.cols - 1);
        int y1 = std::clamp(static_cast<int>(std::round(cy - h * 0.5f)), 0, bgr.rows - 1);
        int x2 = std::clamp(static_cast<int>(std::round(cx + w * 0.5f)), 0, bgr.cols - 1);
        int y2 = std::clamp(static_cast<int>(std::round(cy + h * 0.5f)), 0, bgr.rows - 1);
        if (x2 - x1 < 8 || y2 - y1 < 8) continue;

        boxes.emplace_back(x1, y1, x2 - x1, y2 - y1);
        confs.push_back(score);
        class_ids.push_back(best_cls);
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, confs, conf_thresh, nms_thresh, keep);

    std::vector<Detection> dets;
    dets.reserve(keep.size());
    for (int idx : keep) {
        Detection d;
        d.box = boxes[idx];
        d.class_id = class_ids[idx];
        d.conf = confs[idx];
        dets.push_back(d);
    }
    return dets;
}

static std::vector<Detection> run_darknet(cv::dnn::Net& net, const std::vector<std::string>& out_names,
                                          const cv::Mat& bgr, int input_size,
                                          float conf_thresh, float nms_thresh, bool person_only) {
    cv::Mat blob;
    cv::dnn::blobFromImage(bgr, blob, 1.0 / 255.0, cv::Size(input_size, input_size),
                           cv::Scalar(), true, false);
    net.setInput(blob);
    std::vector<cv::Mat> outs;
    net.forward(outs, out_names);

    std::vector<cv::Rect> boxes;
    std::vector<float> confs;
    std::vector<int> class_ids;

    for (const auto& out : outs) {
        for (int i = 0; i < out.rows; ++i) {
            const float* row = out.ptr<float>(i);
            int best_cls = 0;
            float best_score = 0.0f;
            if (person_only) {
                best_cls = 0;
                best_score = row[5];
            } else {
                for (int c = 0; c < 80; ++c) {
                    if (row[5 + c] > best_score) {
                        best_score = row[5 + c];
                        best_cls = c;
                    }
                }
            }
            if (best_score < conf_thresh) continue;

            int cx = static_cast<int>(std::round(row[0] * bgr.cols));
            int cy = static_cast<int>(std::round(row[1] * bgr.rows));
            int w = static_cast<int>(std::round(row[2] * bgr.cols));
            int h = static_cast<int>(std::round(row[3] * bgr.rows));
            int x1 = std::clamp(cx - w / 2, 0, bgr.cols - 1);
            int y1 = std::clamp(cy - h / 2, 0, bgr.rows - 1);
            int x2 = std::clamp(cx + w / 2, 0, bgr.cols - 1);
            int y2 = std::clamp(cy + h / 2, 0, bgr.rows - 1);
            if (x2 - x1 < 8 || y2 - y1 < 8) continue;

            boxes.emplace_back(x1, y1, x2 - x1, y2 - y1);
            confs.push_back(best_score);
            class_ids.push_back(best_cls);
        }
    }

    std::vector<int> keep;
    cv::dnn::NMSBoxes(boxes, confs, conf_thresh, nms_thresh, keep);

    std::vector<Detection> dets;
    dets.reserve(keep.size());
    for (int idx : keep) {
        Detection d;
        d.box = boxes[idx];
        d.class_id = class_ids[idx];
        d.conf = confs[idx];
        dets.push_back(d);
    }
    return dets;
}

int main(int argc, char** argv) {
    std::string model_path;
    std::string cfg_path, weights_path;
    int width = 640, height = 480, raw_fps = 60;
    int input_size = 320;
    int exposure_us = 10000;
    int gain_val = 120;
    int laser_mw = 60;
    double gamma_val = 0.50;
    float conf_thresh = 0.35f;
    float nms_thresh = 0.45f;
    float standoff_m = 1.8f;
    bool person_only = true;
    bool enable_enhance = true;
    int check_seconds = 0;
    std::string snapshot_path;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_path = argv[++i];
        else if (a == "--cfg" && i + 1 < argc) cfg_path = argv[++i];
        else if (a == "--weights" && i + 1 < argc) weights_path = argv[++i];
        else if (a == "--width" && i + 1 < argc) width = std::stoi(argv[++i]);
        else if (a == "--height" && i + 1 < argc) height = std::stoi(argv[++i]);
        else if (a == "--fps" && i + 1 < argc) raw_fps = std::stoi(argv[++i]);
        else if (a == "--size" && i + 1 < argc) input_size = std::stoi(argv[++i]);
        else if (a == "--exposure" && i + 1 < argc) exposure_us = std::stoi(argv[++i]);
        else if (a == "--gain" && i + 1 < argc) gain_val = std::stoi(argv[++i]);
        else if (a == "--laser" && i + 1 < argc) laser_mw = std::stoi(argv[++i]);
        else if (a == "--gamma" && i + 1 < argc) gamma_val = std::stod(argv[++i]);
        else if (a == "--conf" && i + 1 < argc) conf_thresh = std::stof(argv[++i]);
        else if (a == "--standoff" && i + 1 < argc) standoff_m = std::stof(argv[++i]);
        else if (a == "--all") person_only = false;
        else if (a == "--check" && i + 1 < argc) check_seconds = std::stoi(argv[++i]);
        else if (a == "--snapshot" && i + 1 < argc) snapshot_path = argv[++i];
    }

    bool use_darknet = (!cfg_path.empty() && !weights_path.empty());
    if (!use_darknet && model_path.empty()) {
        std::cerr << "Usage: d430_track3d (--cfg <yolo.cfg> --weights <yolo.weights> | --model <yolov5.onnx>) [--size 320] [--all]\n";
        return 1;
    }

    cv::dnn::Net net;
    if (use_darknet) {
        std::printf("Loading Darknet model: %s (%dx%d) ...\n", weights_path.c_str(), input_size, input_size);
        net = cv::dnn::readNetFromDarknet(cfg_path, weights_path);
    } else {
        std::printf("Loading ONNX model: %s (%dx%d) ...\n", model_path.c_str(), input_size, input_size);
        net = cv::dnn::readNetFromONNX(model_path);
    }
    std::fflush(stdout);
    net.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
    net.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    std::vector<std::string> out_names = net.getUnconnectedOutLayersNames();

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

        // fw 5.17 blocks exposure/gain writes while emitter_on_off is on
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

        // Shared state with background detector thread
        std::mutex mtx_in, mtx_out;
        std::condition_variable cv_in;
        cv::Mat shared_ir_bgr;
        bool has_new_ir = false;
        std::vector<Detection> shared_dets;
        double infer_ms = 0.0;
        std::atomic<int> det_frame_cnt{0};
        std::atomic<bool> stop_flag{false};
        std::atomic<bool> person_only_atomic{person_only};
        std::atomic<int> input_size_atomic{input_size};

        std::thread det_thread([&]() {
            while (!stop_flag.load()) {
                cv::Mat frame;
                {
                    std::unique_lock<std::mutex> lk(mtx_in);
                    cv_in.wait_for(lk, std::chrono::milliseconds(50),
                                   [&]() { return has_new_ir || stop_flag.load(); });
                    if (stop_flag.load()) break;
                    if (has_new_ir) {
                        shared_ir_bgr.copyTo(frame);
                        has_new_ir = false;
                    }
                }
                if (frame.empty()) continue;
                int sz = input_size_atomic.load();
                auto t0 = std::chrono::steady_clock::now();
                auto dets = use_darknet
                                ? run_darknet(net, out_names, frame, sz, conf_thresh, nms_thresh,
                                              person_only_atomic.load())
                                : run_yolov5(net, frame, sz, conf_thresh, nms_thresh,
                                             person_only_atomic.load());
                auto t1 = std::chrono::steady_clock::now();
                double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                det_frame_cnt.fetch_add(1);
                {
                    std::lock_guard<std::mutex> lk(mtx_out);
                    shared_dets = std::move(dets);
                    infer_ms = (infer_ms == 0.0) ? ms : (0.8 * infer_ms + 0.2 * ms);
                }
            }
        });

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

        int raw_cnt = 0, depth_cnt = 0, ir_cnt = 0;
        double fps_depth = 0.0, fps_ir = 0.0, fps_det = 0.0;
        int calib_cnt[2] = {0, 0};
        double calib_valid[2] = {0.0, 0.0};
        long long laser_on_val = -1;

        auto t_start = std::chrono::steady_clock::now();
        auto t_last_stat = t_start;
        auto t_last_draw = t_start;
        bool saved_snapshot = false;

        const std::string win_name = "D430 3D Target Tracker (Shadow Follow-Me)";
        if (check_seconds == 0) {
            cv::namedWindow(win_name, cv::WINDOW_NORMAL);
            cv::resizeWindow(win_name, 1280, 520);
        }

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
                        raw_cnt = depth_cnt = ir_cnt = 0;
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
            } else {
                if (ir1) {
                    cv::Mat g1(height, width, CV_8UC1, (void*)ir1.get_data(), cv::Mat::AUTO_STEP);
                    g1.copyTo(ir1_raw);
                    enhance_ir(ir1_raw, ir1_bgr, enable_enhance, gamma_lut, clahe);
                    {
                        std::lock_guard<std::mutex> lk(mtx_in);
                        ir1_bgr.copyTo(shared_ir_bgr);
                        has_new_ir = true;
                    }
                    cv_in.notify_one();
                    have_ir = true;
                    ir_cnt++;
                }
            }

            auto now = std::chrono::steady_clock::now();
            double dt_stat = std::chrono::duration<double>(now - t_last_stat).count();
            if (dt_stat >= 1.0) {
                fps_depth = depth_cnt / dt_stat;
                fps_ir = ir_cnt / dt_stat;
                fps_det = det_frame_cnt.exchange(0) / dt_stat;
                depth_cnt = ir_cnt = 0;
                t_last_stat = now;
            }

            double dt_draw = std::chrono::duration<double>(now - t_last_draw).count();
            if (have_depth && have_ir && dt_draw >= 0.030) {
                t_last_draw = now;

                std::vector<Detection> dets;
                double cur_infer_ms = 0.0;
                {
                    std::lock_guard<std::mutex> lk(mtx_out);
                    dets = shared_dets;
                    cur_infer_ms = infer_ms;
                }

                // Compute 3D (X, Y, Z) for each detection using latest depth frame
                int best_idx = -1;
                float best_z = 1e9f;
                for (size_t i = 0; i < dets.size(); ++i) {
                    float z = 0.0f;
                    if (box_median_depth(depth_z16, depth_scale, dets[i].box, z)) {
                        float pixel[2] = {
                            dets[i].box.x + dets[i].box.width * 0.5f,
                            dets[i].box.y + dets[i].box.height * 0.5f
                        };
                        float pt[3] = {0, 0, 0};
                        rs2_deproject_pixel_to_point(pt, &intrin, pixel, z);
                        dets[i].x = pt[0];
                        dets[i].y = pt[1];
                        dets[i].z = pt[2];
                        dets[i].has_3d = true;
                        if (dets[i].z < best_z) {
                            best_z = dets[i].z;
                            best_idx = static_cast<int>(i);
                        }
                    }
                }

                cv::Mat p_ir = ir1_bgr.clone();
                cv::Mat p_dep = depth_bgr.clone();

                for (size_t i = 0; i < dets.size(); ++i) {
                    const auto& d = dets[i];
                    bool is_primary = (static_cast<int>(i) == best_idx);
                    cv::Scalar color = is_primary ? cv::Scalar(0, 255, 0) : cv::Scalar(255, 200, 0);
                    int thick = is_primary ? 3 : 2;
                    cv::rectangle(p_ir, d.box, color, thick);
                    cv::rectangle(p_dep, d.box, color, thick);

                    int cx = d.box.x + d.box.width / 2;
                    int cy = d.box.y + d.box.height / 2;
                    cv::drawMarker(p_dep, cv::Point(cx, cy), color, cv::MARKER_CROSS, 14, 2);

                    char lbl[128];
                    const char* cname = (d.class_id >= 0 && d.class_id < 80) ? COCO_NAMES[d.class_id] : "obj";
                    if (d.has_3d) {
                        std::snprintf(lbl, sizeof(lbl), "%s %.0f%% | %.2fm (x=%+.2f y=%+.2f)",
                                      cname, d.conf * 100.0f, d.z, d.x, d.y);
                    } else {
                        std::snprintf(lbl, sizeof(lbl), "%s %.0f%% | no depth", cname, d.conf * 100.0f);
                    }
                    int ty = std::max(58, d.box.y - 6);
                    cv::putText(p_ir, lbl, cv::Point(d.box.x, ty),
                                cv::FONT_HERSHEY_SIMPLEX, 0.50, cv::Scalar(0, 0, 0), 3, cv::LINE_AA);
                    cv::putText(p_ir, lbl, cv::Point(d.box.x, ty),
                                cv::FONT_HERSHEY_SIMPLEX, 0.50, color, 1, cv::LINE_AA);
                }

                // Shadow-mode Follow-Me command calculation
                char cmd_line[160];
                if (best_idx >= 0 && dets[best_idx].has_3d) {
                    const auto& t = dets[best_idx];
                    float err_z = t.z - standoff_m; // + = target too far -> move fwd
                    float err_x = t.x;              // + = target to right -> yaw right
                    float vx = std::clamp(0.6f * err_z, -1.0f, 1.0f);
                    float yaw_deg_s = std::clamp(std::atan2(err_x, std::max(0.2f, t.z)) * 57.2958f * 1.2f,
                                                 -45.0f, 45.0f);
                    std::snprintf(cmd_line, sizeof(cmd_line),
                                  "SHADOW FOLLOW (standoff %.1fm): Z=%.2fm X=%+.2fm -> vx=%+.2f m/s  yaw=%+.0f deg/s",
                                  standoff_m, t.z, t.x, vx, yaw_deg_s);

                    // Draw steering indicator on bottom of IR panel
                    int bx = width / 2, by = height - 24;
                    int dx = std::clamp(static_cast<int>(yaw_deg_s * 3.0f), -140, 140);
                    cv::line(p_ir, cv::Point(bx, by), cv::Point(bx + dx, by), cv::Scalar(0, 255, 255), 4);
                    cv::circle(p_ir, cv::Point(bx, by), 5, cv::Scalar(255, 255, 255), cv::FILLED);
                } else {
                    std::snprintf(cmd_line, sizeof(cmd_line),
                                  "SHADOW FOLLOW (standoff %.1fm): NO TARGET -> HOVER (vx=0.00 yaw=0)",
                                  standoff_m);
                }

                // Top headers
                cv::rectangle(p_ir, cv::Point(0, 0), cv::Point(width, 46), cv::Scalar(0, 0, 0), cv::FILLED);
                char h1[160], h2[180];
                std::snprintf(h1, sizeof(h1), "IR + YOLO 3D (%dx%d) | cam %.0f fps | det %.1f Hz (%.0f ms) | %s",
                              input_size_atomic.load(), input_size_atomic.load(),
                              fps_ir, fps_det, cur_infer_ms,
                              person_only_atomic.load() ? "PERSON" : "ALL-80");
                std::snprintf(h2, sizeof(h2), "%s", cmd_line);
                cv::putText(p_ir, h1, cv::Point(8, 18), cv::FONT_HERSHEY_SIMPLEX, 0.44,
                            cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
                cv::putText(p_ir, h2, cv::Point(8, 38), cv::FONT_HERSHEY_SIMPLEX, 0.42,
                            cv::Scalar(180, 255, 180), 1, cv::LINE_AA);

                cv::rectangle(p_dep, cv::Point(0, 0), cv::Point(width, 46), cv::Scalar(0, 0, 0), cv::FILLED);
                char d1[160];
                std::snprintf(d1, sizeof(d1), "DEPTH (%.0f fps) | [a] all/person [1/2/3] 256/320/416 [[/]] dist [q] quit",
                              fps_depth);
                cv::putText(p_dep, d1, cv::Point(8, 18), cv::FONT_HERSHEY_SIMPLEX, 0.40,
                            cv::Scalar(0, 255, 255), 1, cv::LINE_AA);
                char d2[160];
                std::snprintf(d2, sizeof(d2), "Targets: %zu | Shadow mode only (no FC output)", dets.size());
                cv::putText(p_dep, d2, cv::Point(8, 38), cv::FONT_HERSHEY_SIMPLEX, 0.44,
                            cv::Scalar(220, 220, 220), 1, cv::LINE_AA);

                cv::Mat canvas;
                cv::hconcat(p_ir, p_dep, canvas);

                double elapsed = std::chrono::duration<double>(now - t_start).count();
                if (!snapshot_path.empty() && !saved_snapshot && elapsed >= 3.0 && cur_infer_ms > 0.0) {
                    cv::imwrite(snapshot_path, canvas);
                    saved_snapshot = true;
                    std::printf("Saved snapshot: %s (dets=%zu, infer=%.1f ms)\n",
                                snapshot_path.c_str(), dets.size(), cur_infer_ms);
                    std::fflush(stdout);
                }

                if (check_seconds > 0) {
                    if (elapsed >= check_seconds) {
                        std::printf("CHECK DONE: %.1fs | ir=%.1f fps | depth=%.1f fps | det=%.1f Hz (%.1f ms) | dets=%zu\n",
                                    elapsed, fps_ir, fps_depth, fps_det, cur_infer_ms, dets.size());
                        if (best_idx >= 0 && dets[best_idx].has_3d) {
                            const auto& t = dets[best_idx];
                            std::printf("PRIMARY TARGET: %s conf=%.2f pos=(%+.2f, %+.2f, %.2f) m\n",
                                        COCO_NAMES[t.class_id], t.conf, t.x, t.y, t.z);
                        }
                        break;
                    }
                } else {
                    cv::imshow(win_name, canvas);
                    int key = cv::waitKey(1) & 0xFF;
                    if (key == 'q' || key == 27) break;
                    else if (key == 'a') {
                        bool nv = !person_only_atomic.load();
                        person_only_atomic.store(nv);
                    } else if (key == 'e') {
                        enable_enhance = !enable_enhance;
                    } else if (key == '[') {
                        standoff_m = std::max(0.5f, standoff_m - 0.2f);
                    } else if (key == ']') {
                        standoff_m = std::min(5.0f, standoff_m + 0.2f);
                    } else if (key == '1' && use_darknet) {
                        input_size_atomic.store(256);
                    } else if (key == '2' && use_darknet) {
                        input_size_atomic.store(320);
                    } else if (key == '3' && use_darknet) {
                        input_size_atomic.store(416);
                    } else if (key == 's') {
                        std::string p = "d430_track3d_snap.png";
                        cv::imwrite(p, canvas);
                        std::printf("Saved %s\n", p.c_str());
                    }
                }
            }
        }

        stop_flag.store(true);
        cv_in.notify_all();
        if (det_thread.joinable()) det_thread.join();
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
