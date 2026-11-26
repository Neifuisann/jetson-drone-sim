// Headless ORB-SLAM3 driver for bench recordings exported by real/orbslam3/export_euroc.py.
//   orb_run <vocab> <settings.yaml> <euroc dir> <out dir> <si|s> [loc]
// si = stereo-inertial, s = stereo only. loc = ActivateLocalizationMode() before the first frame (the map
// comes from System.LoadAtlasFromFile in the settings). Frames are paced in real time from their stamps,
// so local mapping / loop closing get the same time budget as live. Writes:
//   <out>/frames.txt  t_s state  tx ty tz qx qy qz qw  (camera-to-world of the left camera; state as
//                     Tracking::eTrackingState: 1 not init, 2 OK, 3 recently lost, 4 lost)
// Env (test B, needs the patched image): ORB_KEEP_LOADED_MAP=1 localizes in the loaded map; before each
// frame a tracker that is not OK is set to LOST so that frame is a relocalisation attempt;
// RELOC_EVERY_FRAME=1 forces that on every frame (each frame is relocalised alone, as for keyframes
// sent over wfb-ng at 1-2 Hz). ORB_RELOC_DEBUG=1 makes Tracking print "@R <candidate KFs> <best BoW
// matches> <ok>" per relocalisation attempt (15 BoW matches are needed before PnP is tried at all).
//   <out>/traj.txt    SaveTrajectoryEuRoC after Shutdown (not in loc mode)
// and prints "@F <t> <state>" per frame to stdout so ORB-SLAM3's own messages (VIBA, new map, loop)
// can be placed in time from the log.
#include <System.h>
#include <Tracking.h>
#include <cstdlib>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <thread>
#include <opencv2/imgcodecs.hpp>

using namespace std;

int main(int argc, char **argv) {
    if (argc < 6) { cerr << "usage: orb_run vocab settings euroc_dir out_dir si|s [loc]\n"; return 1; }
    string dir = argv[3], out = argv[4], mode = argv[5];
    bool loc = argc > 6 && string(argv[6]) == "loc";
    bool inertial = mode == "si";
    vector<long long> ts;
    { ifstream f(dir + "/times.txt"); long long t; while (f >> t) ts.push_back(t); }
    vector<long long> it; vector<cv::Point3f> ia, ig;
    {
        ifstream f(dir + "/imu0/data.csv"); string line;
        while (getline(f, line)) {
            if (line.empty() || line[0] == '#') continue;
            long long t; double v[6]; char c;
            stringstream ss(line); ss >> t;
            for (int i = 0; i < 6; i++) ss >> c >> v[i];
            it.push_back(t); ig.emplace_back(v[0], v[1], v[2]); ia.emplace_back(v[3], v[4], v[5]);
        }
    }
    cout << "frames " << ts.size() << " imu " << it.size() << endl;
    ORB_SLAM3::System SLAM(argv[1], argv[2], inertial ? ORB_SLAM3::System::IMU_STEREO : ORB_SLAM3::System::STEREO, false);
    if (loc) SLAM.ActivateLocalizationMode();
    ofstream fo(out + "/frames.txt");
    fo << fixed << setprecision(6);
    size_t k = 0;
    while (k < it.size() && it[k] <= ts[0]) k++;
    auto wall0 = chrono::steady_clock::now();
    for (size_t i = 0; i < ts.size(); i++) {
        string name = to_string(ts[i]) + ".png";
        cv::Mat l = cv::imread(dir + "/cam0/data/" + name, cv::IMREAD_GRAYSCALE);
        cv::Mat r = cv::imread(dir + "/cam1/data/" + name, cv::IMREAD_GRAYSCALE);
        if (l.empty() || r.empty()) { cerr << "missing " << name << endl; continue; }
        vector<ORB_SLAM3::IMU::Point> imu;
        if (inertial) {
            if (i > 0) while (k < it.size() && it[k] <= ts[i]) {
                imu.emplace_back(ia[k].x, ia[k].y, ia[k].z, ig[k].x, ig[k].y, ig[k].z, it[k] * 1e-9); k++;
            }
            else while (k < it.size() && it[k] <= ts[i]) k++;
        }
        auto due = wall0 + chrono::nanoseconds(ts[i] - ts[0]);
        this_thread::sleep_until(due);
        if (loc && getenv("ORB_KEEP_LOADED_MAP")) {
            ORB_SLAM3::Tracking* tr = SLAM.GetTracker();
            if (getenv("RELOC_EVERY_FRAME") || tr->mState != ORB_SLAM3::Tracking::OK)
                tr->mState = ORB_SLAM3::Tracking::LOST;
        }
        Sophus::SE3f Tcw = SLAM.TrackStereo(l, r, ts[i] * 1e-9, imu);
        int st = SLAM.GetTrackingState();
        Sophus::SE3f Twc = Tcw.inverse();
        Eigen::Vector3f p = Twc.translation(); Eigen::Quaternionf q = Twc.unit_quaternion();
        fo << ts[i] * 1e-9 << " " << st << " " << p.x() << " " << p.y() << " " << p.z() << " "
           << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << endl;   // flushed: Shutdown can crash
        cout << "@F " << fixed << setprecision(3) << (ts[i] - ts[0]) * 1e-9 << " " << st << endl;
    }
    SLAM.Shutdown();
    if (!loc) SLAM.SaveTrajectoryEuRoC(out + "/traj.txt");
    return 0;
}
