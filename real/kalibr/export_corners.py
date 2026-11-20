# Export the AprilGrid corners Kalibr's detector finds in every left-IR frame of a rec_to_kalibr.py folder,
# as ground truth for VIO (ov_vs_target.py):  real/kalibr/kalibr.sh bash -c \
#   'source /catkin_ws/devel/setup.bash; cd /data; python3 export_corners.py <folder>'
# -> <folder>/corners_cam0.csv  t_ns,idx,u,v,X,Y,Z. Grid geometry as in aprilgrid.yaml (6x4, 30 mm tags, 0.3).
import sys, glob, os, cv2, numpy as np
import aslam_cv as acv, aslam_cameras_april as acv_april, kalibr_common as kc
opts = acv_april.AprilgridOptions(); opts.showExtractionVideo = False; opts.minTagsForValidObs = 4
grid = acv_april.GridCalibrationTargetAprilgrid(4, 6, 0.030, 0.3, opts)
cam = kc.AslamCamera('pinhole', [394., 394., 316., 236.], 'radtan', [0., 0., 0., 0.], [640, 480])
det = acv.GridDetector(cam.geometry, grid, acv.GridDetectorOptions())
folder = sys.argv[1]
with open(folder + '/corners_cam0.csv', 'w') as out:
    for f in sorted(glob.glob(folder + '/cam0/*.png')):
        ok, obs = det.findTargetNoTransformation(np.array(cv2.imread(f, 0)))
        if not ok: continue
        t = os.path.basename(f)[:-4]
        idx = obs.getCornersIdx(); uv = obs.getCornersImageFrame(); P = obs.getCornersTargetFrame()
        for i, (u, v), X in zip(idx, uv, P):
            out.write('%s,%d,%.3f,%.3f,%.5f,%.5f,%.5f\n' % (t, i, u, v, X[0], X[1], X[2]))
print('ok')
