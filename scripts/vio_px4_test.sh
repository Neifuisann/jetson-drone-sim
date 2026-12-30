#!/usr/bin/env bash
# One-shot PX4 SITL test of VIO / PositionSupervisor fed into EKF2 as external vision (real/jetson/vio_px4.py
# or real/jetson/pos_supervisor.py), the path the Kakute H7 drone uses (docs/vio-px4.md). Starts the sim
# headless (x500_full or --model, indoor room or --world: flow + rangefinder + lidar + D430 IR pair), the
# ROS bridge, the FC IMU for OpenVINS, OpenVINS, optional simulated belly camera (scripts/sim_belly_flow.py),
# the EV bridge/supervisor, flies a pattern in offboard/POSCTL, scores EKF2 + supervisor CSV/JSON metrics
# against ground truth, and stops everything.
#
#   scripts/vio_px4_test.sh [options]
#     --ev vio|supervisor|truth|none  what EKF2 gets as external vision (default vio). supervisor =
#                           real/jetson/pos_supervisor.py (slow absolute correction, lidar > VIO > none);
#                           truth = simulator pose through vio_px4.py; none = flow + rangefinder only
#                           (EKF2_EV_CTRL 0)
#     --profile name        flight script: square (default, offboard_pattern_test.py), or any
#                           supervisor_flight.py profile (faults, hover3m, cruise_alias, posctl_hover,
#                           multizone_excursion, stop_go_accel, corridor_yaw_spin, alt_mode_override)
#     --world name          Gazebo world name (default indoor)
#     --model name          Gazebo drone model name (default x500_full; e.g. x500_full_pitch11 for Mode 5)
#     --vio-cfg DIR         OpenVINS config directory (default $ROOT/sim/openvins_fc; e.g. sim/openvins_fc_pitch11)
#     --belly-sim           start scripts/sim_belly_flow.py and wire --belly-port into pos_supervisor.py
#     --belly-port PORT     UDP port for sim_belly_flow.py <-> pos_supervisor.py (default 14670)
#     --belly-args "..."    extra args for scripts/sim_belly_flow.py (implies --belly-sim)
#     --map-dir DIR         map directory passed to pos_supervisor.py --map-dir (for --lidar-map auto)
#     --fault-args "..."    run scripts/ev_fault_inject.py with these args (/fault/poseimu, /fault/points_, /fault/scan)
#     --flight-args "..."   extra args passed to supervisor_flight.py (--duration, --wind, --gusts, --waypoints, ...)
#     --score-args "..."    extra args passed to supervisor_score.py (e.g. --max-ekf-p95 0.15); fails run if gate fails
#     --plot-dir DIR        output dir for supervisor_plot.py (default diag_plots/cycle_${DIAG_CYCLE:-latest})
#     --no-plot             disable supervisor_plot.py rendering
#     --suite               run all 5 harder stress scenarios (s1..s5) with score gating & plots; exit 0 iff 5/5 PASS
#     --realism-mode M      run one realism scenario or verification preset:
#                           1 | 2 | 3 | 4a | 4b | 5 | 6 | 7 | 8 | r2_faults | r2_check | rth_notag
#     --preset NAME         alias for --realism-mode (e.g. r2_faults, r2_check, rth_notag)
#     --rth-cases CSV       case list for rth_notag preset (default blank)
#     --rth-reps N          repetitions per case for rth_notag preset (default 1)
#     --rth-out DIR         output dir for rth_notag preset (default logs/rth_notag_<ts>)
#     --realism-suite       run all 9 realism scenarios (1, 2, 3, 4a, 4b, 5, 6, 7, 8); exit 0 iff 9/9 PASS
#     --dry-run             print resolved command / configuration and exit 0 (no Gazebo launch)
#     --evp-gate F          EKF2_EVP_GATE (default 5.0; supervisor uses 3.0)
#     --evp-noise F         EKF2_EVP_NOISE (default 0.10; supervisor uses 0.15)
#     --eva-noise F         EKF2_EVA_NOISE (default 0.10; supervisor uses 0.05)
#     --px4-params "K V;.." extra PX4 params applied before ekf2 restart
#     --people "args"       /scan goes through scripts/sim_people.py (false beams repaired); args add walking people, e.g.
#                           "--person '50,0.8;5,0.8|1.0|0'" ("" = repair only)
#     --exec                the flight is flown by real/jetson/offboard_node.py (mission over HTTP, obstacle_px4.py bins),
#                           needs --route; offboard_pattern_test.py --exec only plays the pilot. --exec-args "..." for the node
#                           (reads the obstacle state file as on the drone; touch <log prefix>_depth_off = D430 silent)
#                           (BAT_REQ=" " and --px4-params "SIM_BAT_DRAIN 200;SIM_BAT_MIN_PCT 0": with a battery that runs down)
#     --obstacles           also run real/jetson/obstacle_px4.py --sim (verifies /fmu/in/obstacle_distance)
#     --drone-loop          offboard_node.py and obstacle_px4.py run WITHOUT --sim, so on px4_cdr.LeanLoop and polled topics as on the drone (with
#                           --sim they use rclpy's executor)
#     --no-depth            obstacle_px4.py without the depth camera: the lidar alone looks over the 1.5 m crate at (0, 7) and the drone flies into it
#     --route name|"x,y;.." offboard_pattern_test.py --route (room = 68 m loop around the indoor room)
#     --side m --alt m --speed m/s   square pattern (defaults 3.0, 1.5, 0.7) when no --route
#     --record DIR          ros2 bag of /scan, truth, OpenVINS poses, EKF2 position + attitude, FC IMU (for
#                           real/loopclose/scan_loc.py and replays)
#     --vio-off A-B         stop sending VIO between A and B s after take-off (EV outage; flow carries)
#     --ev-ctrl N           EKF2_EV_CTRL with --ev vio|truth|supervisor (default 5; realism uses 13)
#     --bridge-args "..."   extra vio_px4.py or pos_supervisor.py options
#     --timeout s           flight time limit (default 400)
#     --tag name            label for logs (logs/vio_px4[_tag]_*.log) and the RESULT line
#     --mag-type N          EKF2_MAG_TYPE (default 0 auto; 1 heading only; 6 init only = with --ev-ctrl 13
#                           the heading then comes from VIO). Needs an ekf2 restart, done before arming.
#     --drift "S Y RW"      sim OpenVINS drifts ~0.2 %; make it drift like the real one (scripts/vio_drift.py)
#     --lidar-map FILE      scan_loc.py map path, 'auto', or 'none'
#     --vio-restart T       kill OpenVINS T s after the flight script starts and start a fresh one in the air
#     --init-from-fc        the fresh OpenVINS starts from the FC's state (sim/patches/openvins-init-state.patch)
#     --baro-ctrl 0|1       EKF2_BARO_CTRL (default 1, as on the Kakute)
#
# Environment overrides (100% backward compatible when unset):
#   PX4_BUILD_DIR         PX4 SITL build dir (default $ROOT/PX4-Autopilot/build/px4_sitl_default; e.g. /dev/shm/px4_v118_build)
#   PX4_SRC_DIR           PX4 source tree (passed to sim.sh)
#   ROS2_WS_DIR           ROS 2 workspace for ov_msckf (passed to env.sh)
#   PX4_MSGS_OVERLAY      extra px4_msgs setup.bash overlay (passed to env.sh)
#   INSTALL_DIR           MicroXRCEAgent install root (passed to sim.sh)
#   LOG_DIR               directory for all SITL logs, CSVs, ULogs & map workdirs (default $ROOT/logs;
#                         set e.g. /dev/shm/sitl_logs to write 0 bytes to / SSD)
#   REALISM_MAP_DIR       directory for deterministic realism prior maps (default /dev/shm/realism_maps
#                         when writable, else $LOG_DIR/realism_maps)
#
# Domain / partition defaults: ROS_DOMAIN_ID=11, ROS_LOCALHOST_ONLY=1, GZ_PARTITION=px4_sitl_11,
# UXRCE_PORT=8899 (8888 + 11) so parallel ROS/Gazebo/DDS tracks never collide.
# Last line: RESULT <tag> ev=<ev> flight=PASS|FAIL score_gate=PASS|FAIL <ekf_eval summary>
set -eo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-11}"
export ROS_LOCALHOST_ONLY="${ROS_LOCALHOST_ONLY:-1}"
export GZ_PARTITION="${GZ_PARTITION:-px4_sitl_11}"
export GZ_IP="${GZ_IP:-127.0.0.1}"
export UXRCE_PORT="${UXRCE_PORT:-8899}"
export PX4_UXRCE_DDS_PORT="${PX4_UXRCE_DDS_PORT:-$UXRCE_PORT}"
export PX4_INSTANCE="${PX4_INSTANCE:-0}"
export PX4_UXRCE_DDS_NS="${PX4_UXRCE_DDS_NS-}"

# Preserve external build/overlay/log overrides for child scripts (sim.sh, bridge.sh, vio.sh, env.sh)
export LOG_DIR="${LOG_DIR:-$ROOT/logs}"
if [[ -z "${REALISM_MAP_DIR:-}" ]]; then
	if [[ -d /dev/shm && -w /dev/shm ]]; then
		REALISM_MAP_DIR="/dev/shm/realism_maps"
	else
		REALISM_MAP_DIR="$LOG_DIR/realism_maps"
	fi
fi
export REALISM_MAP_DIR
[[ -n "${PX4_BUILD_DIR:-}" ]] && export PX4_BUILD_DIR
[[ -n "${PX4_SRC_DIR:-}" ]] && export PX4_SRC_DIR
[[ -n "${ROS2_WS_DIR:-}" ]] && export ROS2_WS_DIR
[[ -n "${PX4_MSGS_OVERLAY:-}" ]] && export PX4_MSGS_OVERLAY
[[ -n "${INSTALL_DIR:-}" ]] && export INSTALL_DIR
[[ -n "${PX4_STAGE:-}" ]] && export PX4_STAGE

EV=vio ROUTE="" SIDE=3.0 ALT=1.5 SPEED=0.7 REC="" TAG="" TIMEOUT=400 EV_CTRL=5 BRIDGE_ARGS="" VIO_OFF="" BARO=1 MAGT=0 DRIFT="" LMAP="" VRESTART="" INITFC=0 PROFILE="" FAULT_ARGS="" EVP_GATE=5.0 EVP_NOISE=0.10 EVA_NOISE=0.10 OBSTACLES=0
WORLD=indoor MODEL=x500_full VIO_CFG="$ROOT/sim/openvins_fc" MAP_DIR=""
BELLY_SIM=0 BELLY_PORT="${BELLY_PORT:-14670}" BELLY_ARGS=""
FLIGHT_ARGS="" SCORE_ARGS="" PLOT_DIR="${PLOT_DIR:-$ROOT/diag_plots/cycle_${DIAG_CYCLE:-latest}}" NO_PLOT=0 SUITE=0 PX4_EXTRA_PARAMS=""
REALISM_SUITE=0 REALISM_MODE="" DRY_RUN=0 RTH_CASES="blank" RTH_REPS=1 RTH_OUT=""
DRONE_LOOP=0 NO_DEPTH=0 EXEC=0 EXEC_ARGS="" PEOPLE_ARGS=""
while [[ $# -gt 0 ]]; do
	case "$1" in
		--ev) EV="$2"; shift 2 ;;
		--drone-loop) DRONE_LOOP=1; shift ;;
		--no-depth) NO_DEPTH=1; shift ;;
		--profile) PROFILE="$2"; shift 2 ;;
		--world) WORLD="$2"; shift 2 ;;
		--model) MODEL="$2"; shift 2 ;;
		--vio-cfg) VIO_CFG="$2"; shift 2 ;;
		--belly-sim) BELLY_SIM=1; shift ;;
		--belly-port) BELLY_PORT="$2"; shift 2 ;;
		--belly-args) BELLY_ARGS="$2"; BELLY_SIM=1; shift 2 ;;
		--map-dir) MAP_DIR="$2"; shift 2 ;;
		--fault-args) FAULT_ARGS="$2"; shift 2 ;;
		--flight-args) FLIGHT_ARGS="$2"; shift 2 ;;
		--score-args) SCORE_ARGS="$2"; shift 2 ;;
		--plot-dir) PLOT_DIR="$2"; shift 2 ;;
		--no-plot) NO_PLOT=1; shift ;;
		--suite) SUITE=1; shift ;;
		--realism-suite) REALISM_SUITE=1; shift ;;
		--realism-mode|--preset) REALISM_MODE="$2"; shift 2 ;;
		--rth-cases) RTH_CASES="$2"; shift 2 ;;
		--rth-reps) RTH_REPS="$2"; shift 2 ;;
		--rth-out) RTH_OUT="$2"; shift 2 ;;
		--dry-run) DRY_RUN=1; shift ;;
		--evp-gate) EVP_GATE="$2"; shift 2 ;;
		--evp-noise) EVP_NOISE="$2"; shift 2 ;;
		--eva-noise) EVA_NOISE="$2"; shift 2 ;;
		--px4-params) PX4_EXTRA_PARAMS="$2"; shift 2 ;;
		--obstacles) OBSTACLES=1; shift ;;
		--people) PEOPLE_ARGS="$2"; export SCAN_TOPIC_RAW=1; shift 2 ;;
		--exec) EXEC=1; OBSTACLES=1; shift ;;
		--exec-args) EXEC_ARGS="$2"; shift 2 ;;
		--route) ROUTE="$2"; shift 2 ;;
		--side) SIDE="$2"; shift 2 ;;
		--alt) ALT="$2"; shift 2 ;;
		--speed) SPEED="$2"; shift 2 ;;
		--record) REC="$2"; shift 2 ;;
		--tag) TAG="$2"; shift 2 ;;
		--timeout) TIMEOUT="$2"; shift 2 ;;
		--ev-ctrl) EV_CTRL="$2"; shift 2 ;;
		--bridge-args) BRIDGE_ARGS="$2"; shift 2 ;;
		--vio-off) VIO_OFF="$2"; shift 2 ;;
		--baro-ctrl) BARO="$2"; shift 2 ;;
		--mag-type) MAGT="$2"; shift 2 ;;
		--drift) DRIFT="$2"; shift 2 ;;
		--lidar-map) LMAP="$2"; shift 2 ;;
		--vio-restart) VRESTART="$2"; shift 2 ;;
		--init-from-fc) INITFC=1; shift ;;
		*) sed -n '2,68p' "$0" >&2; exit 1 ;;
	esac
done

ensure_realism_maps() {
	local mdir="$1"
	if [[ "$DRY_RUN" == 1 ]]; then
		return 0
	fi
	if [[ ! -f "$mdir/corridor_alias_map.npz" || ! -f "$mdir/white_floor_map.npz" || ! -d "$mdir/multizone_mode4b" \
		|| "$ROOT/sim/tools/make_realism_maps.py" -nt "$mdir/corridor_alias_map.npz" \
		|| "$ROOT/sim/models/indoor_corridor_alias_room/model.sdf" -nt "$mdir/corridor_alias_map.npz" ]]; then
		echo "[vio_px4_test] generating realism prior maps in $mdir ..."
		python3 "$ROOT/sim/tools/make_realism_maps.py" --out-dir "$mdir"
	fi
}

run_realism_mode() {
	local mode="$1"
	local rmaps="$REALISM_MAP_DIR"
	local m_tag="" m_world="indoor_white_floor" m_model="x500_full" m_viocfg="$ROOT/sim/openvins_fc"
	local m_profile="" m_flight="" m_fault="" m_lmap="" m_mapdir="" m_bridge="" m_vrestart=""
	local m_belly=0 m_belly_args="" m_px4="" m_score="" m_env_flow="1" m_side="" m_speed=""

	case "$mode" in
		1)
			# Mode 1 (log25): MTF-01 wrong-sign high-q aliasing + belly_vel=NaN over white floor
			m_tag="m1_of_alias"
			m_world="indoor_white_floor"
			m_model="x500_full"
			m_profile="cruise_alias"
			m_lmap="none"
			m_bridge="--self-map 0"
			m_belly=1
			m_belly_args="--white-floor-box=1.8,8.8,-3.2,3.2 --noise-px 0.4"
			m_fault='--of-pass-truth --of-alias "20-26.5:0.85:0.0:105,47-53.5:0.95:0.0:110" --of-alias-mode override --of-ramp-s 1.0'
			m_px4="EKF2_OF_N_MIN 0.30;EKF2_OF_N_MAX 0.50;EKF2_OF_GATE 1.5;EKF2_EVV_GATE 3.0"
			m_env_flow="0"
			m_score="--waypoints --max-ekf-p95 0.15 --max-vio-reanchors 0 --max-vxy-rst 0 --max-hdg-rst 0 --max-ekf-step 0.10 --max-mot-step 0.05"
			;;
		2)
			# Mode 2 (log26): POSCTL centred-stick hover_calm + 2 cm lidar jitter (matches log26 Seg 6) + 0.40 m offset relock
			ensure_realism_maps "$rmaps"
			m_tag="m2_hover_calm"
			m_world="indoor_white_floor"
			m_model="x500_full"
			m_profile="posctl_hover"
			m_lmap="$rmaps/white_floor_map.npz"
			m_belly=1
			m_belly_args="--noise-px 0.4"
			m_fault='--lidar-jitter-m 0.020 --lidar-offset-relock "20:0.40:0.0"'
			m_px4="COM_RC_IN_MODE 1;COM_RCL_EXCEPT 4;NAV_RCL_ACT 0;EKF2_OF_N_MIN 0.30;EKF2_OF_N_MAX 0.50;EKF2_OF_GATE 1.5"
			m_env_flow="1"
			m_score="--require-hover-active --min-hover-pct 25 --max-corr-growth 0.15 --max-wrong-sign-pins 0 --max-ekf-p95 0.55 --max-ekf-step 0.10 --max-mot-step 0.05 --max-vxy-rst 0 --max-hdg-rst 0"
			;;
		3)
			# Mode 3 (log26): Periodic-pilaster corridor + 26% dynamic clutter -> 0 locked searches & <=25% ICP CPU
			ensure_realism_maps "$rmaps"
			m_tag="m3_corridor_alias"
			m_world="indoor_corridor_alias"
			m_model="x500_full"
			m_profile="faults"
			m_flight='--duration 75 --pushes "" --yaw-turns "" --waypoints "10:0,3.5;28:0,-3.5;46:0,3.0;62:0,0" --wp-speed 0.5'
			m_lmap="$rmaps/corridor_alias_map.npz"
			m_belly=1
			m_belly_args="--noise-px 0.4"
			m_fault='--lidar-clutter "12-65:0.26"'
			m_px4="EKF2_OF_N_MIN 0.30;EKF2_OF_N_MAX 0.50;EKF2_OF_GATE 1.5"
			m_env_flow="1"
			m_score="--waypoints --max-locked-searches 0 --max-icp-cpu-frac 0.25 --max-ekf-p95 0.20 --max-ekf-step 0.10 --max-mot-step 0.05 --max-vxy-rst 0 --max-hdg-rst 0"
			;;
		4a)
			# Mode 4a (log26): AutoMap cold-start build + frontier extension along 18 m multi-zone excursion
			m_tag="m4a_automap_cold"
			m_world="indoor_multizone"
			m_model="x500_full"
			m_profile="multizone_excursion"
			m_flight="--wp-speed 0.35 --duration 120"
			m_lmap="auto"
			m_mapdir="$LOG_DIR/realism_mode4a_maps"
			if [[ "$DRY_RUN" != 1 ]]; then
				rm -rf "$m_mapdir"
				mkdir -p "$m_mapdir"
			fi
			m_bridge="--self-map 7.0"
			m_belly=1
			m_belly_args="--white-floor-box=-4.0,3.0,-5.4,-2.0 --noise-px 0.4"
			m_px4="EKF2_OF_N_MIN 0.30;EKF2_OF_N_MAX 0.50;EKF2_OF_GATE 1.5"
			m_env_flow="1"
			m_score="--waypoints --min-automap-updates 1 --max-lidar-outage-s 5.0 --max-locked-searches 0 --max-icp-cpu-frac 0.25 --max-ekf-step 0.10 --max-mot-step 0.05 --max-vxy-rst 0 --max-hdg-rst 0"
			;;
		4b)
			# Mode 4b (log26): AutoMap warm-start 5-map rotated/cluttered match + frontier extension
			ensure_realism_maps "$rmaps"
			m_tag="m4b_automap_warm"
			m_world="indoor_multizone"
			m_model="x500_full"
			m_profile="multizone_excursion"
			m_flight="--wp-speed 0.35 --duration 120"
			m_lmap="auto"
			m_mapdir="$LOG_DIR/realism_mode4b_maps"
			if [[ "$DRY_RUN" != 1 ]]; then
				rm -rf "$m_mapdir"
				mkdir -p "$m_mapdir"
				cp "$rmaps"/multizone_mode4b/*.npz "$m_mapdir/"
			fi
			m_belly=1
			m_belly_args="--white-floor-box=-4.0,3.0,-5.4,-2.0 --noise-px 0.4"
			m_px4="EKF2_OF_N_MIN 0.30;EKF2_OF_N_MAX 0.50;EKF2_OF_GATE 1.5"
			m_env_flow="1"
			m_score="--waypoints --require-automap-match --min-automap-updates 1 --max-lidar-outage-s 5.0 --max-locked-searches 0 --max-icp-cpu-frac 0.25 --max-ekf-step 0.10 --max-mot-step 0.05 --max-vxy-rst 0 --max-hdg-rst 0"
			;;
		5)
			# Mode 5 (log26): 11-deg pitched D430 + 6-7 s VIO dips with belly_vel active -> holdover-vel-s 9.0 -> 0 xy_rst & 0 nan_ev_pos_rej
			m_tag="m5_vio_dips_holdover"
			m_world="indoor_white_floor"
			m_model="x500_full_pitch11"
			m_viocfg="$ROOT/sim/openvins_fc_pitch11"
			m_profile="faults"
			m_flight='--duration 75 --pushes "" --yaw-turns "" --waypoints "10:0,1.2;30:0,-1.2;50:0,0" --wp-speed 0.4'
			m_lmap="none"
			m_bridge="--self-map 0"
			m_belly=1
			m_belly_args="--white-floor-box=1.8,8.8,-3.2,3.2 --noise-px 0.4"
			m_fault='--points-drop "16-22,38-45"'
			m_px4="EKF2_OF_N_MIN 0.30;EKF2_OF_N_MAX 0.50;EKF2_OF_GATE 1.5"
			m_env_flow="1"
			m_score="--waypoints --max-xy-rst 0 --max-xy-rst-inflight 0 --max-nan-ev-pos-rej 0 --max-vxy-rst 0 --max-hdg-rst 0 --max-ekf-step 0.10 --max-mot-step 0.05"
			;;
		6)
			# Mode 6 (log26): Stop-and-go 2.0-2.2 m/s^2 accelerations + 160+-30 ms VIO delay -> OpenVINS EV_vel tilt-lag compensation
			m_tag="m6_ev_vel_lag"
			m_world="indoor_white_floor"
			m_model="x500_full"
			m_profile="stop_go_accel"
			m_lmap="none"
			m_bridge="--self-map 0 --belly-port 0"
			m_belly=0
			m_fault="--vio-delay-ms 160 --vio-delay-jitter-ms 30"
			m_px4="EKF2_OF_N_MIN 0.30;EKF2_OF_N_MAX 0.50;EKF2_OF_GATE 1.5;EKF2_EVV_GATE 3.0"
			m_env_flow="1"
			m_score="--waypoints --max-ev-vel-rmse 0.18 --max-ev-vel-lag-ms 120 --max-vxy-rst 0 --max-hdg-rst 0 --max-ekf-step 0.10 --max-mot-step 0.05"
			;;
		7)
			# Mode 7 (Flight #7 log27): Smooth parallel-wall rank=2 corridor +353 deg yaw spin,
			# corridor-slide snowball test (L27-1/L27-2), 26% yaw-turn belly blinks, & takeoff rear bystander (L27-3)
			ensure_realism_maps "$rmaps"
			m_tag="m7_corridor_yaw_spin"
			m_world="indoor_corridor_alias"
			m_model="x500_full"
			m_profile="corridor_yaw_spin"
			m_flight="--spin-e 16.0"
			m_lmap="$rmaps/corridor_alias_map.npz"
			m_belly=1
			m_belly_args="--noise-px 0.4 --rate-jitter-ms 15 --yaw-blink-prob 0.26 --yaw-rate-thresh 0.25"
			m_fault='--bystander-walk "2-6:2.06:8.01:180:20"'
			m_px4="EKF2_OF_N_MIN 0.30;EKF2_OF_N_MAX 0.50;EKF2_OF_GATE 1.5"
			m_env_flow="1"
			m_score="--waypoints --max-corr-m 0.60 --max-yaw-spin-drift 0.30 --min-rank2-u-perp-pct 95.0 --min-rank2-scans 10 --max-locked-searches 0 --max-icp-cpu-frac 0.25 --max-vxy-rst 0 --max-hdg-rst 0 --max-ekf-step 0.10 --max-mot-step 0.05"
			;;
		8)
			# Mode 8 (log26/log27 SA down): Mid-flight 5.6 s ALTCTL (nav_state=1) override + clean return to POSCTL
			ensure_realism_maps "$rmaps"
			m_tag="m8_alt_mode_override"
			m_world="indoor_white_floor"
			m_model="x500_full"
			m_profile="alt_mode_override"
			m_flight='--alt-override-window "18.0-23.6"'
			m_lmap="$rmaps/white_floor_map.npz"
			m_belly=1
			m_belly_args="--noise-px 0.4"
			m_px4="COM_RC_IN_MODE 1;COM_RCL_EXCEPT 4;NAV_RCL_ACT 0;COM_FLTMODE2 1;EKF2_OF_N_MIN 0.30;EKF2_OF_N_MAX 0.50;EKF2_OF_GATE 1.5"
			m_env_flow="1"
			m_score="--require-alt-mode-override --min-alt-mode-s 3.0 --max-alt-mode-rst 0 --max-xy-rst 0 --max-vxy-rst 0 --max-hdg-rst 0 --max-ekf-step 0.10 --max-mot-step 0.05"
			;;
		r2_faults)
			# Teamwork pre-flight audit preset (docs/journal/2026-12_kakute-h7-px4.md): faults + pushes + 360 yaw + corridor + VIO restart
			m_tag="r2_faults"
			if [[ -f "$ROOT/data_bench/sim_lidar/map1_slam.npz" ]]; then
				m_world="indoor"
				m_lmap="$ROOT/data_bench/sim_lidar/map1_slam.npz"
			else
				ensure_realism_maps "$rmaps"
				m_world="indoor_white_floor"
				m_lmap="$rmaps/white_floor_map.npz"
			fi
			m_model="x500_full"
			m_profile="faults"
			m_vrestart="62"
			m_fault='--drift "0.03 2.0 0.06" --vio-jumps "22:0.8:0,58:1.2:90,71:1.5:180" --vio-drop "85-92" --lidar-drop "10-18,88-94" --corridor "65-77"'
			m_px4="EKF2_OF_N_MIN 0.30;EKF2_OF_N_MAX 0.50;EKF2_OF_GATE 1.5"
			m_env_flow="1"
			m_score="--max-ekf-p95 0.15 --max-ekf-step 0.10 --max-mot-step 0.05 --max-vxy-rst 0 --max-hdg-rst 0 --max-locked-searches 0 --max-icp-cpu-frac 0.25"
			;;
		r2_check)
			# Teamwork pre-flight audit preset: 3.0 m square check (0.7 m/s at 1.5 m)
			m_tag="r2_check"
			if [[ -f "$ROOT/data_bench/sim_lidar/map1_slam.npz" ]]; then
				m_world="indoor"
				m_lmap="$ROOT/data_bench/sim_lidar/map1_slam.npz"
			else
				ensure_realism_maps "$rmaps"
				m_world="indoor_white_floor"
				m_lmap="$rmaps/white_floor_map.npz"
			fi
			m_model="x500_full"
			m_profile="square"
			m_side="3.0"
			m_speed="0.7"
			m_px4="EKF2_OF_N_MIN 0.30;EKF2_OF_N_MAX 0.50;EKF2_OF_GATE 1.5"
			m_env_flow="1"
			m_score="--waypoints --max-ekf-p95 0.15 --max-ekf-step 0.10 --max-mot-step 0.05 --max-vxy-rst 0 --max-hdg-rst 0 --max-xy-rst 0"
			;;
		rth_notag)
			# No-AprilTag RTH SITL verification preset (delegates cleanly to scripts/rth_batch.sh on PX4_BUILD_DIR)
			local rth_build="${PX4_BUILD_DIR:-${PX4_V118_BUILD:-/dev/shm/px4_sitl_build}}"
			local rth_out="${RTH_OUT:-$LOG_DIR/rth_notag_$(date +%Y%m%d_%H%M%S)}"
			local rth_cmd=(bash "$ROOT/scripts/rth_batch.sh" "$rth_out" 1 "$RTH_CASES" "$RTH_REPS")
			if [[ "$DRY_RUN" == 1 ]]; then
				echo "REALISM_MODE_CMD mode=rth_notag tag=${TAG:-rth_notag} px4_v118_build=$rth_build cases=$RTH_CASES reps=$RTH_REPS"
				printf '  %q' "${rth_cmd[@]}"
				echo
				echo "DRY_RUN tag=${TAG:-rth_notag} ev=rth_batch model=rth_quad world=rth_${RTH_CASES} vio_cfg=none profile=rth_notag belly_sim=0 belly_port=0 lmap=none map_dir=none px4_build=$rth_build"
				return 0
			fi
			PX4_V118_BUILD="$rth_build" "${rth_cmd[@]}"
			return $?
			;;
		*)
			echo "Unknown --realism-mode '$mode' (expected 1|2|3|4a|4b|5|6|7|8|r2_faults|r2_check|rth_notag)" >&2
			return 2
			;;
	esac

	[[ -n "$TAG" ]] && m_tag="$TAG"
	[[ -n "$BRIDGE_ARGS" ]] && m_bridge="${m_bridge:+$m_bridge }$BRIDGE_ARGS"
	[[ -n "$PX4_EXTRA_PARAMS" ]] && m_px4="${m_px4:+$m_px4;}$PX4_EXTRA_PARAMS"
	[[ -n "$SCORE_ARGS" ]] && m_score="$SCORE_ARGS"

	local cmd=(bash "$0"
		--ev supervisor --ev-ctrl 13 --mag-type 6 --evp-gate 3.0 --evp-noise 0.15 --eva-noise 0.05
		--obstacles --init-from-fc
		--world "$m_world" --model "$m_model" --vio-cfg "$m_viocfg"
		--profile "$m_profile" --tag "$m_tag"
		--score-args "$m_score" --plot-dir "$PLOT_DIR" --timeout "$TIMEOUT")
	[[ -n "$m_side" ]] && cmd+=(--side "$m_side")
	[[ -n "$m_speed" ]] && cmd+=(--speed "$m_speed")
	[[ -n "$m_vrestart" ]] && cmd+=(--vio-restart "$m_vrestart")
	[[ -n "$m_lmap" ]] && cmd+=(--lidar-map "$m_lmap")
	[[ -n "$m_mapdir" ]] && cmd+=(--map-dir "$m_mapdir")
	[[ -n "$m_flight" ]] && cmd+=(--flight-args "$m_flight")
	[[ -n "$m_fault" ]] && cmd+=(--fault-args "$m_fault")
	[[ -n "$m_bridge" ]] && cmd+=(--bridge-args "$m_bridge")
	[[ -n "$m_px4" ]] && cmd+=(--px4-params "$m_px4")
	if [[ "$m_belly" == 1 ]]; then
		cmd+=(--belly-sim --belly-port "$BELLY_PORT")
		[[ -n "$m_belly_args" ]] && cmd+=(--belly-args "$m_belly_args")
	fi
	[[ "$NO_PLOT" == 1 ]] && cmd+=(--no-plot)
	[[ "$DRY_RUN" == 1 ]] && cmd+=(--dry-run)

	if [[ "$DRY_RUN" == 1 ]]; then
		echo "REALISM_MODE_CMD mode=$mode tag=$m_tag sim_gz_en_flow=$m_env_flow"
		printf '  %q' "${cmd[@]}"
		echo
		PX4_PARAM_SIM_GZ_EN_FLOW="$m_env_flow" "${cmd[@]}"
		return $?
	fi
	PX4_PARAM_SIM_GZ_EN_FLOW="$m_env_flow" "${cmd[@]}"
}

if [[ "$REALISM_SUITE" == 1 ]]; then
	REALISM_MODES=(1 2 3 4a 4b 5 6 7 8)
	if [[ "$DRY_RUN" != 1 ]]; then
		mkdir -p "$LOG_DIR"
		[[ "$NO_PLOT" != 1 ]] && mkdir -p "$PLOT_DIR"
	fi
	PASS_CNT=0
	SUMMARY_LINES=()
	for rmode in "${REALISM_MODES[@]}"; do
		echo "================================================================"
		echo "[vio_px4_test --realism-suite] Running realism mode $rmode ..."
		RC=0
		TAG="" run_realism_mode "$rmode" || RC=$?
		case "$rmode" in
			1)  R_TAG="m1_of_alias" ;;
			2)  R_TAG="m2_hover_calm" ;;
			3)  R_TAG="m3_corridor_alias" ;;
			4a) R_TAG="m4a_automap_cold" ;;
			4b) R_TAG="m4b_automap_warm" ;;
			5)  R_TAG="m5_vio_dips_holdover" ;;
			6)  R_TAG="m6_ev_vel_lag" ;;
			7)  R_TAG="m7_corridor_yaw_spin" ;;
			8)  R_TAG="m8_alt_mode_override" ;;
		esac
		R_STATUS="FAIL"
		[[ "$RC" -eq 0 ]] && R_STATUS="PASS" && PASS_CNT=$((PASS_CNT + 1))
		ULG="$LOG_DIR/vio_px4_${R_TAG}.ulg"
		if [[ "$DRY_RUN" == 1 ]]; then
			SUMMARY_LINES+=("$(printf '%-4s %-22s DRY_RUN' "$rmode" "$R_TAG")")
		elif [[ -f "$ULG" ]]; then
			JSON_METRICS="$(python3 "$ROOT/scripts/supervisor_score.py" "$ULG" --sup-dir "$LOG_DIR/vio_px4_${R_TAG}_sup" --json 2>/dev/null | tail -1 || true)"
			SUMMARY_LINES+=("$(printf '%-4s %-22s %-4s %s' "$rmode" "$R_TAG" "$R_STATUS" "$JSON_METRICS")")
		else
			SUMMARY_LINES+=("$(printf '%-4s %-22s %-4s (no ulog)' "$rmode" "$R_TAG" "$R_STATUS")")
		fi
	done
	echo "================ REALISM SUITE SUMMARY ($PASS_CNT/${#REALISM_MODES[@]} PASS) ================"
	for ln in "${SUMMARY_LINES[@]}"; do
		echo "$ln"
	done
	echo "REALISM_SUITE_RESULT ${PASS_CNT}/${#REALISM_MODES[@]} PASS"
	[[ "$PASS_CNT" -eq "${#REALISM_MODES[@]}" ]] && exit 0 || exit 1
fi

if [[ -n "$REALISM_MODE" ]]; then
	run_realism_mode "$REALISM_MODE"
	exit $?
fi

if [[ "$SUITE" == 1 ]]; then
	SUITE_MAP="${LMAP:-$ROOT/data_bench/sim_lidar/map1_slam.npz}"
	SUITE_SCORE="${SCORE_ARGS:---max-ekf-p95 0.15 --max-ekf-step 0.10 --max-mot-step 0.05 --max-vxy-rst 0 --max-hdg-rst 0}"
	SCORE_ARR=()
	[[ -n "$SUITE_SCORE" ]] && eval "SCORE_ARR=($SUITE_SCORE)"
	if [[ "$DRY_RUN" != 1 ]]; then
		mkdir -p "$LOG_DIR"
		[[ "$NO_PLOT" != 1 ]] && mkdir -p "$PLOT_DIR"
	fi
	SCENARIOS=(
		"s1_long_blackout|--duration 130|--drift \"0.03 2.0 0.06\" --vio-drop \"15-40,70-92\" --drop-points --points-drop \"48-63\" --lidar-drop \"20-35\"|85"
		"s2_yaw_slips|--duration 120 --pushes \"45:0.8:2.5:90\" --yaw-turns \"20-32:360,70-82:-360\"|--drift \"0.04 15.0 0.08\" --vio-yaw-jumps \"18:20,40:-35,68:45\" --vio-yaw-ramps \"50-60:2.5,85-95:-3.0\" --vio-jumps \"28:1.0:45,65:1.5:180\" --lidar-drop \"15-35,52-66,84-96\"|"
		"s3_world_corridor|--duration 120 --pushes \"45:0.8:2.5:90,55:0.8:2.5:0\" --yaw-turns \"25-37:360,65-71:180,71-78:-180\"|--drift \"0.03 5.0 0.06\" --corridor \"20-80\" --corridor-mode world-room --corridor-narrow \"85-98:2.0:30\" --vio-jumps \"48:1.2:0,72:1.0:90\"|"
		"s4_wind_gusts|--duration 125 --pushes \"\" --wind \"15-45:1.5:45,50-62:1.2:90\" --gusts \"68-100:0.9-2.2:1.5\" --yaw-turns \"50-62:360\"|--drift \"0.03 3.0 0.06\" --vio-drop \"25-42\" --drop-points --lidar-drop \"75-85\"|"
		"s5_combined_chaos|--duration 140 --pushes \"\" --waypoints \"12:2.5,0;25:2.5,2.5;38:0,2.5;50:0,0;75:2.0,-1.5;95:0,0\" --wind \"15-50:1.4:45,50-67:1.3:90\" --gusts \"68-110:1.3-2.0:2.0\" --yaw-turns \"55-67:360\"|--drift \"0.03 8.0 0.07\" --vio-drop \"15-35\" --drop-points --vio-yaw-jumps \"50:25\" --vio-yaw-ramps \"65-75:2.0\" --vio-jumps \"45:1.0:0,82:1.5:120\" --corridor \"52-80\" --corridor-mode world-room --lidar-drop \"28-36,88-96\"|25"
	)
	PASS_CNT=0
	SUMMARY_LINES=()
	for entry in "${SCENARIOS[@]}"; do
		IFS='|' read -r S_TAG S_FLIGHT S_FAULT S_VRESTART <<< "$entry"
		echo "================================================================"
		echo "[vio_px4_test --suite] Running $S_TAG ..."
		CMD=(bash "$0" --ev supervisor --ev-ctrl 9 --mag-type 6 --evp-gate 3.0 --evp-noise 0.15 --eva-noise 0.05
			--lidar-map "$SUITE_MAP" --obstacles --init-from-fc --world "$WORLD" --model "$MODEL" --vio-cfg "$VIO_CFG" --profile faults
			--tag "$S_TAG" --flight-args "$S_FLIGHT" --fault-args "$S_FAULT"
			--score-args "$SUITE_SCORE" --plot-dir "$PLOT_DIR")
		[[ "$NO_PLOT" == 1 ]] && CMD+=(--no-plot)
		[[ "$DRY_RUN" == 1 ]] && CMD+=(--dry-run)
		[[ -n "$S_VRESTART" ]] && CMD+=(--vio-restart "$S_VRESTART")
		[[ -n "$BRIDGE_ARGS" ]] && CMD+=(--bridge-args "$BRIDGE_ARGS")
		[[ -n "$PX4_EXTRA_PARAMS" ]] && CMD+=(--px4-params "$PX4_EXTRA_PARAMS")
		RC=0
		"${CMD[@]}" || RC=$?
		ULG="$LOG_DIR/vio_px4_${S_TAG}.ulg"
		S_STATUS="FAIL"
		[[ "$RC" -eq 0 ]] && S_STATUS="PASS" && PASS_CNT=$((PASS_CNT + 1))
		if [[ "$DRY_RUN" == 1 ]]; then
			SUMMARY_LINES+=("$(printf '%-20s DRY_RUN' "$S_TAG")")
		elif [[ -f "$ULG" ]]; then
			S_SCORE_ARR=("${SCORE_ARR[@]}")
			[[ "$S_FLIGHT" == *--waypoints* && "$SUITE_SCORE" != *--waypoints* ]] && S_SCORE_ARR+=(--waypoints)
			JSON_METRICS="$(python3 "$ROOT/scripts/supervisor_score.py" "$ULG" --sup-dir "$LOG_DIR/vio_px4_${S_TAG}_sup" "${S_SCORE_ARR[@]}" --json 2>/dev/null | tail -1 || true)"
			SUMMARY_LINES+=("$(printf '%-20s %-4s %s' "$S_TAG" "$S_STATUS" "$JSON_METRICS")")
		else
			SUMMARY_LINES+=("$(printf '%-20s %-4s (no ulog)' "$S_TAG" "$S_STATUS")")
		fi
	done
	echo "================ SUITE SUMMARY ($PASS_CNT/5 PASS) ================"
	for ln in "${SUMMARY_LINES[@]}"; do
		echo "$ln"
	done
	echo "SUITE_RESULT ${PASS_CNT}/5 PASS"
	[[ "$PASS_CNT" -eq 5 ]] && exit 0 || exit 1
fi

case "$EV" in vio|supervisor|truth|none) ;; *) echo "--ev vio|supervisor|truth|none" >&2; exit 1 ;; esac

DEFAULT_PX4_BUILD="$ROOT/PX4-Autopilot/build/px4_sitl_default"
PX4_BUILD="${PX4_BUILD_DIR:-$DEFAULT_PX4_BUILD}"
PX4_BIN="$PX4_BUILD/bin"
PARAM="$PX4_BIN/px4-param"

L="$LOG_DIR"
P="$L/vio_px4${TAG:+_$TAG}"

if [[ "$DRY_RUN" == 1 ]]; then
	echo "DRY_RUN tag=${TAG:-default} ev=$EV model=$MODEL world=$WORLD vio_cfg=$VIO_CFG profile=${PROFILE:-square} belly_sim=$BELLY_SIM belly_port=$BELLY_PORT lmap=${LMAP:-none} map_dir=${MAP_DIR:-none} log_dir=$L px4_build=$PX4_BUILD"
	echo "  flight_args=$FLIGHT_ARGS"
	echo "  fault_args=$FAULT_ARGS"
	echo "  belly_args=$BELLY_ARGS"
	echo "  bridge_args=$BRIDGE_ARGS"
	echo "  px4_extra_params=$PX4_EXTRA_PARAMS"
	echo "  score_args=$SCORE_ARGS"
	exit 0
fi

mkdir -p "$L"

PIDS=()
cleanup() {
	if [[ -s "${P}_vio2.pid" ]]; then
		local v2pid
		v2pid="$(cat "${P}_vio2.pid" 2>/dev/null || true)"
		[[ -n "$v2pid" ]] && PIDS+=("$v2pid")
	fi
	for p in "${PIDS[@]}"; do kill -INT -- "-$p" 2>/dev/null || true; done
	timeout 5 "$PX4_BIN/px4-shutdown" --instance "$PX4_INSTANCE" >/dev/null 2>&1 || true
	sleep 2
	for p in "${PIDS[@]}"; do kill -- "-$p" 2>/dev/null || true; done
	sleep 1
	for p in "${PIDS[@]}"; do kill -9 -- "-$p" 2>/dev/null || true; done
	local pid
	for pid in $(pgrep -f "[g]z sim|$PX4_BIN/[p]x4" || true); do
		if tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -qx "GZ_PARTITION=$GZ_PARTITION"; then
			kill -9 "$pid" 2>/dev/null || true
		fi
	done
	rm -f "${P}_vio2.pid"
}
trap cleanup EXIT

setsid bash -c "sleep infinity | '$ROOT/scripts/sim.sh' '$MODEL' --world '$WORLD' --no-gcs --headless" > "${P}_sim.log" 2>&1 &
PIDS+=($!)
echo "[vio_px4_test${TAG:+ $TAG}] waiting for PX4 (model=$MODEL, world=$WORLD, build=$PX4_BUILD, ROS_DOMAIN_ID=$ROS_DOMAIN_ID, GZ_PARTITION=$GZ_PARTITION, UXRCE_PORT=$UXRCE_PORT)..."
if [[ "${PX4_PARAM_SIM_GZ_EN_FLOW:-1}" == "0" ]]; then
	# With SIM_GPS_USED=0 (airframe 4050) and SIM_GZ_EN_FLOW=0 (Mode 1), PX4 has no horizontal
	# sensor until ev_fault_inject.py (--of-pass-truth) and pos_supervisor.py start below, so
	# Commander will not print "Ready for takeoff" yet; wait for boot + sim.sh param loop.
	for _ in $(seq 120); do
		if grep -q "Startup script returned successfully" "${P}_sim.log" 2>/dev/null \
			&& grep -q "\[sim\] baro drift:" "${P}_sim.log" 2>/dev/null; then
			break
		fi
		sleep 3
	done
	(grep -q "Startup script returned successfully" "${P}_sim.log" 2>/dev/null \
		&& grep -q "\[sim\] baro drift:" "${P}_sim.log" 2>/dev/null) \
		|| { echo "[vio_px4_test] sim did not come up (SIM_GZ_EN_FLOW=0), see ${P}_sim.log" >&2; exit 1; }
else
	for _ in $(seq 120); do grep -q "Ready for takeoff" "${P}_sim.log" 2>/dev/null && break; sleep 3; done
	grep -q "Ready for takeoff" "${P}_sim.log" || { echo "[vio_px4_test] sim did not come up, see ${P}_sim.log" >&2; exit 1; }
fi

if [[ "$PX4_BUILD" != "$DEFAULT_PX4_BUILD" || "${PX4_STAGE:-0}" == 1 ]]; then
	ULOG_ROOT="/dev/shm/px4_sitl_stage_${GZ_PARTITION}/rootfs"
else
	ULOG_ROOT="$PX4_BUILD/rootfs"
fi
if [[ "$PX4_INSTANCE" == 0 ]]; then
	ULOG_DIR="$ULOG_ROOT/log"
else
	ULOG_DIR="$ULOG_ROOT/$PX4_INSTANCE/log"
fi
PREV_ULOG="$(find "$ULOG_DIR" -name '*.ulg' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
if [[ "$EV" == none ]]; then CTRL=0; else CTRL=$EV_CTRL; fi
if [[ "$MAGT" == 6 ]]; then
	for kv in "SENS_MAG_AUTOCAL 0" "CAL_MAG0_XOFF 0.0" "CAL_MAG0_YOFF 0.0" "CAL_MAG0_ZOFF 0.0" "EKF2_MAG_DECL -2.57"; do
		set -- $kv
		timeout 10 "$PARAM" --instance "$PX4_INSTANCE" set "$1" "$2" > /dev/null
	done
else
	for kv in "SENS_MAG_AUTOCAL 1" "EKF2_MAG_DECL 0.0"; do
		set -- $kv
		timeout 10 "$PARAM" --instance "$PX4_INSTANCE" set "$1" "$2" > /dev/null
	done
fi
for kv in "EKF2_EV_CTRL $CTRL" "EKF2_EV_QMIN 50" "EKF2_EV_DELAY 0" "EKF2_EV_NOISE_MD 0" "EKF2_EVP_GATE $EVP_GATE" "EKF2_EVP_NOISE $EVP_NOISE" "EKF2_EVA_NOISE $EVA_NOISE" "EKF2_BARO_CTRL $BARO" "EKF2_MAG_TYPE $MAGT" "EKF2_OF_CTRL 1" "EKF2_OF_N_MIN 0.10" "EKF2_OF_N_MAX 0.22" "EKF2_OF_GATE 3.0" "EKF2_OF_QMIN 25" "SDLOG_PROFILE 139"; do
	set -- $kv
	timeout 10 "$PARAM" --instance "$PX4_INSTANCE" set "$1" "$2" > /dev/null
done
if [[ -n "$PX4_EXTRA_PARAMS" ]]; then
	IFS=';' read -ra _EP_ARR <<< "$PX4_EXTRA_PARAMS"
	for kv in "${_EP_ARR[@]}"; do
		[[ -z "${kv// /}" ]] && continue
		set -- $kv
		timeout 10 "$PARAM" --instance "$PX4_INSTANCE" set "$1" "$2" > /dev/null
	done
fi
# EKF2_MAG_TYPE is read at start: restart ekf2 so this run uses it, then let it align again.
# Also restart logger so SDLOG_PROFILE 139 (full-rate actuator_motors) takes effect in a fresh ULog.
timeout 15 "$PX4_BIN/px4-logger" --instance "$PX4_INSTANCE" stop > /dev/null 2>&1 || true
timeout 10 "$PX4_BIN/px4-ekf2" --instance "$PX4_INSTANCE" stop > /dev/null 2>&1 || true
sleep 1
timeout 10 "$PX4_BIN/px4-ekf2" --instance "$PX4_INSTANCE" start > /dev/null 2>&1 || true
timeout 15 "$PX4_BIN/px4-logger" --instance "$PX4_INSTANCE" start -b 1000 -t -f > /dev/null 2>&1 || true
sleep 8
echo "[vio_px4_test] EV $EV, EKF2_EV_CTRL $CTRL, GATE $EVP_GATE, NOISE $EVP_NOISE, BARO $BARO, MAG_TYPE $MAGT"

setsid "$ROOT/scripts/bridge.sh" "$WORLD" --model "$MODEL" > "${P}_bridge.log" 2>&1 &
PIDS+=($!)
if [[ "${SCAN_TOPIC_RAW:-0}" == 1 ]]; then
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/scripts/sim_people.py' --log '${P}_people.csv' $PEOPLE_ARGS" > "${P}_people.log" 2>&1 &
	PIDS+=($!)
fi
sleep 4
setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 '$ROOT/scripts/px4_imu_to_ros.py' --source filtered --offset-from-clock --ros-args -p use_sim_time:=true" > "${P}_imu.log" 2>&1 &
PIDS+=($!)
VIO_EXTRA=()
[[ "$INITFC" == 1 ]] && VIO_EXTRA=(-p topic_init_state:=/ov_msckf/init_state)
setsid "$ROOT/scripts/vio.sh" "$VIO_CFG" "${VIO_EXTRA[@]}" > "${P}_vio.log" 2>&1 &
PIDS+=($!)
VIOPID=$!
echo "[vio_px4_test${TAG:+ $TAG}] waiting for OpenVINS to initialise (cfg=$VIO_CFG)..."
for _ in $(seq 60); do grep -q "successful initialization" "${P}_vio.log" 2>/dev/null && break; sleep 2; done
grep -q "successful initialization" "${P}_vio.log" || echo "[vio_px4_test] OpenVINS did not initialise in 120 s" >&2

if [[ "$BELLY_SIM" == 1 ]]; then
	echo "[vio_px4_test] starting sim_belly_flow.py on UDP $BELLY_PORT ($BELLY_ARGS)"
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/scripts/sim_belly_flow.py' --sim-time --port '$BELLY_PORT' $BELLY_ARGS" > "${P}_belly.log" 2>&1 &
	PIDS+=($!)
fi

POSE_TOPIC=/ov_msckf/poseimu
POINTS_PREFIX=/ov_msckf/points_
SCAN_TOPIC=/scan
if [[ -n "$FAULT_ARGS" ]]; then
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/scripts/ev_fault_inject.py' $FAULT_ARGS" > "${P}_fault.log" 2>&1 &
	PIDS+=($!)
	POSE_TOPIC=/fault/poseimu
	POINTS_PREFIX=/fault/points_
	SCAN_TOPIC=/fault/scan
elif [[ -n "$DRIFT" ]]; then
	set -- $DRIFT
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/scripts/vio_drift.py' --scale $1 --yaw $2 --rw $3" > "${P}_drift.log" 2>&1 &
	PIDS+=($!)
	POSE_TOPIC=/vio_drift/poseimu
fi
NODE_SIM="--sim" OBS_SIM="--sim"
[[ "$DRONE_LOOP" == 1 ]] && NODE_SIM="" OBS_SIM="--lidar-z 0.07 --lidar-rmin 0.15 --cam-pitch 0 --cam-z 0 --cam-x 0 --depth-rmin 0.2 --fx 337.2"
[[ "$NO_DEPTH" == 1 ]] && OBS_SIM="$OBS_SIM --no-depth"
if [[ "$OBSTACLES" == 1 ]]; then
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/obstacle_px4.py' $OBS_SIM --state-file '${P}_obs.json' --sim-depth-off '${P}_depth_off'" > "${P}_obs.log" 2>&1 &
	PIDS+=($!)
fi
if [[ "$EV" == supervisor ]]; then
	mkdir -p "${P}_sup"
	SARGS="--sim --pose-topic $POSE_TOPIC --points-prefix $POINTS_PREFIX --scan-topic $SCAN_TOPIC $BRIDGE_ARGS"
	if [[ -n "$LMAP" ]]; then
		if [[ "$LMAP" == "none" ]]; then
			SARGS="$SARGS --lidar-map none"
		else
			SARGS="$SARGS --lidar-map $LMAP --scan-snap-s 2.0"
		fi
	fi
	[[ -n "$MAP_DIR" ]] && SARGS="$SARGS --map-dir $MAP_DIR"
	[[ "$INITFC" == 1 ]] && SARGS="$SARGS --init-topic /ov_msckf/init_state"
	[[ "$BELLY_SIM" == 1 && "$BRIDGE_ARGS" != *--belly-port* ]] && SARGS="$SARGS --belly-port $BELLY_PORT"
	# PX4 v1.17 here never calls the height above ground valid when the rangefinder is the height reference; v1.18 on the drone does.
	# Until 2026-12-30 every --belly-sim run therefore flew without the belly velocity ("no rangefinder" in belly_vel_*.csv).
	[[ "$BELLY_SIM" == 1 && "$MODEL" == x500_full* ]] && SARGS="$SARGS --sim-hagl-v118"
	[[ "$BRIDGE_ARGS" != *--state-file* ]] && SARGS="$SARGS --state-file ${P}_sup/.vio_px4.json"
	echo "[vio_px4_test] EV supervisor (pose=$POSE_TOPIC, scan=$SCAN_TOPIC, map=${LMAP:-auto}, map_dir=${MAP_DIR:-default}, belly=${BELLY_SIM})"
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/pos_supervisor.py' $SARGS --log '${P}_sup'" > "${P}_ev.log" 2>&1 &
	PIDS+=($!)
	EVPID=$!
else
	if [[ -n "$LMAP" && "$LMAP" != "none" && "$LMAP" != "auto" ]]; then
		setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/lidar_loc.py' --map '$LMAP' --vio-topic $POSE_TOPIC --sim --log '${P}_lidar.csv'" > "${P}_lidar.log" 2>&1 &
		PIDS+=($!)
		POSE_TOPIC=/lidar_loc/poseimu
	fi
	if [[ "$EV" != none ]]; then
		BARGS="--sim --pose-topic $POSE_TOPIC --points-prefix $POINTS_PREFIX $BRIDGE_ARGS"
		[[ "$INITFC" == 1 ]] && BARGS="$BARGS --init-topic /ov_msckf/init_state"
		[[ "$EV" == truth ]] && BARGS="--truth $BRIDGE_ARGS"
		echo "[vio_px4_test] EV from $([[ "$EV" == truth ]] && echo truth || echo "$POSE_TOPIC")"
		setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/vio_px4.py' $BARGS --log '$L/vio_px4_csv'" > "${P}_ev.log" 2>&1 &
		PIDS+=($!)
		EVPID=$!
	fi
fi
if [[ -n "$REC" ]]; then
	rm -rf "$REC"
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec ros2 bag record -o '$REC' --use-sim-time /scan /fmu/in/obstacle_distance /sim/ground_truth/odom /ov_msckf/poseimu /fmu/out/vehicle_local_position /fmu/out/vehicle_local_position_v1 /fmu/out/vehicle_attitude /fmu_imu /clock" > "${P}_rec.log" 2>&1 &
	PIDS+=($!)
fi
sleep 3

source "$ROOT/scripts/env.sh"
python3 "$ROOT/scripts/ekf_eval.py" --csv "$L/ekf_eval${TAG:+_$TAG}.csv" > "${P}_ekf.log" 2>&1 &
EKF=$!
python3 "$ROOT/scripts/vio_eval.py" --imu-at 0 0 0 --csv "$L/vio_eval_px4${TAG:+_$TAG}.csv" > "${P}_vioeval.log" 2>&1 &
VEV=$!
if [[ -n "$VIO_OFF" && "$EV" != none ]]; then
	# pause the EV bridge (SIGSTOP/SIGCONT) A..B s after the flight starts: no EV reaches EKF2 meanwhile
	A=${VIO_OFF%-*} B=${VIO_OFF#*-}
	setsid bash -c "sleep '$A'; kill -STOP -- '-$EVPID' 2>/dev/null || true; echo '[vio_px4_test] EV paused at $A s'; sleep '$((B - A))'; kill -CONT -- '-$EVPID' 2>/dev/null || true; echo '[vio_px4_test] EV resumed at $B s'" &
	PIDS+=($!)
fi
if [[ -n "$VRESTART" ]]; then
	# kill the running OpenVINS mid-flight and start a fresh one (same options) in the air
	# (|| true: with set -e a kill of an already-dead group ended this subshell before the restart)
	rm -f "${P}_vio2.pid"
	VIO_EXTRA_CMD=""
	(( ${#VIO_EXTRA[@]} )) && VIO_EXTRA_CMD=$(printf '%q ' "${VIO_EXTRA[@]}")
	setsid bash -c "sleep '$VRESTART'; kill -INT -- '-$VIOPID' 2>/dev/null || true; sleep 2; kill -- '-$VIOPID' 2>/dev/null || true; echo '[vio_px4_test] OpenVINS killed at $VRESTART s, restarting'; setsid '$ROOT/scripts/vio.sh' '$VIO_CFG' $VIO_EXTRA_CMD > '${P}_vio2.log' 2>&1 & echo \$! > '${P}_vio2.pid'" &
	PIDS+=($!)
fi
FLIGHT=0
if [[ "$EXEC" == 1 ]]; then
	EXEC_PORT=$((14690 + PX4_INSTANCE))
	setsid bash -c "source '$ROOT/scripts/env.sh' && exec python3 -u '$ROOT/real/jetson/offboard_node.py' $NODE_SIM --enable-live --obs-state '${P}_obs.json' ${BAT_REQ:---no-bat-req} --geofence-r 100 --http-port $EXEC_PORT --state-file '${P}_exec.json' --vio-state '${P}_sup/.vio_px4.json' --pad-state '' --ir-tex-state '' --log '${P}_exec' $EXEC_ARGS" > "${P}_exec.log" 2>&1 &
	PIDS+=($!)
	FLIGHT_ARGS="$FLIGHT_ARGS --exec http://127.0.0.1:$EXEC_PORT"
	sleep 3
fi
if [[ -n "$PROFILE" && "$PROFILE" != square ]]; then
	echo "[vio_px4_test${TAG:+ $TAG}] flying profile $PROFILE (model=$MODEL, world=$WORLD) at ${ALT} m..."
	FLIGHT_ARR=()
	[[ -n "$FLIGHT_ARGS" ]] && eval "FLIGHT_ARR=($FLIGHT_ARGS)"
	python3 "$ROOT/scripts/supervisor_flight.py" --profile "$PROFILE" --world "$WORLD" --model "$MODEL" --alt "$ALT" --sim-time --timeout "$TIMEOUT" "${FLIGHT_ARR[@]}" > "${P}_flight.log" 2>&1 || FLIGHT=$?
else
	echo "[vio_px4_test${TAG:+ $TAG}] flying ($([[ -n "$ROUTE" ]] && echo "route $ROUTE" || echo "${SIDE} m square") at ${ALT} m, ${SPEED} m/s)..."
	PAT=(--alt "$ALT" --speed "$SPEED" --sim-time --timeout "$TIMEOUT")
	if [[ -n "$ROUTE" ]]; then PAT+=(--route "$ROUTE"); else PAT+=(--side "$SIDE"); fi
	if [[ -n "$FLIGHT_ARGS" ]]; then eval "PAT+=($FLIGHT_ARGS)"; fi   # e.g. --flight-args "--nav"
	python3 "$ROOT/scripts/offboard_pattern_test.py" "${PAT[@]}" > "${P}_flight.log" 2>&1 || FLIGHT=$?
fi
kill -INT "$EKF" "$VEV"; wait "$EKF" || true; wait "$VEV" || true
if [[ -n "${EVPID:-}" ]]; then
	kill -CONT -- "-$EVPID" 2>/dev/null || true
	kill -INT -- "-$EVPID" 2>/dev/null || true
fi
timeout 25 "$PX4_BIN/px4-logger" --instance "$PX4_INSTANCE" stop > /dev/null 2>&1 || true
for _w in 1 2 3 4 5 6; do
	sleep 1
	tail -c 65536 "${P}_sim.log" 2>/dev/null | grep -q "closed logfile" && break || true
done
# Ensure pos_supervisor / vio_px4 flushes its AsyncLogWriter CSVs & state JSON before scoring!
if [[ -n "${EVPID:-}" ]]; then
	for _w in $(seq 30); do kill -0 "$EVPID" 2>/dev/null || break; sleep 0.1; done
	kill -0 "$EVPID" 2>/dev/null && kill -TERM -- "-$EVPID" 2>/dev/null || true
	wait "$EVPID" 2>/dev/null || true
fi
NEW_ULOG="$(find "$ULOG_DIR" -name '*.ulg' -printf '%T@ %p\n' 2>/dev/null | sort -n | tail -1 | cut -d' ' -f2- || true)"
SCORE_LINE="" HIT_LINE=""
SCORE_RC=0
if [[ -n "$NEW_ULOG" && "$NEW_ULOG" != "$PREV_ULOG" ]]; then
	cp "$NEW_ULOG" "${P}.ulg"
	HIT_LINE="$(python3 "$ROOT/scripts/sim_hit_check.py" "${P}.ulg" 2>&1)" || { [[ "$HIT_LINE" == *HIT* ]] && FLIGHT=1; }
	SCORE_ARR=()
	[[ -n "$SCORE_ARGS" ]] && eval "SCORE_ARR=($SCORE_ARGS)"
	[[ "$FLIGHT_ARGS" == *--waypoints* && "$SCORE_ARGS" != *--waypoints* ]] && SCORE_ARR+=(--waypoints)
	[[ "$EV" == supervisor && "$SCORE_ARGS" != *--sup-dir* ]] && SCORE_ARR+=(--sup-dir "${P}_sup")
	SCORE_LINE="$(python3 "$ROOT/scripts/supervisor_score.py" "${P}.ulg" "${SCORE_ARR[@]}" 2>&1)" || SCORE_RC=$?
	echo "$SCORE_LINE"
	if [[ "$NO_PLOT" != 1 ]]; then
		PLOT_ARGS=(--ulog "${P}.ulg" --out-dir "$PLOT_DIR" --tag "${TAG:-default}" --sup-dir "${P}_sup"
			--ekf-csv "$L/ekf_eval${TAG:+_$TAG}.csv" --vio-csv "$L/vio_eval_px4${TAG:+_$TAG}.csv")
		[[ -n "$LMAP" && "$LMAP" != "none" && "$LMAP" != "auto" ]] && PLOT_ARGS+=(--lidar-map "$LMAP")
		[[ -n "$PROFILE" ]] && PLOT_ARGS+=(--profile "$PROFILE")
		[[ -n "$FAULT_ARGS" ]] && PLOT_ARGS+=(--fault-args "$FAULT_ARGS")
		[[ -n "$FLIGHT_ARGS" ]] && PLOT_ARGS+=(--flight-args "$FLIGHT_ARGS")
		[[ -n "$VIO_OFF" ]] && PLOT_ARGS+=(--vio-off "$VIO_OFF")
		[[ -n "$VRESTART" ]] && PLOT_ARGS+=(--vio-restart "$VRESTART")
		python3 "$ROOT/scripts/supervisor_plot.py" "${PLOT_ARGS[@]}" || echo "[vio_px4_test] supervisor_plot failed (non-fatal)" >&2
	fi
elif [[ -n "$SCORE_ARGS" ]]; then
	SCORE_RC=1
fi
echo "[vio_px4_test] flight: $(tail -1 "${P}_flight.log")"
echo "[vio_px4_test] hit check: ${HIT_LINE:-no log}"
tail -3 "${P}_ev.log" 2>/dev/null || true
cat "${P}_ekf.log" | tail -1
tail -4 "${P}_vioeval.log"
if [[ -f "${P}_vio2.pid" ]]; then
	kill -INT -- "-$(cat "${P}_vio2.pid")" 2>/dev/null || true
	echo "[vio_px4_test] restarted OpenVINS: $(grep -m1 -E "successful initialization|started from the external state" "${P}_vio2.log" || echo "never initialised")"
fi
OVERALL_RC=0
[[ "$FLIGHT" -ne 0 ]] && OVERALL_RC="$FLIGHT"
[[ -n "$SCORE_ARGS" && "$SCORE_RC" -ne 0 ]] && OVERALL_RC="$SCORE_RC"
echo "RESULT ${TAG:-default} ev=$EV flight=$([[ $FLIGHT -eq 0 ]] && echo PASS || echo FAIL) score_gate=$([[ $SCORE_RC -eq 0 ]] && echo PASS || echo FAIL) $(tail -1 "${P}_ekf.log")"
exit "$OVERALL_RC"
