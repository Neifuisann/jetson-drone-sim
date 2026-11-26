# Working with this user (general workflow)

Exported 2026-11-24 from Claude Code's notes on this user. Applies to every task, in this repo or not.

## Who they are

- Solo developer of a quadcopter companion-computer stack (Jetson Nano + RealSense D430 + OpenVINS
  VIO, ArduPilot/PX4 flight controllers, Gazebo sim, an RL navigation policy). Entered the HCMC
  UAV 2026 contest, Bang C (autonomous delivery through buildings, gates, a tunnel).
- Does all the hands-on work: carries the test bench, plugs cables, types sudo passwords,
  flashes boards over SWD when USB fails, flies the drone.
- English is a second language (Vietnamese). Messages are short and terse, sometimes ambiguous:
  "retry, i make camera moved" meant "I did the loop, it moved, keep going". Read for intent.

## How to talk to them

- Short answers. Lead with the result and the number, then what is left. No long preambles.
- Every claim gets a number and a unit (m, ms, Hz, %, MB/s), plus the recording / log / run name
  it came from, so it can be reproduced. Dates as YYYY-MM-DD.
- Plain English, simple words. Tables are fine for comparisons.
- When they must choose, give a recommendation, not a survey of options.
- Say plainly what was NOT verified (not flown, not tested on the Jetson, one run only).

## Commands they run themselves

- **sudo needs a password everywhere** (laptop, Jetson, Pi). You cannot type it. Give ONE
  one-line command, wait for them to say it finished. Do not look for workarounds.
  For the Jetson: `ssh -t jetson 'sudo ...'`.
- After about 6 terminal tabs they lose track: give commands to run, not more tabs.
- Over `ssh -t` in an IDE terminal, Enter may not end a `read` prompt: `stty sane icrnl` first.

## Hand-carried / live tests (bench VIO loops, field walks)

- Agree on a physical taped mark before recording.
- Drive the test with spoken cues (`real/laptop/record_loop.sh`: audio + full-screen countdown),
  ONE short cue at a time. Clock times and multi-step written instructions read mid-walk failed
  three recordings on 2026-11-20 ("you are so bad at telling me to do thing").
- If a message during a running test is ambiguous, **ask before stopping anything**. A good run
  was once killed because "retry" was misread.
- Before scoring, check the log actually contains the motion (the first "loop" once had none).

## Safety and permissions

- Never change flight-controller parameters unless they ask (this includes FLOW_OPTIONS). Back up
  params before any change or flash.
- Nothing sends commands to a real flight controller without their explicit go-ahead. The RL
  policy runs in shadow mode only (logs, sends nothing).
- Two flight controllers look alike (both MicoAir). Identify the board by USB id or MAVLink
  HEARTBEAT before assuming PX4 vs ArduPilot.
- Mission Planner is often open on the FC's serial port: check `fuser /dev/ttyACM*` before
  connecting with pymavlink.
- Commit only when asked. They work on feature branches and push to `origin` (private GitHub).
  Commit message: summary line + a body that explains why.
- Never print, read or copy secrets (Kaggle token `~/.kaggle/access_token`, wfb keys).

## Engineering habits they expect

- Measure, don't guess. Repeat each config at least twice; ignore differences smaller than the
  run-to-run spread (e.g. ~0.15 m on a 56 m VIO loop; contest-sim 10-run sets are +-2 runs).
- Long jobs run in the background and are not polled: replays ~3 min, Kalibr runs, Docker image
  builds on the Jetson up to 1 h, Kaggle GPU training.
- When a default changes: update the topic doc in `docs/`, the comment/usage block at the top of
  the script, and add a dated journal section with the evidence.
- Scripts start with a usage block explaining WHY each default is what it is. Bash uses `set -e`
  where safe.
- Don't re-propose ideas already ruled out (e.g. VIO offload to the laptop with VINS-Fusion or
  ORB-SLAM3 relocalisation, rejected 2026-11-23; Lua scripts on the FC; T265/VOXL) unless there
  is a new angle.
- Prefer fixing the root cause over adding a workaround, and say which one you did.
