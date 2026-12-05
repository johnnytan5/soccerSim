#!/usr/bin/env bash
# Run Zoomlion's Z01 RoboCup stack (their sim, control runtime and brain) in a ROS 2 Humble container.
#
#   docker/z01/z01.sh image       build the image
#   docker/z01/z01.sh start       start the long-lived container (host network)
#   docker/z01/z01.sh build-ws    colcon-build the public demo brain ($ZL_BRAIN) and zl_robocup_sim (+ our patch)
#   docker/z01/z01.sh build-brain DIR   incremental build of one brain checkout under $Z01_ROBOTEDGE
#   docker/z01/z01.sh sim ARGS    run ./robocup_sim ARGS inside it (up / down / status / doctor / standup)
#   docker/z01/z01.sh exec CMD    run a bash command inside it (ROS sourced)
#   docker/z01/z01.sh shell       interactive shell
#   docker/z01/z01.sh stop        remove the container (the built workspaces stay in the repos)
#
# Paths (override with env vars):
#   ZL_SIM      zl_robocup_sim checkout       default ~/GitHub/Robotedge/zl_robocup_sim
#   ZL_BRAIN    the public zl_robocup_brain_demo (both teams' default brain)  default ~/GitHub/Robotedge/zl_robocup_brain_demo
#   Z01_ROBOTEDGE  mounted at the same path; brains must live under it  default ~/GitHub/Robotedge
#   ZL_RUNTIME  extracted zl_robot release    default ~/.cache/zl_robot/1.2.26/x/zl_robot-1.2.26-linux-amd64
# The host display is forwarded when $DISPLAY is set (Z01_GUI=0 to skip): `sim up` without --headless opens their
# MuJoCo window. With an NVIDIA GPU it renders on it (host driver libs mounted, no container toolkit needed;
# Z01_GPU=0 falls back to software GL), capped at Z01_UI_FPS (default 60) frames per second.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SOCCERSIM="$(cd "$HERE/../.." && pwd)"
ZL_SIM="${ZL_SIM:-$HOME/GitHub/Robotedge/zl_robocup_sim}"
ZL_BRAIN="${ZL_BRAIN:-$HOME/GitHub/Robotedge/zl_robocup_brain_demo}"
ZL_RUNTIME="${ZL_RUNTIME:-$HOME/.cache/zl_robot/1.2.26/x/zl_robot-1.2.26-linux-amd64}"
# Brain checkouts are used at their host path: this folder is mounted at the same path inside the container, so any
# zl_robocup_brain_demo clone or fork under it can be a team's brain (z01_match.py --brain-a/--brain-b; z01_match
# builds them itself).
ROBOTEDGE="${Z01_ROBOTEDGE:-$HOME/GitHub/Robotedge}"
SIM_PATCH="$HERE/patches/zl_robocup_sim-set-robot-pose.patch"
IMAGE="${Z01_IMAGE:-soccersim-z01:humble}"
NAME="${Z01_CONTAINER:-soccersim-z01}"
MEM="${Z01_MEMORY:-20g}"

die() { echo "z01: $*" >&2; exit 1; }
running() { [ "$(docker inspect -f '{{.State.Running}}' "$NAME" 2>/dev/null || true)" = "true" ]; }
in_ctr() {  # run a bash command in the container with ROS sourced
  running || die "container $NAME is not running (z01.sh start)"
  local tty=(); [ -t 0 ] && [ -t 1 ] && tty=(-t)
  docker exec -i "${tty[@]}" -w /ws "$NAME" bash -lc "source /opt/ros/humble/setup.bash; $*"
}

run_env() {  # shell prefix that joins the active robocup_sim run's DDS setup on domain $1 (10 internal, 100 external)
  echo "source /ws/zl_robocup_sim/install/setup.bash;" \
       "RUN=/ws/zl_robocup_sim/runtime/\$(python3 -c 'import json;print(json.load(open(\"/ws/zl_robocup_sim/runtime/active.json\"))[\"run_id\"])');" \
       "export ROS_DOMAIN_ID=$1 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp CYCLONEDDS_URI=file://\$RUN/dds/dds.xml;" \
       "unset ROS_LOCALHOST_ONLY;"
}

write_inventory() {
  # robocup_sim prefers inventory.local.yaml (gitignored in that repo) over inventory.yaml.
  # brain_ws is only the default brain; z01_match.py starts each team from its own workspace with BRAIN_WS.
  cat > "$ZL_SIM/inventory.local.yaml" <<EOF
# Written by soccerSim docker/z01/z01.sh: container paths for the single-host Z01 stack.
version: 1
hosts:
  sim-host:
    address: 127.0.0.1
    dds_iface: auto
    roles: [sim, boundary, match, control, brain]
    zl_root: /opt/zl_robot
    brain_ws: $ZL_BRAIN
domains:
  internal: 10
  external: 100
dds:
  mode: local
  multicast: false
EOF
}

cmd="${1:-help}"; shift || true
case "$cmd" in
  image)
    [ -d "$ZL_BRAIN" ] || die "ZL_BRAIN not found: $ZL_BRAIN"
    docker build --build-arg UID="$(id -u)" --build-arg GID="$(id -g)" \
      --build-context brain="$ZL_BRAIN" -t "$IMAGE" "$HERE" ;;
  start)
    for d in "$ZL_SIM" "$ZL_BRAIN" "$ZL_RUNTIME"; do [ -d "$d" ] || die "missing: $d"; done
    [ -f "$ZL_RUNTIME/install/setup.bash" ] || die "$ZL_RUNTIME is not an extracted zl_robot release"
    running && { echo "z01: $NAME already running"; exit 0; }
    docker rm -f "$NAME" >/dev/null 2>&1 || true
    gui=()
    if [ "${Z01_GUI:-1}" = "1" ] && [ -n "${DISPLAY:-}" ]; then
      # their MuJoCo window (only opened when a run is started without --headless). Xwayland needs its cookie.
      gui=(-e "DISPLAY=$DISPLAY" -v /tmp/.X11-unix:/tmp/.X11-unix:ro)
      if [ -n "${XAUTHORITY:-}" ] && [ -f "$XAUTHORITY" ]; then
        gui+=(-e XAUTHORITY=/tmp/.Xauthority -v "$XAUTHORITY":/tmp/.Xauthority:ro)
      fi
    fi
    # NVIDIA GL without the container toolkit (installing it means restarting dockerd and every other container):
    # the device nodes plus the host driver's GLX/EGL libraries, picked by glvnd. This is what the toolkit mounts.
    if [ "${Z01_GPU:-1}" = "1" ] && [ -e /dev/nvidia0 ]; then
      lib=/usr/lib/x86_64-linux-gnu
      # /dev/dri + the GBM allocator: under Xwayland, NVIDIA GLX hands frames to the compositor as dma-bufs allocated
      # through GBM on the render node. Without them glxinfo still says NVIDIA but every window stays black.
      for g in render video; do  # the host groups that own /dev/dri/*, by GID (the image has no such groups)
        gid="$(getent group "$g" | cut -d: -f3)"; [ -n "$gid" ] && gui+=(--group-add "$gid")
      done
      gui+=(--device /dev/dri -v "$(readlink -f "$lib"/libnvidia-allocator.so.1)":/usr/lib/nvidia-host/libnvidia-allocator.so.1:ro
            -v "$(readlink -f "$lib"/libnvidia-allocator.so.1)":"$lib"/gbm/nvidia-drm_gbm.so:ro)
      gui+=(--device /dev/nvidia0 --device /dev/nvidiactl --device /dev/nvidia-modeset
            -e LD_LIBRARY_PATH=/usr/lib/nvidia-host -e __GLX_VENDOR_LIBRARY_NAME=nvidia
            -e __EGL_VENDOR_LIBRARY_FILENAMES=/usr/lib/nvidia-host/10_nvidia.json
            -e ZL_ROBOT_UI_FPS="${Z01_UI_FPS:-60}")  # their viewer otherwise renders uncapped: 100% GPU, ~190 W
      for f in "$lib"/libGLX_nvidia.so.0 "$lib"/libEGL_nvidia.so.0 "$lib"/libnvidia-glcore.so.* "$lib"/libnvidia-tls.so.* \
               "$lib"/libnvidia-eglcore.so.* "$lib"/libnvidia-glsi.so.* "$lib"/libnvidia-glvkspirv.so.* "$lib"/libnvidia-gpucomp.so.* \
               /usr/share/glvnd/egl_vendor.d/10_nvidia.json; do
        [ -e "$f" ] && gui+=(-v "$(readlink -f "$f")":/usr/lib/nvidia-host/"$(basename "$f")":ro)
      done
    fi
    # --init: PID 1 must reap. Without it their stopped processes stay zombies, robocup_sim's process-group liveness
    # check counts them as alive, and the next `up` "reuses" a dead run instead of starting a fresh one.
    docker run -d --init --name "$NAME" --network host --ipc host --memory "$MEM" --shm-size 2g \
      -v "$ZL_SIM":/ws/zl_robocup_sim \
      -v "$ROBOTEDGE":"$ROBOTEDGE" \
      -v "$ZL_RUNTIME":/opt/zl_robot:ro \
      -v "$SOCCERSIM":/ws/soccerSim:ro \
      -v "$SOCCERSIM/results":/ws/results \
      "${gui[@]}" "$IMAGE" >/dev/null
    # A fresh container has no live runs, but robocup_sim finds runs via runtime/*/state.json and judges them alive by
    # the PIDs recorded there, which the new container's processes reuse ("several runs alive", or `up` reusing a dead
    # run). Retire every earlier run rather than `down`, which would signal whatever now holds those PIDs.
    for s in "$ZL_SIM"/runtime/*/state.json; do
      [ -f "$s" ] && mv "$s" "$s.retired"
    done
    rm -f "$ZL_SIM/runtime/active.json"
    echo "z01: started $NAME" ;;
  build-brain)
    # Build one brain checkout (incremental; vision skipped: in sim the brain runs on ground truth, no camera model).
    d="$(realpath "${1:?usage: z01.sh build-brain DIR}")"; shift
    case "$d/" in "$ROBOTEDGE"/*) ;; *) die "$d is not under $ROBOTEDGE, the folder mounted into the container (Z01_ROBOTEDGE)" ;; esac
    [ -f "$d/build.sh" ] && [ -d "$d/src/brain" ] || die "$d is not a zl_robocup_brain_demo checkout"
    # A workspace first built under another path (the old /ws/zl_robocup_brain_demo mount) has CMake caches pinned
    # there and colcon refuses it: start that one clean.
    if compgen -G "$d/build/*/CMakeCache.txt" >/dev/null \
       && ! grep -qs "CMAKE_HOME_DIRECTORY:INTERNAL=$d/" "$d"/build/*/CMakeCache.txt; then
      echo "z01: $d was built under another path; rebuilding from scratch"
      rm -rf "$d/build" "$d/install" "$d/log"
    fi
    in_ctr "cd '$d' && NO_CUDA_BUILD=1 ./build.sh --packages-skip vision $*" ;;
  build-ws)
    write_inventory
    "$0" build-brain "$ZL_BRAIN" "$@"
    # Our additive sim patch (/sim/set_robot_pose_0N, for placing robots from the launcher), applied once.
    if ! git -C "$ZL_SIM" apply --reverse --check "$SIM_PATCH" 2>/dev/null; then
      git -C "$ZL_SIM" apply "$SIM_PATCH" || die "could not apply $SIM_PATCH to $ZL_SIM (upstream changed?)"
    fi
    in_ctr "cd /ws/zl_robocup_sim && ./build.sh $*" ;;
  sim)
    write_inventory
    in_ctr "cd /ws/zl_robocup_sim && ./robocup_sim $(printf '%q ' "$@")" ;;
  record)
    # Record the live run as a soccerSim trace: z01.sh record --out /ws/results/NAME [--duration S] [--meta JSON]
    in_ctr "$(run_env 10) python3 /ws/soccerSim/docker/z01/z01_recorder.py $(printf '%q ' "$@")" ;;
  ref)
    # Send a command to their referee UI: z01.sh ref '{"cmd":"patch","patch":{"auto":true}}'
    curl -s -X POST -H 'Content-Type: application/json' -d "$1" http://127.0.0.1:8090/api/command; echo ;;
  ref-state) curl -s http://127.0.0.1:8090/api/snapshot; echo ;;
  exec)  in_ctr "$*" ;;
  shell) running || die "container $NAME is not running"; docker exec -it -w /ws "$NAME" bash ;;
  stop)  docker rm -f "$NAME" >/dev/null 2>&1 && echo "z01: removed $NAME" || true ;;
  help|-h|--help) sed -n '2,23p' "$0" ;;
  *) die "unknown command: $cmd (try help)" ;;
esac
