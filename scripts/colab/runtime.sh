#!/usr/bin/env bash
# Runs on an isolated Colab VM. The binary embeds Cargo's absolute manifest path.
set -euo pipefail
cd /content/alife
export DEBIAN_FRONTEND=noninteractive

install_deps() {
    apt-get update -qq
    apt-get install -y -qq --no-install-recommends "$@" >/content/packages.log ||
        { tail -40 /content/packages.log >&2; return 1; }
}

case "$1" in
build)
    install_deps build-essential pkg-config lld libudev-dev libasound2-dev libfontconfig-dev libwayland-dev libxkbcommon-dev
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs |
        sh -s -- -y --default-toolchain none --profile minimal
    source "$HOME/.cargo/env"
    export CARGO_PROFILE_RELEASE_OPT_LEVEL=1 CARGO_PROFILE_RELEASE_CODEGEN_UNITS=64
    export CARGO_PROFILE_RELEASE_STRIP=debuginfo RUSTFLAGS="-C link-arg=-fuse-ld=lld"
    cargo build --locked --release -p alife_game_app --features production-voxel-frontend --bin alife_game_app
    ;;
setup)
    driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
    install_deps libvulkan1 vulkan-tools mesa-vulkan-drivers libprimus-vk1 xvfb xauth openbox python3-xlib ffmpeg \
        libxi6 libxcursor1 libxrandr2 libxinerama1 libxkbcommon-x11-0 libfontconfig1 libudev1 libegl-mesa0 libglx-mesa0 \
        pulseaudio pulseaudio-utils libasound2-plugins
    if [[ ! -e /usr/lib64-nvidia/libGLX_nvidia.so.0 ]] && ! ldconfig -p | grep -F libGLX_nvidia.so.0 >/dev/null; then
        apt-get install -y -qq --no-install-recommends "libnvidia-gl-${driver%%.*}" >/content/gl.log
    fi
    echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.0"}}' > /content/nvidia.json
    ;;
play)
    # T4 cannot present directly to Xvfb. Primus renders on NVIDIA and copies
    # completed images to Mesa's virtual display. Only NVIDIA is exposed to wgpu.
    displays=(/usr/share/vulkan/icd.d/lvp_icd*.json)
    export VK_DRIVER_FILES="/content/nvidia.json:${displays[0]}"
    export VK_ICD_FILENAMES="$VK_DRIVER_FILES" ENABLE_PRIMUS_LAYER=1
    export PRIMUS_VK_RENDERID=10de PRIMUS_VK_DISPLAYID=10005
    export WGPU_BACKEND=vulkan ALIFE_GPU_BACKEND=vulkan RUST_MIN_STACK=33554432
    export LOCALAPPDATA=/content/alife/player XDG_RUNTIME_DIR=/content/xdg
    mkdir -p -m 700 "$XDG_RUNTIME_DIR" "$LOCALAPPDATA"
    ulimit -s 32768
    unset WAYLAND_DISPLAY
    # Ubuntu's xvfb-run merges stderr into stdout. Reserve fd 3 for clean video.
    # Xvfb needs Mesa EGL for GLX initialization.
    export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json
    exec xvfb-run -a -s "-screen 0 ${2}x24 -nolisten tcp -noreset" \
        /usr/bin/python3 /content/stream.py "$2" "$3" 3>&1 >&2
    ;;
*) exit 2 ;;
esac
