#!/bin/bash
# Builds a self-contained private desktop bundle for the current platform
# (macOS Apple Silicon -> rnago.app, Linux x86_64 -> rnago-Linux.tar.gz) with Python,
# packages, models, external programs and Rfam bundled inside.
# Needs uv (https://docs.astral.sh/uv/) and a network connection.
#
#     scripts/build.sh [destination]
#
# Defaults to ~/Applications/rnago.app on macOS or ~/rnago-Linux.tar.gz on Linux.
set -euo pipefail
unset CDPATH
PY_VERSION=3.12
TORCH_WHEEL="torch @ https://download.pytorch.org/whl/cpu/torch-2.8.0%2Bcpu-cp312-cp312-manylinux_2_28_x86_64.whl"

platform=$(uname -sm)
case "$platform" in
    "Darwin arm64") is_mac=1 ;;
    "Linux x86_64") is_mac=0 ;;
    *) echo "build.sh supports macOS on Apple Silicon and Linux on x86_64 only." >&2; exit 1 ;;
esac
command -v uv >/dev/null || { echo "build.sh needs uv: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }

[[ $# -le 1 ]] || { echo "usage: scripts/build.sh [destination]" >&2; exit 1; }
if [[ $# -eq 0 ]]; then
    [[ -n ${HOME:-} && $HOME == /* ]] || { echo "HOME must be set to an absolute path." >&2; exit 1; }
    home=$HOME
    while [[ $home != "/" && $home == */ ]]; do home=${home%/}; done
    home_prefix=${home%/}
    if [[ $is_mac -eq 1 ]]; then
        out="$home_prefix/Applications/rnago.app"
    else
        out="$home_prefix/rnago-Linux.tar.gz"
    fi
else
    out=$1
    if [[ $is_mac -eq 1 ]]; then
        while [[ $out != "/" && $out == */ ]]; do out=${out%/}; done
    fi
fi

[[ -n $out && $out == /* && $out != "/" && $out != */ && $out != *:* && $out != */. && $out != */.. && $out != */./* && $out != */../* && ! -e $out && ! -L $out ]] || {
    echo "the destination must be a clean absolute path (without ':' or '..') that does not exist yet." >&2
    exit 1
}

# Resolve a relative RNAGO_RFAM_ARCHIVE before changing directories.
if [[ -n ${RNAGO_RFAM_ARCHIVE:-} ]]; then
    rfam=${RNAGO_RFAM_ARCHIVE#"${RNAGO_RFAM_ARCHIVE%%[![:space:]]*}"}
    rfam=${rfam%"${rfam##*[![:space:]]}"}
    if [[ -z $rfam ]]; then
        unset RNAGO_RFAM_ARCHIVE
    elif [[ $rfam != /* && $rfam != "~"* ]]; then
        export RNAGO_RFAM_ARCHIVE="$PWD/$rfam"
    else
        export RNAGO_RFAM_ARCHIVE="$rfam"
    fi
fi

script_path=$0
while [[ -L $script_path ]]; do
    link_dir=$(cd -P -- "$(dirname -- "$script_path")" && pwd)
    script_path=$(readlink -- "$script_path")
    case "$script_path" in
        /*) ;;
        *) script_path="$link_dir/$script_path" ;;
    esac
done
root=$(cd -P -- "$(dirname -- "$script_path")/.." && pwd)
cd -- "$root"

parent=$(dirname -- "$out")
mkdir -p -- "$parent"
[[ -w $parent ]] || { echo "the destination directory is not writable: $parent" >&2; exit 1; }

work=$(mktemp -d "$parent/.rnago-build.XXXXXX")
tmp_out=""
cleanup() {
    rm -rf -- "$work"
    if [[ -n $tmp_out ]]; then rm -f -- "$tmp_out"; fi
}
trap cleanup EXIT
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM

if [[ $is_mac -eq 1 ]]; then
    app="$work/rnago.app"
    res="$app/Contents/Resources"
    bin_dir="$app/Contents/MacOS"
else
    res="$work/rnago"
    bin_dir="$res/bin"
fi
mkdir -p "$res" "$bin_dir"
install -m755 scripts/launcher "$bin_dir/rnago"
install -m644 LICENSE THIRD_PARTY.md "$res"

for name in "${!PYTHON@}"; do unset "$name"; done
unset UV_WORKING_DIR UV_PROJECT UV_NO_MANAGED_PYTHON UV_PYTHON_DOWNLOADS UV_PYTHON_PREFERENCE \
      UV_OFFLINE UV_NO_BUILD_ISOLATION UV_CONSTRAINT UV_OVERRIDE UV_CONFIG_FILE

# Standalone CPython interpreter so the bundle does not depend on system Python.
uv python install --no-config --quiet --no-bin --no-cache --install-dir "$work/python" "$PY_VERSION"
pydirs=("$work"/python/cpython-"$PY_VERSION".*-*/)
[[ ${#pydirs[@]} -eq 1 && -d ${pydirs[0]} ]] || { echo "unexpected uv python layout." >&2; exit 1; }
mv "${pydirs[0]}" "$res/python"

if [[ $is_mac -eq 1 ]]; then
    uv pip install --no-config --quiet --no-cache --python "$res/python/bin/python3" --target "$res/site" ".[app]"
    uv pip install --no-config --quiet --no-cache --python "$res/python/bin/python3" --target "$work/build-site" "pillow>=10,<13"
else
    uv pip install --no-config --quiet --no-cache --python "$res/python/bin/python3" --target "$res/site" ".[app]" "$TORCH_WHEEL"
fi

py_env=(env PYTHONPATH="$res/site" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1)

if [[ $is_mac -eq 1 ]]; then
    version=$("${py_env[@]}" "$res/python/bin/python3" -c 'import rnago; print(rnago.__version__)')
    short_version=${version%%.dev*}
    cat > "$app/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>org.rnago.desktop</string>
<key>CFBundleName</key><string>rnago</string>
<key>CFBundleExecutable</key><string>rnago</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleIconFile</key><string>rnago.icns</string>
<key>CFBundleShortVersionString</key><string>${short_version}</string>
<key>CFBundleVersion</key><string>${short_version}</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
PLIST
    env PYTHONPATH="$work/build-site" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONSAFEPATH=1 \
        "$res/python/bin/python3" scripts/icon.py "$work/rnago.iconset"
    iconutil -c icns "$work/rnago.iconset" -o "$res/rnago.icns"
fi

# Download and verify every component into the bundle without touching user config.
"${py_env[@]}" "$res/python/bin/python3" -c \
    'import sys; from pathlib import Path; from rnago.resources import setup_dir; setup_dir(Path(sys.argv[1]), require_family=True)' "$res"
rm -f "$res/Rfam.cm.gz"

# Smoke-test the launcher without leaking build-time PYTHON* variables into it.
"$bin_dir/rnago" doctor --strict

[[ ! -e $out && ! -L $out ]] || { echo "the destination appeared during build: $out" >&2; exit 1; }
if [[ $is_mac -eq 1 ]]; then
    mv "$app" "$out"
    du -sh "$out"
else
    tmp_out=$(mktemp "$parent/.rnago-build.XXXXXX")
    tar --owner=0 --group=0 -C "$work" -czf "$tmp_out" rnago
    chmod 0644 -- "$tmp_out"
    mv "$tmp_out" "$out"
    tmp_out=""
    ls -l "$out"
fi
