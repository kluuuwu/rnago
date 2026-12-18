#!/bin/sh
# One-line local installer for rnago (macOS Apple Silicon and Linux x86_64).
# Downloads rnago source and runs scripts/build.sh locally so models, programs
# and Rfam are fetched directly from their upstream publishers onto this machine.
#
#     curl -fsSL https://raw.githubusercontent.com/kluuuwu/rnago/main/install.sh | sh
#
# Optional environment variables:
#   RNAGO_DEST          Install destination (default: ~/Applications/rnago.app on macOS,
#                       ~/.local/share/rnago on Linux).
#   RNAGO_RFAM_ARCHIVE  Local Rfam.cm.gz archive if the Rfam server refuses connections.
set -eu
unset CDPATH

REPO_TARBALL="https://github.com/kluuuwu/rnago/archive/refs/heads/main.tar.gz"

fail() {
    printf 'rnago install: %s\n' "$1" >&2
    exit 1
}

main() {
    [ -n "${HOME:-}" ] || fail "HOME is not set"
    home=$HOME
    while [ "$home" != "/" ] && [ "${home%/}" != "$home" ]; do
        home=${home%/}
    done
    case "$home" in
        /*) ;;
        *) fail "HOME must be an absolute path: $HOME" ;;
    esac
    home_prefix=${home%/}
    BIN_DIR="$home_prefix/.local/bin"

    platform=$(uname -sm)
    case "$platform" in
        "Darwin arm64")
            is_mac=1
            dest=${RNAGO_DEST:-"$home_prefix/Applications/rnago.app"}
            ;;
        "Linux x86_64")
            is_mac=0
            dest=${RNAGO_DEST:-"$home_prefix/.local/share/rnago"}
            ;;
        *)
            fail "unsupported platform ($platform); requires macOS on Apple Silicon or Linux on x86_64"
            ;;
    esac

    # Strip trailing slashes (except "/") and validate destination before touching disk.
    while [ "$dest" != "/" ] && [ "${dest%/}" != "$dest" ]; do
        dest=${dest%/}
    done
    case "$dest" in
        ""|"/"|"$home"|*//*|*:*|*/.|*/..|*/./*|*/../*) fail "refusing unsafe RNAGO_DEST: $dest" ;;
        /*) ;;
        *) fail "RNAGO_DEST must be an absolute path: $dest" ;;
    esac
    case "$BIN_DIR" in
        "$dest"|"$dest"/*) fail "refusing unsafe RNAGO_DEST: $dest" ;;
    esac
    case "$dest" in
        "$BIN_DIR"|"$BIN_DIR"/*) fail "refusing unsafe RNAGO_DEST: $dest" ;;
    esac

    for tool in bash curl tar; do
        command -v "$tool" >/dev/null 2>&1 || fail "missing required command: $tool"
    done

    for protected in "/" "$home" "$home_prefix/.local" "$BIN_DIR"; do
        if [ -e "$dest" ] && [ ! -L "$dest" ] && [ -e "$protected" ] && \
           bash -c '[ "$1" -ef "$2" ]' _ "$dest" "$protected"; then
            fail "refusing unsafe RNAGO_DEST: $dest"
        fi
    done

    parent=$(dirname "$dest")
    if [ -e "$parent" ] && [ -e "$BIN_DIR" ] && bash -c '[ "$1" -ef "$2" ]' _ "$parent" "$BIN_DIR"; then
        fail "refusing unsafe RNAGO_DEST: $dest"
    fi

    if [ -d "$BIN_DIR/rnago" ] && [ ! -L "$BIN_DIR/rnago" ]; then
        fail "$BIN_DIR/rnago is an existing directory"
    fi

    mkdir -p "$parent"
    stage=$(mktemp -d "$parent/.rnago-install.XXXXXX")
    backup=""
    committed=0
    cleanup() {
        if [ "$committed" -eq 0 ] && [ -n "$backup" ] && { [ -e "$backup" ] || [ -L "$backup" ]; } && [ ! -e "$dest" ] && [ ! -L "$dest" ]; then
            mv "$backup" "$dest" || true
        fi
        rm -rf "$stage"
    }
    trap cleanup EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM

    orig_path=${PATH:-}
    PATH="$BIN_DIR:$home_prefix/.cargo/bin${orig_path:+:$orig_path}"
    export PATH
    if ! command -v uv >/dev/null 2>&1 || ! uv python install --no-bin --help >/dev/null 2>&1; then
        printf 'Installing uv...\n'
        curl -LsSf https://astral.sh/uv/install.sh -o "$stage/uv-install.sh"
        env -u UV_UNMANAGED_INSTALL -u CARGO_DIST_FORCE_INSTALL_DIR \
            UV_INSTALL_DIR="$BIN_DIR" UV_NO_MODIFY_PATH=1 \
            sh "$stage/uv-install.sh" </dev/null
        command -v uv >/dev/null 2>&1 || fail "uv was installed but not found on PATH"
    fi

    if [ -n "${RNAGO_INSTALL_SRC:-}" ]; then
        src=$RNAGO_INSTALL_SRC
    else
        printf 'Downloading rnago...\n'
        curl -fsSL "$REPO_TARBALL" -o "$stage/rnago.tar.gz"
        mkdir -p "$stage/src"
        tar -xzf "$stage/rnago.tar.gz" -C "$stage/src" --strip-components=1
        src="$stage/src"
    fi

    if [ "$is_mac" -eq 1 ]; then
        staged="$stage/rnago.app"
        bash -- "$src/scripts/build.sh" "$staged" </dev/null
        new_bundle="$staged"
        target_bin="$dest/Contents/MacOS/rnago"
        label="Desktop app:"
    else
        tarball="$stage/rnago-Linux.tar.gz"
        bash -- "$src/scripts/build.sh" "$tarball" </dev/null
        mkdir -p "$stage/unpacked"
        tar -xzf "$tarball" -C "$stage/unpacked"
        new_bundle="$stage/unpacked/rnago"
        target_bin="$dest/bin/rnago"
        label="Bundle:     "
    fi

    if [ -e "$dest" ] || [ -L "$dest" ]; then
        backup="$stage/prev"
        mv "$dest" "$backup"
    fi
    mv "$new_bundle" "$dest"
    committed=1
    mkdir -p "$BIN_DIR"
    ln -sfn "$target_bin" "$BIN_DIR/rnago"
    printf '\nInstalled rnago:\n'
    printf '  %s %s\n' "$label" "$dest"
    printf '  CLI command: %s/rnago\n' "$BIN_DIR"

    case ":$orig_path:" in
        *":$BIN_DIR:"*) ;;
        *) printf '  Note: add %s to PATH (e.g. export PATH="%s:$PATH")\n' "$BIN_DIR" "$BIN_DIR" ;;
    esac
}

main "$@"
