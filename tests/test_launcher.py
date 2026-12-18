"""Tests of the launcher for bundled copies. They need no model, only a Bash shell."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.skipif(not os.path.exists("/bin/bash"), reason="needs the Bash shell")
LAUNCHER = Path(__file__).resolve().parents[1] / "scripts" / "launcher"
INSTALLER = Path(__file__).resolve().parents[1] / "install.sh"


def bundled(tmp_path, *, with_lib=False):
    """A directory shaped like a bundled copy whose interpreter echoes env and arguments."""
    (tmp_path / "site").mkdir(parents=True)
    (tmp_path / "python" / "bin").mkdir(parents=True)
    if with_lib:
        (tmp_path / "lib").mkdir()
    interpreter = tmp_path / "python" / "bin" / "python3"
    interpreter.write_text(
        '#!/bin/sh\n'
        'echo "PYTHONPATH=$PYTHONPATH"\n'
        'echo "PYTHONHOME=${PYTHONHOME-unset}"\n'
        'echo "PYTHONSAFEPATH=${PYTHONSAFEPATH-unset}"\n'
        'echo "RNET=$RNAGO_RNET_DIR"\n'
        'echo "LOOKUP=${RNAGO_LOOKUP-unset}"\n'
        'echo "LIB=${RNAGO_LIBRARY_PATH-unset}"\n'
        'for argument; do echo "argument $argument"; done\n',
        encoding="utf-8",
    )
    interpreter.chmod(0o755)
    script = tmp_path / "bin" / "rnago"
    script.parent.mkdir(parents=True, exist_ok=True)
    script.write_text(LAUNCHER.read_text(encoding="utf-8"), encoding="utf-8")
    script.chmod(0o755)
    return script


def start(script, *arguments):
    """Run the launcher with foreign environment variables set."""
    foreign = {
        "RNAGO_RNET_DIR": "/elsewhere", "RNAGO_LOOKUP": "/elsewhere",
        "PYTHONPATH": "/elsewhere", "PYTHONHOME": "/elsewhere",
        "PYTHONPLATLIBDIR": "lib64", "PYTHONWARNINGS": "error", "CDPATH": ".",
    }
    return subprocess.run(["/bin/bash", str(script), *arguments], capture_output=True, text=True,
                          env={**os.environ, **foreign})


def test_the_launcher_passes_arguments_and_sanitizes_env(tmp_path):
    root = tmp_path.resolve()
    done = start(bundled(root), "predict", "--input", "a.fa")
    assert done.returncode == 0
    lines = done.stdout.splitlines()
    assert lines[:6] == [
        f"PYTHONPATH={root}/site", "PYTHONHOME=unset", "PYTHONSAFEPATH=1",
        f"RNET={root}/ribonanzanet-ss", "LOOKUP=unset", "LIB=unset",
    ]
    assert lines[6:] == ["argument -P", "argument -m", "argument rnago.cli",
                         "argument predict", "argument --input", "argument a.fa"]


def test_the_launcher_exports_linux_lib_and_handles_spaces(tmp_path):
    root = (tmp_path / "my rnago copy").resolve()
    done = start(bundled(root, with_lib=True), "--version")
    assert done.returncode == 0
    lines = done.stdout.splitlines()
    assert lines[0] == f"PYTHONPATH={root}/site" and lines[5] == f"LIB={root}/lib"
    assert lines[-1] == "argument --version"


def test_the_launcher_handles_macos_app_defaults_and_cli_args(tmp_path):
    """The executable lies in Contents/MacOS and the resources in Contents/Resources."""
    script = bundled(tmp_path / "rnago.app" / "Contents" / "Resources")
    placed = tmp_path / "rnago.app" / "Contents" / "MacOS" / "rnago"
    placed.parent.mkdir(parents=True)
    shutil.copy(script, placed)
    for arguments in ((), ("-psn_0_123456",)):
        done = start(placed, *arguments)
        assert done.returncode == 0 and done.stdout.splitlines()[-1] == "argument app"
    # Explicit CLI arguments (including an explicit empty string) are forwarded, not replaced by `app`.
    done = start(placed, "doctor", "--strict")
    assert done.returncode == 0 and done.stdout.splitlines()[-2:] == ["argument doctor", "argument --strict"]
    done_empty = start(placed, "")
    assert done_empty.returncode == 0 and done_empty.stdout.splitlines()[-1] == "argument "


def test_the_linux_launcher_shows_help_without_arguments(tmp_path):
    done = start(bundled(tmp_path))
    assert done.returncode == 0 and done.stdout.splitlines()[-1] == "argument --help"


def test_the_launcher_refuses_a_setup_of_a_copy(tmp_path):
    done = start(bundled(tmp_path), "setup")
    assert done.returncode == 1 and "already includes its resources" in done.stderr


def test_the_launcher_refuses_to_run_outside_its_copy(tmp_path):
    orphan = tmp_path / "orphan"
    orphan.write_text(LAUNCHER.read_text(encoding="utf-8"), encoding="utf-8")
    done = subprocess.run(["/bin/bash", str(orphan)], capture_output=True, text=True)
    assert done.returncode == 1 and "must stay inside its copy" in done.stderr


def test_the_launcher_works_through_absolute_and_relative_symlinks(tmp_path):
    root = (tmp_path / "copy").resolve()
    script = bundled(root)
    abs_link = tmp_path / "abs-link"
    abs_link.symlink_to(script)
    rel_link = tmp_path / "rel-link"
    rel_link.symlink_to(Path("copy") / "bin" / "rnago")
    for link in (abs_link, rel_link):
        done = start(link, "--version")
        assert done.returncode == 0
        lines = done.stdout.splitlines()
        assert lines[0] == f"PYTHONPATH={root}/site" and lines[-1] == "argument --version"


@pytest.mark.parametrize("platform_str,rel_dest,rel_bin", [
    ("Darwin arm64", "Applications/rnago.app", "Contents/MacOS/rnago"),
    ("Linux x86_64", ".local/share/rnago", "bin/rnago"),
])
def test_installer_stages_replaces_and_links_offline(tmp_path, platform_str, rel_dest, rel_bin):
    home = tmp_path / "home"
    home.mkdir()
    shims = tmp_path / "shims"
    shims.mkdir()
    for name, body in (
        ("uname", f'#!/bin/sh\necho "{platform_str}"\n'),
        ("uv", "#!/bin/sh\nexit 0\n"),
        ("curl", "#!/bin/sh\nexit 0\n"),
    ):
        p = shims / name
        p.write_text(body, encoding="utf-8")
        p.chmod(0o755)
    src = tmp_path / "src"
    (src / "scripts").mkdir(parents=True)
    # Mock build.sh producing either a macOS .app bundle or a Linux .tar.gz archive.
    (src / "scripts" / "build.sh").write_text(
        '#!/bin/bash\nset -euo pipefail\nout=$1\n'
        'if [[ $out == *.tar.gz ]]; then\n'
        '  w=$(mktemp -d)\n  mkdir -p "$w/rnago/bin"\n  printf "#!/bin/sh\\necho ok\\n" > "$w/rnago/bin/rnago"\n'
        '  chmod +x "$w/rnago/bin/rnago"\n  tar -C "$w" -czf "$out" rnago\n  rm -rf "$w"\n'
        'else\n'
        '  mkdir -p "$out/Contents/MacOS"\n  printf "#!/bin/sh\\necho ok\\n" > "$out/Contents/MacOS/rnago"\n'
        '  chmod +x "$out/Contents/MacOS/rnago"\n'
        'fi\n',
        encoding="utf-8",
    )
    env = {**os.environ, "HOME": f"{home}/", "PATH": f"{shims}:/usr/bin:/bin", "RNAGO_INSTALL_SRC": str(src)}
    env.pop("RNAGO_DEST", None)
    env.pop("BASH_ENV", None)

    # Fresh install + upgrade over existing destination (including trailing slash on HOME).
    dest = home / rel_dest
    for _ in range(2):
        done = subprocess.run(["/bin/sh", str(INSTALLER)], capture_output=True, text=True, env=env)
        assert done.returncode == 0, done.stderr
        assert (dest / rel_bin).is_file()
        assert (home / ".local/bin/rnago").resolve() == (dest / rel_bin).resolve()
        assert "Note: add " in done.stdout and ".local/bin" in done.stdout

    # When ~/.local/bin is already on PATH, no PATH reminder is printed.
    done_on_path = subprocess.run(
        ["/bin/sh", str(INSTALLER)], capture_output=True, text=True,
        env={**env, "PATH": f"{home}/.local/bin:{env['PATH']}"},
    )
    assert done_on_path.returncode == 0 and "Note: add " not in done_on_path.stdout

    # Unsafe destinations (including ~/.local, ~/.local/bin, //, :, embedded ..) are rejected without touching disk.
    for bad in ("relative/path", "/", str(home), f"{home}/.local", f"{home}/.local/bin",
                f"{home}/.local/bin/rnago", f"{home}//rnago", f"{home}/rnago:1",
                f"{home}/foo/..", f"{home}/a/../b"):
        done = subprocess.run(["/bin/sh", str(INSTALLER)], capture_output=True, text=True,
                              env={**env, "RNAGO_DEST": bad})
        assert done.returncode == 1 and "RNAGO_DEST" in done.stderr, (bad, done.stderr)
