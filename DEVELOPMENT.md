# Development

## Tests

Follow the [installation steps](README.md#install) through virtual environment
activation and the Linux CPU PyTorch step. From the repository root, install in
editable mode:

```sh
python -m pip install -e ".[test,app]"
python -m pytest
```

The default suite excludes real-resource checks and needs no model downloads. It also
runs [`tests/viewer.js`](tests/viewer.js) against all 2,309 entries in the bundled
known-structure table (requires Node.js; skipped otherwise).

To exercise the real models with [`tests/data/sequences.fa`](tests/data/sequences.fa),
run the opt-in checks after setup. They compare all 10 predictions (five sequences,
with and without family search) against [`tests/data/predictions.json`](tests/data/predictions.json),
recorded on Linux `x86_64` CPU:

```sh
rnago setup
rnago doctor --strict
python -m pytest -m resources
```

A difference indicates a mismatched resource file, a different dependency version or
floating-point variation on another processor. After an intentional change that alters
predictions, regenerate `tests/data/predictions.json` with `python tests/test_with_models.py`
and review the diff.

## Private desktop builds

Build on the target platform from the repository root. The build script needs
[uv](https://docs.astral.sh/uv/), internet access and the full Rfam database. If
necessary, export `RNAGO_RFAM_ARCHIVE` as described in [Install](README.md#install)
before building. Use an absolute destination path that does not exist yet (defaults to
`~/Applications/rnago.app` on macOS or `~/rnago-Linux.tar.gz` on Linux):

```sh
bash scripts/build.sh                                # default destination for this OS
bash scripts/build.sh "$HOME/Applications/rnago.app" # macOS on Apple Silicon
bash scripts/build.sh "$HOME/rnago-Linux.tar.gz"     # Linux on x86_64
```

Both bundles include Python, dependencies, models, external programs and Rfam. Their
launcher clears any `RNAGO_*` environment variables so a bundle always uses its own
embedded resources. Review [redistribution restrictions](THIRD_PARTY.md#redistribution)
before sharing.

- **macOS:** Open `rnago.app` or run `~/Applications/rnago.app/Contents/MacOS/rnago --help`.
  Because the bundle is unsigned, clear quarantine on a downloaded copy with
  `xattr -dr com.apple.quarantine /path/to/rnago.app` or use **Open Anyway** in macOS
  Privacy & Security settings.
- **Linux:** Extract the archive and run `rnago/bin/rnago app` (running `rnago/bin/rnago`
  without arguments shows `--help`). Qt is bundled, but the window still needs a display
  and Qt's system libraries.

## Resource paths

`RNAGO_CONFIG` selects a configuration file (default `~/.config/rnago/config.json`).
Environment variables override JSON keys (for example, `RNAGO_RNET_DIR` overrides
`rnet_dir`). Set environment variables before starting `rnago` or importing `rnago.config`.

| Variable | Path |
|---|---|
| `RNAGO_RNET_DIR` | RibonanzaNet-SS directory in MultiMolecule format |
| `RNAGO_RNAFORMER_DIR` | Checkpoint prefix `models/RNAformer_32M` inside the RNAformer source tree (`*_state_dict_bprna.pth`, `*_config_bprna.yml` and `RNAformer/` two directories up) |
| `RNAGO_RNAFORMER_PYTHON` | Interpreter for RNAformer (defaults to rnago's interpreter) |
| `RNAGO_RNASTRUCTURE_EXE` | Directory containing `partition` and `ProbabilityPlot` |
| `RNAGO_DATAPATH` | RNAstructure data tables directory |
| `RNAGO_LIBRARY_PATH` | Linux shared library directory for RNAstructure |
| `RNAGO_RFAM_CM` | Uncompressed `Rfam.cm` indexed with `cmpress` |
| `RNAGO_INFERNAL_BIN` | Directory containing `cmscan`, `cmalign` and `cmfetch` (otherwise searched on `PATH`) |
| `RNAGO_LOOKUP` | Known-structure table (bundled by default) |

[`rnago/resources.py`](rnago/resources.py) lists download URLs, sizes and SHA-256
digests. Setup records installed sources in `sources.json` in the resource directory.
