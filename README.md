# rnago

rnago (v1.6.0) predicts and draws RNA secondary structures locally on your computer.
Use the desktop window for interactive exploration, the command line for batch files,
or the Python API. Internet access is needed once during installation and setup;
predictions and Rfam family searches then run offline on CPU (CUDA is used when
available).

## Install

Requires **macOS on Apple Silicon** or **Linux on x86_64**.

### Quick install (recommended, CPU)

```sh
curl -fsSL https://raw.githubusercontent.com/kluuuwu/rnago/main/install.sh | sh
```

This builds a self-contained local installation (Python, dependencies, models, external
programs and Rfam fetched directly from their upstream publishers)—`~/Applications/rnago.app`
on macOS or `~/.local/share/rnago` on Linux—and links `rnago` into `~/.local/bin`.

### Manual install (CUDA GPU, CLI-only or development)

Requires Python 3.11–3.13 (3.12 recommended). On Linux, the desktop window (`app` extra,
`pywebview[qt]`) also needs a graphical display and Qt's system libraries.

```sh
git clone https://github.com/kluuuwu/rnago.git
cd rnago
python3 -m venv .venv
source .venv/bin/activate

# Linux CPU only: install CPU PyTorch first (skip to use CUDA).
if [ "$(uname -s)" = Linux ]; then
    python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
fi

python -m pip install ".[app]"   # or `python -m pip install .` for CLI/Python only
rnago setup                      # downloads & SHA-256-verifies models, programs and Rfam into ./resources
rnago doctor --strict
```

Use `rnago setup --dir /path/to/resources` for another resource location; paths are
written to `~/.config/rnago/config.json` (existing files are left untouched). If the
Rfam server refuses connections during either install method, download
[Rfam.cm.gz (Rfam 15.1)](https://ftp.ebi.ac.uk/pub/databases/Rfam/15.1/Rfam.cm.gz) and pass
`RNAGO_RFAM_ARCHIVE=/path/to/Rfam.cm.gz` (for example,
`RNAGO_RFAM_ARCHIVE=/path/to/Rfam.cm.gz rnago setup`).

## Usage

### Desktop

```sh
rnago app                  # default model limit: 3,000 nt (raise up to 10,000 with --max-length)
```

Paste a sequence or single FASTA record and click **Predict** (or press `Cmd/Ctrl+Enter`).
Switch between **Structure** (stem-loop layout with dashed crossing pairs) and **Arcs**
(linear arc diagram, default above 600 nt or when at least a third of pairs cross).

### Command line

```sh
rnago predict tests/data/sequences.fa                             # JSON to stdout
rnago predict tests/data/sequences.fa -o results.json --html drawings/
rnago predict tests/data/sequences.fa -o models.json --no-lookup --no-family
printf '>hairpin\nGGGAAACCCUUU\n' | rnago predict -               # FASTA from stdin
```

Accepts FASTA (`.fa`, `.fasta`, `.fna`), CSV (`sequence` and optional `id` columns) or
`-` for stdin (FASTA or CSV). `--html DIR` writes one self-contained HTML drawing per successful
prediction. Exits with status 1 if any prediction or drawing fails.

### Python

```python
from rnago import RnaGo

with RnaGo() as model:
    result = model.predict("GGGAAACCCUUU", use_family=True, use_lookup=True)
    print(result["tier"], result["structure"], result["pairs"])
```

Reuse one `RnaGo` instance across sequences. Both exact lookup (`--no-lookup` /
`use_lookup=False`) and Rfam search (`--no-family` / `use_family=False`) are enabled
by default and can be toggled independently.

## Tiers and output

| Tier | Condition | Source |
|---|---|---|
| `K` | Exact match in bundled 2,309-sequence PDB table (up to 19,000 nt) | Stored experimental structure |
| `N` | 10–512 nt, no Rfam hit (or family search off) | Whole sequence, models alone |
| `F` | 10–512 nt, Rfam hit | Whole sequence, blended with forward-strand consensus pairs |
| `L` | 513–10,000 nt | 512-nt windows (256-nt stride); consensus pairs for LSU/SSU rRNA only |

Each result includes 1-based `pairs`, extended dot-bracket `structure`,
`pseudoknot_pairs`, `consensus_pairs`, `tier`, `family` (`blend_weight` is `null` if
pairs were not blended), `known_structure`, `models`, `windows`, `warnings` and
`version`. Tier `K` entries whose experimental structure has multi-partner nucleotides
also include `display_pairs` (the one-partner-per-base subset used for `structure` and
**Structure** view; `pairs` and **Arcs** retain every pair).

## Method and limitations

Input is uppercased with `T` → `U`; ambiguous IUPAC bases stay unpaired and skip exact
lookup. Each sequence or window up to 490 nt blends 0.6 RibonanzaNet-SS + 0.4 RNAformer;
491–512 nt blends 0.9 RibonanzaNet-SS + 0.1 RNAstructure. Canonical AU, GC and GU pairs (j - i ≥ 4) are decoded by greedy matching (≥ 0.5, crossings
allowed) followed by helix extension (≥ 2 stacked pairs ≥ 0.3). Model predictions cannot recover pairs
whose positions never share a 512-nt window, and accuracy on genuinely novel experimental
PDB folds is not established. Disable lookup when benchmarking.

See the [Technical report (PDF)](docs/technical_report.pdf) for benchmarks, ablations,
limitations and offline CPU memory measurements.

## Use of AI tools

AI coding and writing assistants were used during development of the rnago project and
its technical report. All AI-assisted code, documentation, analyses and figures were
audited and verified against primary outputs and tests before release.

## More information

- [Technical report (PDF)](docs/technical_report.pdf)
- [Development, tests, configuration and desktop builds](DEVELOPMENT.md)
- [Third-party components and redistribution terms](THIRD_PARTY.md)

rnago is licensed under the [GNU AGPL v3 or later](LICENSE).
