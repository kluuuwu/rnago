# Third-party components

The [GNU AGPL v3 or later](LICENSE) (`AGPL-3.0-or-later`) covers rnago's code.
The models, programs, data and libraries it uses retain their own terms.

## Components

| Component | Source and version | License or terms |
|---|---|---|
| RibonanzaNet-SS weights | [MultiMolecule conversion](https://huggingface.co/multimolecule/ribonanzanet-ss/tree/2138cc88793d0cf1601dbd336c9682ee52fcf55c), revision `2138cc88` | `AGPL-3.0-or-later` as declared by MultiMolecule. The [original code](https://github.com/Shujun-He/RibonanzaNet) is `MIT`-licensed. |
| MultiMolecule | [Python library](https://pypi.org/project/multimolecule/0.2.3/), 0.2.3 | `AGPL-3.0-or-later`; see the [license FAQ](https://huggingface.co/multimolecule/ribonanzanet-ss/blob/main/license-faq.md). |
| RNAformer | [Source](https://github.com/automl/RNAformer/tree/196e7dea01e5446cfbcb9e9b594cd10a8b537372), commit `196e7de`; [32M bpRNA checkpoint](https://ml.informatik.uni-freiburg.de/research-artifacts/RNAformer/models/RNAformer_32M_state_dict_bprna.pth) | `Apache-2.0` for the code. No separate redistribution license identified for the checkpoint. |
| RNAstructure | [Bioconda](https://bioconda.github.io/recipes/rnastructure/README.html), 6.6 | `GPL-2.0-only` |
| Infernal | [Bioconda](https://bioconda.github.io/recipes/infernal/README.html), 1.1.5 | `BSD-3-Clause` |
| Rfam covariance models | [EMBL-EBI](https://ftp.ebi.ac.uk/pub/databases/Rfam/15.1/), 15.1 | `CC0-1.0` |
| Linux `libgcc` and `libstdc++` | [conda-forge](https://anaconda.org/conda-forge/libstdcxx), GCC 14.4.0 | `GPL-3.0-or-later WITH GCC-exception-3.1` |

rnago calls RNAstructure and Infernal as separate programs. Python dependencies,
including PyTorch, Transformers and pywebview, have their own licenses. Private
desktop builds also bundle a standalone CPython 3.12 runtime and, on Linux, Qt and
its Python bindings; consult the installed packages for the applicable terms.

## Known structures

The bundled known-structure table contains sequences and base pairs derived from
[Protein Data Bank](https://www.wwpdb.org/) entries collected by
[RNA3DB](https://github.com/marcellszi/rna3db). DSSR was used to identify pairs.
The table contains neither the coordinate files nor the DSSR program.

## Redistribution

The [build script](DEVELOPMENT.md#private-desktop-builds) is for private use;
the bundles it produces include the RNAformer checkpoint, which requires permission
from its authors before redistribution. Before distributing any bundle, check the
terms for every included component, preserve required notices and licenses and meet
applicable source-code and relinking obligations. The bundled rnago license and this
summary alone do not satisfy those requirements.
