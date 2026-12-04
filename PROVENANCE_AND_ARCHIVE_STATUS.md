# Upstream provenance and artifact status

## Upstream code sources

- SoftCAM: <https://github.com/kdjoumessi/SoftCAM>
- Chen & Kuo SegRDNet: <https://github.com/chihchiehchen/Beyond-Classification-Elaborating-Network-Predictions-for-Better-Weakly-Supervised-Quantization>

The local directories are vendored source folders, not nested Git repositories.
They do not retain an upstream commit ID or a separate remote, so the exact
upstream revisions represented by these snapshots cannot be established from
the local Git metadata. Before reorganizing them, compare the files against the
upstream sources or otherwise identify the snapshot revisions, then preserve
that provenance alongside the separated `third_party/` directories.

Per the user's instruction, no license files are being added or changed at this
stage.

## Existing artifacts

The user reports that previous logs, outputs, papers, and deliverables have
already been moved outside this working repository. Those locations are not
known here, and this pass does not move or modify those external files. At the
time of this inventory, the project root contains no `logs/`, `deliverables/`,
`extras/`, `papers/`, or data folders to archive. The code folders and their
source/example assets remain in place.
