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

Previous logs, outputs, papers, and deliverables are in
`D:\MICCAI paper artifacts`. That directory was inspected read-only; no
external artifacts were moved or edited. It currently contains paper PDFs,
APTOS/ICH experiment logs, preparation notes and manifests, and other
deliverables. The project root contains no `logs/`, `deliverables/`, `extras/`,
`papers/`, or data folders to archive. Full prior logs and input datasets stay
outside the repository; the report includes a small, labeled summary of two
APTOS runs in `reports/prior_aptos_runs.json`.
