# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [1.0.4] - 2026-12-31

### Security

- pyarrow moves from 18.1 to 26.0.1. Versions below 26.0.1 have a memory-safety hole in the Brotli decoder
  (CVE-2026-111497, GHSA-9v8h-qqgm-4m35) that a crafted Parquet file can reach. The project reads only the files it
  generates itself, and its results are the same as before. To update, run `pip install -r requirements.txt` again.

## [1.0.3] - 2026-11-27

### Changed

- The README language switch is a flag at the end of the badge row (the Polish flag in `README.md`, the British
  flag in `READMEPL.md`) instead of the English | Polski line under the title; `tests/test_readme_flag.py` keeps
  it there.

## [1.0.2] - 2026-11-27

### Added

- A Polish version of the README (`READMEPL.md`) with an English | Polski link under the title of both files.

## [1.0.1] - 2026-11-27

### Added

- README section "Why these tools": what each key tool does in the project, why it fits how the data is read and
  rebuilt from a fresh clone, and which alternative was considered and why it was dropped.

### Fixed

- The version in `pyproject.toml` and in the package now follows the releases (both still said 0.1.0).

## [1.0.0] - 2026-11-25

### Added

- Daily anomaly check of the fictional shop Lumo (Data-Generator v1.7.1, 2021-2024): expected values from a Poisson
  regression fitted only on the past, daily and 7-day z-scores on 112 segments and five metrics, thresholds chosen on
  a second seed.
- Injected scenarios of nine kinds with their exact impact, and grading against them and `anomaly_data`.
- Breakdown of every anomaly into causes in PLN that add up to the grosz (margin bridge, LMDI for volume).
- A one-sentence note for the manager on every anomaly, built from the computed facts, every number checked by
  code.
- Dash + Mantine app in the portfolio look: anomaly timeline, cause bridge, note and answer key.
- README as a case study in English, with an animated hero of the app (light and dark) and four charts.

[1.0.2]: https://github.com/tlabedzki/Sales-Anomalies/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/tlabedzki/Sales-Anomalies/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/tlabedzki/Sales-Anomalies/releases/tag/v1.0.0
