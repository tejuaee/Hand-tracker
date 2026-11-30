# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the
project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- GitHub Actions CI: Ruff lint + format check, mypy, and pytest with coverage on
  Linux and macOS for Python 3.10–3.12.
- `pip install -e ".[dev]"` extra with pytest, coverage, Ruff, mypy and pre-commit.
- Pre-commit hooks, including a Conventional Commits check on commit messages.
- MIT license, contributing guide, code of conduct, security policy, issue and
  PR templates.
- `py.typed` marker so downstream projects get type information.
- Tests for the frame pipeline, the ML classifier, the skeleton topology and the
  app's key bindings.

### Changed
- The library logs through `logging` instead of `print`, so host apps control output.
- The app's keyboard handling moved from a long `if/elif` chain into a key map.
- Minimum Python version is now 3.10 (3.9 reached end of life in October 2025).

### Removed
- `package.json` npm shortcuts, replaced by a `Makefile`.

## [0.1.0] - 2026-11-27

### Added
- Real-time hand tracking with MediaPipe HandLandmarker and a skeletal rig overlay.
- Stable hand IDs, One Euro smoothing, and normalized features.
- Rule-based and trained (scikit-learn) pose classifiers, debounced pose/hold
  events, swipes, and pinch press/release with hysteresis.
- `gestures.yaml` bindings for keys, clicks, scrolls and shell commands.
- Data recorder, trainer, replay-based regression clips and a benchmark.

[Unreleased]: https://github.com/tejuaee/Hand-tracker/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/tejuaee/Hand-tracker/releases/tag/v0.1.0
