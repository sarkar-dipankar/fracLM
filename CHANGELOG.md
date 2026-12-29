# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Hierarchical lossy codebook model (`HierarchicalCodebookModel`) that encodes token streams at several levels of abstraction and predicts upcoming tokens.
- Simple tokenizer, data loading, trainer and command-line entry point (`scripts/main.py`) with `train`, `generate` and `evaluate` modes.
- Benchmarks, example demos and a test suite.
- MIT `LICENSE` file for the licence the README already stated.

### Changed

- Dropped unused `requests` and `beautifulsoup4` dependencies. Moved matplotlib to the dev group and added pytest there (#8).
- Debug prints replaced with configurable logging.
- More reliable codebook index handling and evaluation that no longer shares state with the training model.

### Fixed

- `--mode evaluate` uses the saved tokenizer and reports missing input instead of creating a sample (#3).
- Restore numeric transition indices when loading a saved model.
- Preserve transition targets after pruning and predict through full context windows.
- README setup and usage commands match the repository layout (#6).

### Security

- Pattern hashing uses SHA-256 instead of MD5.

[Unreleased]: https://github.com/sarkar-dipankar/fracLM/commits/main
