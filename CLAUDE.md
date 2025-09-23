# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

FracLM is a hierarchical lossy codebook model for sequence prediction. It implements a multi-layer architecture that captures patterns at different levels of abstraction, from character-level to high-level sequences, using explicit pattern recognition rather than neural networks.

## Development Commands

### Environment Setup
```bash
# Install dependencies with Poetry
poetry install

# Activate virtual environment
poetry shell
```

### Running Tests
```bash
# Run all tests
python -m pytest tests/

# Run specific test file
python -m pytest tests/test_model.py

# Run single test
python -m pytest tests/test_model.py::TestHierarchicalCodebookModel::test_basic_initialization

# Run tests with verbose output
python -m pytest tests/ -v

# Run comprehensive integration tests
python tests/test_comprehensive.py
```

### Running Examples and Benchmarks
```bash
# Basic text pattern demo
cd examples && python demo_text.py

# Working demo with Alice corpus
cd examples && python working_demo.py

# Performance benchmarks
cd benchmarks && python final_demo.py
cd benchmarks && python simple_benchmark.py
```

### CLI Usage
```bash
# Training
cd scripts && python main.py --mode train --data_path ../data/input.txt --save_dir ../models/my_model

# Text generation
cd scripts && python main.py --mode generate --model_path ../models/my_model/final_model --gen_seed "The " --gen_length 100

# Evaluation
cd scripts && python main.py --mode evaluate --model_path ../models/my_model/final_model
```

## Core Architecture

### Hierarchical Structure
The model consists of multiple layers (typically 2-3) where:
- **Layer 0 (bottom)**: Processes raw tokens, learns character-level patterns
- **Layer 1+ (higher)**: Learn increasingly abstract patterns from lower layers
- **Information flows upward** during encoding (pattern recognition)
- **Predictions flow downward** during generation (context constraining)

### Key Components

1. **HierarchicalCodebookModel** (`fraclm/model.py`): Main model class
   - Manages multiple codebook layers
   - Handles token encoding and prediction
   - Coordinates information flow between layers

2. **Codebook** (`fraclm/codebook.py`): Pattern storage and matching
   - **CodebookEntry**: Stores pattern, frequency, transitions
   - **ContextWindow**: Maintains sliding window of recent tokens
   - Uses SHA-256 hashing for pattern security

3. **CodebookTrainer** (`fraclm/trainer.py`): Training orchestration
   - Batch processing and evaluation
   - Performance monitoring
   - Model checkpointing

4. **SimpleTokenizer** (`fraclm/data.py`): Text preprocessing
   - Character-level tokenization
   - Vocabulary management
   - Handles unknown tokens with `<UNK>`

5. **PerformanceMonitor** (`fraclm/utils.py`): Performance tracking
   - Memory usage monitoring
   - Timing decorators
   - Batch processing utilities

### Data Flow
1. **Encoding**: Tokens → Layer 0 → Layer 1+ (pattern recognition flows upward)
2. **Prediction**: Context flows downward through layers to constrain predictions
3. **Learning**: Codebooks update based on observed patterns and transitions

### Pattern Matching Logic
- Each layer learns patterns of specific lengths (`pattern_lengths`)
- Patterns are sequences of indices from the previous layer
- Exact pattern matching using hash-based lookup
- Transition probabilities track pattern sequence relationships
- Context windows maintain recent history for pattern formation

## File Organization

- `fraclm/`: Core library implementation
- `examples/`: Usage demonstrations (start here for understanding)
- `benchmarks/`: Performance testing on larger datasets
- `tests/`: Comprehensive test suite (57 tests covering edge cases)
- `scripts/`: CLI interface and utilities
- `data/`: Training corpora (Alice in Wonderland included)
- `models/`: Saved model artifacts

## Key Implementation Details

### Pattern Learning
- Patterns are learned online as tokens are processed
- Each codebook entry tracks frequency and transition probabilities
- Similar patterns can be merged based on similarity thresholds
- Rarely used entries are pruned to maintain efficiency

### Memory Management
- Deep copying used for state isolation during evaluation
- Context windows use circular buffers for efficiency
- Codebook sizes are configurable per layer
- Built-in memory monitoring and profiling tools

### State Consistency
- Model state is carefully managed to prevent corruption
- Safe index rebuilding when codebooks are modified
- Comprehensive input validation throughout the pipeline
- Extensive error handling and logging

## Testing Strategy

The test suite covers:
- **Unit tests**: Individual component functionality
- **Integration tests**: Multi-component interactions
- **Edge cases**: Boundary conditions and error scenarios
- **Performance tests**: Memory usage and timing validation
- **End-to-end tests**: Complete training and generation workflows

All tests use realistic data and validate both correctness and performance characteristics.