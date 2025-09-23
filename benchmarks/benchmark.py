#!/usr/bin/env python
"""
Comprehensive benchmark of FracLM on Alice in Wonderland corpus.
"""

import time
import os
import logging
import re
from typing import List, Dict, Any

from fraclm import (
    HierarchicalCodebookModel,
    CodebookTrainer,
    SimpleTokenizer,
    DataProcessor,
    PerformanceMonitor,
    log_memory_usage
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def clean_text(text: str) -> str:
    """Clean the Project Gutenberg text."""
    # Remove the header and footer
    lines = text.split('\n')

    start_idx = 0
    end_idx = len(lines)

    # Find start of actual content
    for i, line in enumerate(lines):
        if "CHAPTER I" in line:
            start_idx = i
            break

    # Find end of content (before "THE END" or similar)
    for i in range(len(lines) - 1, -1, -1):
        if "THE END" in line or "*** END OF" in lines[i]:
            end_idx = i
            break

    # Extract main content
    content_lines = lines[start_idx:end_idx]
    text = '\n'.join(content_lines)

    # Basic cleaning
    # Remove excessive whitespace
    text = re.sub(r'\n\s*\n', '\n\n', text)  # Max 2 newlines
    text = re.sub(r'[ \t]+', ' ', text)       # Normalize spaces

    # Remove illustration markers
    text = re.sub(r'\[Illustration[^\]]*\]', '', text)

    return text.strip()

def load_and_prepare_corpus() -> tuple:
    """Load and prepare the Alice corpus."""
    logger.info("Loading Alice in Wonderland corpus...")

    with open('../data/alice.txt', 'r', encoding='utf-8') as f:
        raw_text = f.read()

    logger.info(f"Raw text: {len(raw_text)} characters")

    # Clean the text
    cleaned_text = clean_text(raw_text)

    logger.info(f"Cleaned text: {len(cleaned_text)} characters")

    # Take first part for training (about 50KB for reasonable training time)
    train_text = cleaned_text[:50000]

    logger.info(f"Training text: {len(train_text)} characters")
    logger.info(f"Preview: {train_text[:200]}...")

    return train_text

def benchmark_model_configurations():
    """Benchmark different model configurations."""
    logger.info("=== Model Configuration Benchmark ===")

    train_text = load_and_prepare_corpus()

    # Test different configurations
    configs = [
        {
            "name": "Small (2 layers)",
            "num_layers": 2,
            "pattern_lengths": [4, 3],
            "context_sizes": [16, 8],
            "codebook_sizes": [256, 128]
        },
        {
            "name": "Medium (3 layers)",
            "num_layers": 3,
            "pattern_lengths": [6, 4, 3],
            "context_sizes": [24, 16, 8],
            "codebook_sizes": [512, 256, 128]
        },
        {
            "name": "Large (3 layers, bigger)",
            "num_layers": 3,
            "pattern_lengths": [8, 6, 4],
            "context_sizes": [32, 24, 16],
            "codebook_sizes": [1024, 512, 256]
        }
    ]

    results = []

    for config in configs:
        logger.info(f"\n--- Testing {config['name']} ---")

        with PerformanceMonitor(f"Config: {config['name']}", log_memory=True):
            result = benchmark_single_config(train_text, config)
            results.append(result)

    # Print comparison
    logger.info("\n=== BENCHMARK RESULTS ===")
    logger.info(f"{'Configuration':<20} {'Train Time':<12} {'Accuracy':<10} {'Perplexity':<12} {'Memory':<10}")
    logger.info("-" * 80)

    for result in results:
        perp_str = f"{result['perplexity']:.2f}" if result['perplexity'] < 1000 else "High"
        logger.info(f"{result['name']:<20} {result['train_time']:<11.2f}s {result['accuracy']:<9.4f} "
                   f"{perp_str:<11} {result['memory_mb']:<9.1f}MB")

    return results

def benchmark_single_config(train_text: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """Benchmark a single model configuration."""

    # Create tokenizer
    tokenizer = SimpleTokenizer(vocab_size=256)
    tokenizer.fit([train_text], min_freq=2)

    logger.info(f"Vocabulary size: {len(tokenizer.char_to_token)}")

    # Prepare data
    processor = DataProcessor(tokenizer)
    train_tokens, eval_tokens = processor.prepare_data(
        [train_text],
        train_ratio=0.85,  # 85% train, 15% eval
        shuffle=False      # Keep text order for better learning
    )

    logger.info(f"Train tokens: {len(train_tokens)}, Eval tokens: {len(eval_tokens)}")

    # Create model
    model = HierarchicalCodebookModel(
        num_layers=config['num_layers'],
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=config['pattern_lengths'],
        context_sizes=config['context_sizes'],
        codebook_sizes=config['codebook_sizes']
    )

    # Training
    start_time = time.time()

    trainer = CodebookTrainer(
        model=model,
        update_interval=2000,  # Update codebooks every 2K tokens
        eval_interval=10000,   # Evaluate every 10K tokens
        verbose=False          # Reduce log spam
    )

    # Train with limited tokens for reasonable time
    train_subset = train_tokens[:20000]  # First 20K tokens
    eval_subset = eval_tokens[:2000]     # First 2K eval tokens

    train_stats = trainer.train_on_data(
        train_subset,
        num_epochs=1,
        eval_data=eval_subset
    )

    train_time = time.time() - start_time

    # Final evaluation
    eval_results = trainer.evaluate(eval_subset)

    # Get model stats
    model_stats = model.get_stats()

    # Memory usage (rough estimate)
    memory_mb = sum(len(cb.entries) for cb in model.codebooks) * 0.001  # Rough estimate

    logger.info(f"Result: tokens={model_stats['tokens_processed']}, "
                f"accuracy={eval_results['accuracy']:.4f}, perplexity={eval_results['perplexity']:.2f}")
    logger.info(f"Codebook sizes: {[len(cb.entries) for cb in model.codebooks]}")

    return {
        'name': config['name'],
        'train_time': train_time,
        'accuracy': eval_results['accuracy'],
        'perplexity': eval_results['perplexity'],
        'memory_mb': memory_mb,
        'tokens_processed': model_stats['tokens_processed'],
        'codebook_sizes': [len(cb.entries) for cb in model.codebooks],
        'top_k_accuracy': eval_results['top_k_accuracy']
    }

def benchmark_text_generation():
    """Benchmark text generation quality."""
    logger.info("\n=== Text Generation Benchmark ===")

    train_text = load_and_prepare_corpus()

    # Train a good model for generation
    tokenizer = SimpleTokenizer(vocab_size=256)
    tokenizer.fit([train_text], min_freq=2)

    processor = DataProcessor(tokenizer)
    train_tokens, _ = processor.prepare_data([train_text], train_ratio=1.0, shuffle=False)

    # Medium-sized model for generation
    model = HierarchicalCodebookModel(
        num_layers=3,
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=[6, 4, 3],
        context_sizes=[24, 16, 8],
        codebook_sizes=[512, 256, 128]
    )

    logger.info("Training model for generation...")

    # Train on more data for better generation
    train_subset = train_tokens[:30000]

    with PerformanceMonitor("Generation model training", log_memory=True):
        for token in train_subset:
            model.encode_token(token)

    # Test generation with various prompts
    test_prompts = [
        "Alice",
        "The Queen",
        "Down the",
        "Once upon",
        "She was"
    ]

    logger.info("\nGeneration Results:")
    logger.info("-" * 50)

    for prompt in test_prompts:
        generated = generate_text_simple(model, tokenizer, prompt, length=50)
        logger.info(f"Prompt: '{prompt}'")
        logger.info(f"Generated: '{generated}'")
        logger.info("")

def generate_text_simple(model, tokenizer, seed_text: str, length: int = 50) -> str:
    """Simple text generation from the trained model."""

    # Create a fresh model for generation
    gen_model = HierarchicalCodebookModel(
        num_layers=model.num_layers,
        vocab_size=model.vocab_size,
        pattern_lengths=model.pattern_lengths
    )

    # Copy the trained codebooks
    for i in range(model.num_layers):
        gen_model.codebooks[i] = model.codebooks[i]

    # Encode the seed
    seed_tokens = tokenizer.encode(seed_text)
    for token in seed_tokens:
        gen_model.encode_token(token)

    generated = seed_text

    for _ in range(length):
        # Get current pattern
        current_pattern = gen_model.contexts[0].get_pattern(gen_model.pattern_lengths[0])

        if current_pattern:
            # Find matching entry
            best_next_token = None
            best_prob = 0

            for entry in gen_model.codebooks[0].entries:
                if entry.pattern == current_pattern and entry.transitions:
                    for next_idx, prob in entry.transitions.items():
                        if (next_idx < len(gen_model.codebooks[0].entries) and
                            prob > best_prob):
                            next_entry = gen_model.codebooks[0].entries[next_idx]
                            if next_entry.pattern:
                                # Get the last token of the next pattern
                                best_next_token = next_entry.pattern[-1]
                                best_prob = prob

            if best_next_token is not None:
                next_char = tokenizer.decode([best_next_token])
                generated += next_char
                gen_model.encode_token(best_next_token)

                # Stop at sentence end
                if next_char in '.!?':
                    break
            else:
                break
        else:
            break

    return generated

def main():
    """Run the complete benchmark suite."""
    logger.info("Starting FracLM Benchmark on Alice in Wonderland")
    log_memory_usage("Start")

    # Configuration benchmark
    config_results = benchmark_model_configurations()

    # Text generation benchmark
    benchmark_text_generation()

    log_memory_usage("End")
    logger.info("Benchmark complete!")

if __name__ == "__main__":
    main()