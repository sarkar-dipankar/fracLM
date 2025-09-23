#!/usr/bin/env python
"""
Simple focused benchmark of FracLM on Alice in Wonderland.
"""

import time
import logging
import re

from fraclm import (
    HierarchicalCodebookModel,
    CodebookTrainer,
    SimpleTokenizer,
    DataProcessor
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def clean_alice_text():
    """Clean and prepare Alice text."""
    with open('../data/alice.txt', 'r', encoding='utf-8') as f:
        text = f.read()

    # Find the main content
    lines = text.split('\n')
    start_idx = 0
    for i, line in enumerate(lines):
        if "CHAPTER I" in line:
            start_idx = i
            break

    # Extract a good chunk of the story
    content = '\n'.join(lines[start_idx:start_idx+500])  # About 500 lines

    # Clean up
    content = re.sub(r'\[Illustration[^\]]*\]', '', content)
    content = re.sub(r'\n\s*\n', '\n\n', content)
    content = re.sub(r'[ \t]+', ' ', content)

    return content.strip()

def benchmark_alice():
    """Run focused benchmark on Alice."""
    logger.info("=== FracLM Alice in Wonderland Benchmark ===")

    # Prepare text
    text = clean_alice_text()
    logger.info(f"Text length: {len(text)} characters")
    logger.info(f"Preview: {text[:150]}...")

    # Create tokenizer
    tokenizer = SimpleTokenizer(vocab_size=200)
    tokenizer.fit([text], min_freq=3)  # Min freq 3 to reduce vocab

    logger.info(f"Vocabulary size: {len(tokenizer.char_to_token)}")

    # Prepare data
    processor = DataProcessor(tokenizer)
    train_tokens, eval_tokens = processor.prepare_data(
        [text],
        train_ratio=0.8,
        shuffle=False  # Keep order for story coherence
    )

    logger.info(f"Train tokens: {len(train_tokens)}, Eval tokens: {len(eval_tokens)}")

    # Test different model sizes
    configs = [
        {
            "name": "Tiny",
            "num_layers": 2,
            "pattern_lengths": [3, 2],
            "max_tokens": 5000
        },
        {
            "name": "Small",
            "num_layers": 2,
            "pattern_lengths": [4, 3],
            "max_tokens": 10000
        },
        {
            "name": "Medium",
            "num_layers": 3,
            "pattern_lengths": [5, 4, 3],
            "max_tokens": 15000
        }
    ]

    results = []

    for config in configs:
        logger.info(f"\n--- Testing {config['name']} Model ---")

        # Create model
        model = HierarchicalCodebookModel(
            num_layers=config['num_layers'],
            vocab_size=tokenizer.vocab_size,
            pattern_lengths=config['pattern_lengths']
        )

        # Train with limited tokens for reasonable speed
        train_subset = train_tokens[:config['max_tokens']]
        eval_subset = eval_tokens[:1000]  # 1K tokens for evaluation

        logger.info(f"Training on {len(train_subset)} tokens...")

        start_time = time.time()

        # Simple training - just encode tokens
        for i, token in enumerate(train_subset):
            model.encode_token(token)
            if (i + 1) % 2000 == 0:
                logger.info(f"  Processed {i + 1}/{len(train_subset)} tokens")

        train_time = time.time() - start_time

        # Simple evaluation
        logger.info("Evaluating...")
        trainer = CodebookTrainer(model, verbose=False)
        eval_results = trainer.evaluate(eval_subset[:500])  # Smaller eval for speed

        # Get model stats
        stats = model.get_stats()

        result = {
            'name': config['name'],
            'train_time': train_time,
            'accuracy': eval_results['accuracy'],
            'perplexity': eval_results['perplexity'],
            'tokens_processed': stats['tokens_processed'],
            'codebook_sizes': [len(cb.entries) for cb in model.codebooks],
            'pattern_hit_rate': stats['exact_match_rate_layer_0'] if 'exact_match_rate_layer_0' in stats else 0
        }

        results.append(result)

        logger.info(f"Results: {result}")

    # Summary
    logger.info("\n=== BENCHMARK SUMMARY ===")
    logger.info(f"{'Model':<10} {'Time':<8} {'Accuracy':<10} {'Perplexity':<12} {'Patterns':<10} {'Hit Rate':<10}")
    logger.info("-" * 70)

    for r in results:
        perp_str = f"{r['perplexity']:.1f}" if r['perplexity'] < 1000 else "High"
        logger.info(f"{r['name']:<10} {r['train_time']:<7.1f}s {r['accuracy']:<9.4f} "
                   f"{perp_str:<11} {sum(r['codebook_sizes']):<9} {r['pattern_hit_rate']:<9.3f}")

    # Test generation with best model
    logger.info("\n=== TEXT GENERATION TEST ===")
    best_model = None
    best_config = None

    # Use medium model for generation
    for i, config in enumerate(configs):
        if config['name'] == 'Medium':
            best_config = config
            best_model = HierarchicalCodebookModel(
                num_layers=config['num_layers'],
                vocab_size=tokenizer.vocab_size,
                pattern_lengths=config['pattern_lengths']
            )

            # Train it
            for token in train_tokens[:config['max_tokens']]:
                best_model.encode_token(token)
            break

    if best_model:
        test_prompts = ["Alice", "The Queen", "Down the rabbit"]

        for prompt in test_prompts:
            generated = generate_simple(best_model, tokenizer, prompt, 30)
            logger.info(f"'{prompt}' -> '{generated}'")

def generate_simple(model, tokenizer, seed, max_length=30):
    """Simple generation using the most likely next tokens."""
    # Fresh model for generation
    gen_model = HierarchicalCodebookModel(
        num_layers=model.num_layers,
        vocab_size=model.vocab_size,
        pattern_lengths=model.pattern_lengths
    )

    # Copy codebooks
    for i in range(model.num_layers):
        gen_model.codebooks[i] = model.codebooks[i]

    # Encode seed
    seed_tokens = tokenizer.encode(seed)
    for token in seed_tokens:
        gen_model.encode_token(token)

    generated = seed

    for _ in range(max_length):
        # Get current pattern for layer 0
        pattern = gen_model.contexts[0].get_pattern(gen_model.pattern_lengths[0])

        if pattern:
            # Find entry with this pattern
            next_token = None
            best_prob = 0

            for entry in gen_model.codebooks[0].entries:
                if entry.pattern == pattern and entry.transitions:
                    # Get most likely transition
                    for next_idx, prob in entry.transitions.items():
                        if (next_idx < len(gen_model.codebooks[0].entries) and prob > best_prob):
                            next_entry = gen_model.codebooks[0].entries[next_idx]
                            if next_entry.pattern:
                                # Use last token of next pattern
                                next_token = next_entry.pattern[-1]
                                best_prob = prob

            if next_token is not None:
                next_char = tokenizer.decode([next_token])
                generated += next_char
                gen_model.encode_token(next_token)

                # Stop at word boundaries
                if next_char in ' .,!?':
                    break
            else:
                break
        else:
            break

    return generated

if __name__ == "__main__":
    benchmark_alice()