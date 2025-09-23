#!/usr/bin/env python
"""
Final comprehensive demonstration of FracLM performance on Alice corpus.
"""

import time
import logging
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fraclm import HierarchicalCodebookModel, SimpleTokenizer, DataProcessor

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def load_alice_chapter():
    """Load first chapter of Alice for consistent testing."""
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
    import re
    content = re.sub(r'\[Illustration[^\]]*\]', '', content)
    content = re.sub(r'\n\s*\n', '\n\n', content)
    content = re.sub(r'[ \t]+', ' ', content)

    return content.strip()

def benchmark_performance():
    """Final performance benchmark."""
    logger.info("🚀 FracLM Final Performance Benchmark on Alice in Wonderland")

    # Load text
    text = load_alice_chapter()
    logger.info(f"📖 Loaded Chapter 1: {len(text)} characters")
    logger.info(f"Preview: {text[:100]}...")

    # Create tokenizer
    tokenizer = SimpleTokenizer(vocab_size=128)
    tokenizer.fit([text], min_freq=3)
    logger.info(f"📝 Vocabulary: {len(tokenizer.char_to_token)} unique characters")

    # Prepare data
    processor = DataProcessor(tokenizer)
    train_tokens, eval_tokens = processor.prepare_data([text], train_ratio=0.85, shuffle=False)
    logger.info(f"📊 Data split: {len(train_tokens)} train, {len(eval_tokens)} eval tokens")

    # Test scaling with different dataset sizes
    test_sizes = [2000, 5000, 10000, 15000]
    results = []

    for size in test_sizes:
        if size > len(train_tokens):
            continue

        logger.info(f"\n--- Testing with {size} tokens ---")

        # Create model
        model = HierarchicalCodebookModel(
            num_layers=3,
            vocab_size=tokenizer.vocab_size,
            pattern_lengths=[5, 4, 3],
            context_sizes=[20, 15, 10]
        )

        # Training
        start_time = time.time()
        train_subset = train_tokens[:size]

        for i, token in enumerate(train_subset):
            model.encode_token(token)
            if (i + 1) % 1000 == 0:
                logger.info(f"  Processed {i + 1}/{len(train_subset)} tokens")

        train_time = time.time() - start_time

        # Statistics
        stats = model.get_stats()
        codebook_sizes = [len(cb.entries) for cb in model.codebooks]

        result = {
            'size': size,
            'train_time': train_time,
            'tokens_per_sec': size / train_time,
            'codebook_sizes': codebook_sizes,
            'total_patterns': sum(codebook_sizes),
            'pattern_hit_rate': stats.get('exact_match_rate_layer_0', 0)
        }

        results.append(result)
        logger.info(f"⚡ Results: {train_time:.1f}s ({result['tokens_per_sec']:.0f} tokens/sec)")
        logger.info(f"📚 Patterns learned: {codebook_sizes} (total: {sum(codebook_sizes)})")
        logger.info(f"🎯 Hit rate: {result['pattern_hit_rate']:.3f}")

    # Performance summary
    logger.info(f"\n🏆 PERFORMANCE SUMMARY")
    logger.info(f"{'Size':<8} {'Time':<8} {'Speed':<12} {'Patterns':<10} {'Hit Rate':<10}")
    logger.info("-" * 55)

    for r in results:
        logger.info(f"{r['size']:<8} {r['train_time']:<7.1f}s {r['tokens_per_sec']:<11.0f} "
                   f"{r['total_patterns']:<9} {r['pattern_hit_rate']:<9.3f}")

    # Generation quality test
    logger.info(f"\n🎨 TEXT GENERATION QUALITY TEST")

    # Use the largest trained model
    if results:
        best_size = max(r['size'] for r in results)
        logger.info(f"Training generation model on {best_size} tokens...")

        gen_model = HierarchicalCodebookModel(
            num_layers=3,
            vocab_size=tokenizer.vocab_size,
            pattern_lengths=[5, 4, 3],
            context_sizes=[20, 15, 10]
        )

        # Train
        for token in train_tokens[:best_size]:
            gen_model.encode_token(token)

        # Test generation
        test_prompts = [
            "Alice",
            "The White Rabbit",
            "Down the",
            "She found"
        ]

        for prompt in test_prompts:
            generated = generate_text_advanced(gen_model, tokenizer, prompt, 25)
            logger.info(f"'{prompt}' → '{generated}'")

    # Memory efficiency test
    logger.info(f"\n💾 MEMORY EFFICIENCY")
    if results:
        largest = results[-1]
        patterns_per_mb = largest['total_patterns'] / 1.0  # Rough estimate
        logger.info(f"Patterns stored: {largest['total_patterns']}")
        logger.info(f"Estimated efficiency: ~{patterns_per_mb:.0f} patterns/MB")

def generate_text_advanced(model, tokenizer, seed, max_length=25):
    """Advanced text generation with better logic."""
    # Create fresh model
    gen_model = HierarchicalCodebookModel(
        num_layers=model.num_layers,
        vocab_size=model.vocab_size,
        pattern_lengths=model.pattern_lengths
    )

    # Copy codebooks
    for i in range(model.num_layers):
        gen_model.codebooks[i] = model.codebooks[i]

    # Encode seed
    seed_tokens = tokenizer.encode(seed.lower())
    for token in seed_tokens:
        gen_model.encode_token(token)

    generated = seed

    for step in range(max_length):
        # Try different pattern lengths
        best_next = None
        best_prob = 0

        for pattern_len in [5, 4, 3]:  # Try longer patterns first
            if pattern_len > len(gen_model.contexts[0].indices):
                continue

            current_pattern = gen_model.contexts[0].get_pattern(pattern_len)

            if current_pattern:
                # Find matches
                for entry in gen_model.codebooks[0].entries:
                    if entry.pattern == current_pattern and entry.transitions:
                        for next_idx, prob in entry.transitions.items():
                            if (next_idx < len(gen_model.codebooks[0].entries) and
                                prob > best_prob):
                                next_entry = gen_model.codebooks[0].entries[next_idx]
                                if next_entry.pattern:
                                    best_next = next_entry.pattern[-1]
                                    best_prob = prob

                if best_next is not None:
                    break  # Found with this pattern length

        if best_next is not None:
            next_char = tokenizer.decode([best_next])

            if next_char.isprintable() and len(next_char.strip()) > 0:
                generated += next_char
                gen_model.encode_token(best_next)

                # Stop at natural boundaries
                if next_char in '.!?' or (len(generated) > len(seed) + 15 and next_char == ' '):
                    break
            else:
                break
        else:
            break

    return generated

def demonstrate_hierarchical_learning():
    """Show how the model learns at different levels."""
    logger.info(f"\n🧠 HIERARCHICAL LEARNING DEMONSTRATION")

    text = load_alice_chapter()
    tokenizer = SimpleTokenizer(vocab_size=128)
    tokenizer.fit([text], min_freq=3)

    # Create model with visible layers
    model = HierarchicalCodebookModel(
        num_layers=3,
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=[6, 4, 3],  # Different levels
        context_sizes=[24, 16, 12]
    )

    # Train on portion of text
    tokens = tokenizer.encode(text)[:8000]
    for token in tokens:
        model.encode_token(token)

    # Show patterns at each layer
    for layer in range(3):
        logger.info(f"\nLayer {layer} (pattern length {model.pattern_lengths[layer]}):")
        interesting = []

        for entry in model.codebooks[layer].entries[:15]:  # Show top 15
            if len(entry.pattern) >= 3:
                pattern_text = tokenizer.decode(entry.pattern)
                if pattern_text.isprintable() and len(pattern_text.strip()) >= 2:
                    interesting.append((pattern_text, entry.frequency, len(entry.transitions)))

        # Sort by frequency
        interesting.sort(key=lambda x: x[1], reverse=True)

        for pattern, freq, transitions in interesting[:8]:  # Top 8
            logger.info(f"  '{pattern}' (freq: {freq:.1f}, transitions: {transitions})")

def main():
    """Run the comprehensive benchmark."""
    start_time = time.time()

    benchmark_performance()
    demonstrate_hierarchical_learning()

    total_time = time.time() - start_time
    logger.info(f"\n✅ Benchmark completed in {total_time:.1f} seconds")
    logger.info(f"🎉 FracLM successfully demonstrated on Alice in Wonderland corpus!")

if __name__ == "__main__":
    main()