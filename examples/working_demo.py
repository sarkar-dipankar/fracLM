#!/usr/bin/env python
"""
Working demonstration of FracLM capabilities on Alice corpus.
"""

import logging
import re

from fraclm import HierarchicalCodebookModel, SimpleTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def demo_pattern_learning():
    """Demonstrate pattern learning with Alice text."""
    logger.info("=== FracLM Pattern Learning Demo ===")

    # Get Alice text
    with open('../data/alice.txt', 'r', encoding='utf-8') as f:
        text = f.read()

    # Extract just Chapter 1 for focused learning
    lines = text.split('\n')
    chapter1_start = 0
    chapter1_end = len(lines)

    for i, line in enumerate(lines):
        if "CHAPTER I" in line:
            chapter1_start = i
        elif "CHAPTER II" in line:
            chapter1_end = i
            break

    chapter1 = '\n'.join(lines[chapter1_start:chapter1_end])

    # Clean it up
    chapter1 = re.sub(r'\[Illustration[^\]]*\]', '', chapter1)
    chapter1 = re.sub(r'\n\s*\n', ' ', chapter1)
    chapter1 = re.sub(r'[ \t]+', ' ', chapter1)

    # Take first part
    text_sample = chapter1[:3000]  # 3KB sample

    logger.info(f"Training text ({len(text_sample)} chars): {text_sample[:100]}...")

    # Create tokenizer
    tokenizer = SimpleTokenizer(vocab_size=150)
    tokenizer.fit([text_sample], min_freq=2)

    logger.info(f"Vocabulary: {len(tokenizer.char_to_token)} characters")

    # Create simple model
    model = HierarchicalCodebookModel(
        num_layers=2,
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=[4, 3],  # 4-char and 3-char patterns
        context_sizes=[16, 12]
    )

    # Train the model
    tokens = tokenizer.encode(text_sample)
    logger.info(f"Training on {len(tokens)} tokens...")

    for token in tokens:
        model.encode_token(token)

    # Show what the model learned
    logger.info(f"\nLearned patterns (Layer 0, 4-character patterns):")
    interesting_patterns = []

    for i, entry in enumerate(model.codebooks[0].entries[:20]):  # Show first 20
        if len(entry.pattern) >= 4:
            pattern_text = tokenizer.decode(entry.pattern)
            # Skip non-printable or very short patterns
            if len(pattern_text.strip()) >= 3 and pattern_text.isprintable():
                interesting_patterns.append((pattern_text, entry.frequency, len(entry.transitions)))
                logger.info(f"  '{pattern_text}' (freq: {entry.frequency:.1f}, {len(entry.transitions)} transitions)")

    logger.info(f"\nFound {len(interesting_patterns)} interesting 4+ character patterns")

    # Test specific pattern completion
    logger.info(f"\n=== Pattern Completion Tests ===")

    test_patterns = ["Alice", "the ", "down", "rabbit"]

    for test_pattern in test_patterns:
        logger.info(f"\nTesting pattern: '{test_pattern}'")

        # Create fresh model for testing
        test_model = HierarchicalCodebookModel(
            num_layers=2,
            vocab_size=tokenizer.vocab_size,
            pattern_lengths=[4, 3],
            context_sizes=[16, 12]
        )

        # Copy learned codebooks
        test_model.codebooks[0] = model.codebooks[0]
        test_model.codebooks[1] = model.codebooks[1]

        # Encode the test pattern
        test_tokens = tokenizer.encode(test_pattern.lower())
        for token in test_tokens:
            test_model.encode_token(token)

        # Look for completions
        current_pattern = test_model.contexts[0].get_pattern(4)
        logger.info(f"  Current 4-char pattern: '{tokenizer.decode(current_pattern) if current_pattern else ''}'")

        if current_pattern:
            # Find exact matches
            exact_matches = []
            for entry in test_model.codebooks[0].entries:
                if entry.pattern == current_pattern:
                    exact_matches.append(entry)

            if exact_matches:
                entry = exact_matches[0]
                logger.info(f"  Found exact match: freq={entry.frequency}, transitions={len(entry.transitions)}")

                # Show possible next patterns
                if entry.transitions:
                    logger.info(f"  Possible continuations:")
                    for next_idx, prob in sorted(entry.transitions.items(), key=lambda x: x[1], reverse=True)[:3]:
                        if next_idx < len(test_model.codebooks[0].entries):
                            next_entry = test_model.codebooks[0].entries[next_idx]
                            next_pattern_text = tokenizer.decode(next_entry.pattern)
                            if next_pattern_text.isprintable():
                                logger.info(f"    -> '{next_pattern_text}' (strength: {prob})")

    # Manual prediction demo
    logger.info(f"\n=== Manual Text Generation ===")

    # Start with "Alice"
    gen_model = HierarchicalCodebookModel(
        num_layers=2,
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=[4, 3],
        context_sizes=[16, 12]
    )

    # Copy codebooks
    gen_model.codebooks[0] = model.codebooks[0]
    gen_model.codebooks[1] = model.codebooks[1]

    # Generate from "Alice"
    seed = "alice"
    generated = seed
    logger.info(f"Starting with: '{seed}'")

    # Encode seed
    seed_tokens = tokenizer.encode(seed)
    for token in seed_tokens:
        gen_model.encode_token(token)

    # Try to extend
    for step in range(10):
        current_pattern = gen_model.contexts[0].get_pattern(4)

        if len(current_pattern) >= 4:
            # Find best next pattern
            best_next = None
            best_prob = 0

            for entry in gen_model.codebooks[0].entries:
                if entry.pattern == current_pattern and entry.transitions:
                    for next_idx, prob in entry.transitions.items():
                        if prob > best_prob and next_idx < len(gen_model.codebooks[0].entries):
                            best_next = gen_model.codebooks[0].entries[next_idx]
                            best_prob = prob

            if best_next and best_next.pattern:
                # Add the next character (last char of next pattern)
                next_token = best_next.pattern[-1]
                next_char = tokenizer.decode([next_token])

                if next_char.isprintable() and next_char not in '\x00\x01\x02\x03':
                    generated += next_char
                    gen_model.encode_token(next_token)
                    logger.info(f"  Step {step + 1}: Added '{next_char}' -> '{generated}'")

                    # Stop at word boundaries
                    if next_char in ' .,!?':
                        break
                else:
                    logger.info(f"  Step {step + 1}: Got unprintable character, stopping")
                    break
            else:
                logger.info(f"  Step {step + 1}: No good continuation found")
                break
        else:
            logger.info(f"  Step {step + 1}: Pattern too short: {len(current_pattern)}")
            break

    logger.info(f"Final generated text: '{generated}'")

    # Show statistics
    stats = model.get_stats()
    logger.info(f"\n=== Model Statistics ===")
    logger.info(f"Tokens processed: {stats['tokens_processed']}")
    logger.info(f"Codebook sizes: {[len(cb.entries) for cb in model.codebooks]}")
    logger.info(f"Pattern hit rates: {[stats.get(f'exact_match_rate_layer_{i}', 0) for i in range(model.num_layers)]}")

if __name__ == "__main__":
    demo_pattern_learning()