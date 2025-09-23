#!/usr/bin/env python
"""
Demo of FracLM with real text patterns.
"""

import logging
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.basicConfig(level=logging.INFO)

from fraclm import HierarchicalCodebookModel, SimpleTokenizer

def demo_text_patterns():
    """Demonstrate FracLM on more realistic text."""
    print("=== FracLM Real Text Demo ===\n")

    # Use text with clear repetitive patterns
    text = "The cat sat on the mat. The dog sat on the log. The cat sat on the hat."

    # Create tokenizer
    tokenizer = SimpleTokenizer(vocab_size=100)
    tokenizer.fit([text], min_freq=1)

    print(f"Training text: '{text}'")
    print(f"Text length: {len(text)} characters")
    print(f"Vocabulary size: {len(tokenizer.char_to_token)}")

    # Create model
    model = HierarchicalCodebookModel(
        num_layers=2,
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=[4, 3],  # Learn 4-char and 3-char patterns
        context_sizes=[12, 8]    # Larger context for text
    )

    # Train the model
    tokens = tokenizer.encode(text)
    print(f"\nTraining on {len(tokens)} tokens...")

    for token in tokens:
        model.encode_token(token)

    print(f"Training complete!")
    print(f"Layer 0 codebook size: {len(model.codebooks[0].entries)}")
    print(f"Layer 1 codebook size: {len(model.codebooks[1].entries)}")

    # Show some learned patterns
    print(f"\nSome learned 4-character patterns (Layer 0):")
    for i, entry in enumerate(model.codebooks[0].entries[:10]):
        if len(entry.pattern) >= 4:
            pattern_text = tokenizer.decode(entry.pattern)
            print(f"  '{pattern_text}' (freq: {entry.frequency}, {len(entry.transitions)} transitions)")

    # Test completion
    test_phrases = [
        "The cat",
        "The dog",
        "sat on the",
        "on the"
    ]

    for test_phrase in test_phrases:
        print(f"\n--- Testing completion for: '{test_phrase}' ---")

        # Create prediction model
        pred_model = HierarchicalCodebookModel(
            num_layers=2,
            vocab_size=tokenizer.vocab_size,
            pattern_lengths=[4, 3],
            context_sizes=[12, 8]
        )

        # Copy learned codebooks
        pred_model.codebooks[0] = model.codebooks[0]
        pred_model.codebooks[1] = model.codebooks[1]

        # Feed the test phrase
        test_tokens = tokenizer.encode(test_phrase)

        for token in test_tokens:
            pred_model.encode_token(token)

        # Generate next few characters
        generated = test_phrase

        for step in range(15):  # Generate up to 15 more characters
            current_pattern = pred_model.contexts[0].get_pattern(4)

            if len(current_pattern) >= 4:
                # Find matching entry
                best_prediction = None
                best_prob = 0

                for entry in pred_model.codebooks[0].entries:
                    if entry.pattern == current_pattern and entry.transitions:
                        for next_idx, prob in entry.transitions.items():
                            if next_idx < len(pred_model.codebooks[0].entries) and prob > best_prob:
                                next_entry = pred_model.codebooks[0].entries[next_idx]
                                if next_entry.pattern:
                                    best_prediction = next_entry.pattern[-1]
                                    best_prob = prob

                if best_prediction is not None:
                    next_char = tokenizer.decode([best_prediction])

                    # Stop at sentence boundaries
                    if next_char == '.':
                        generated += next_char
                        break

                    generated += next_char
                    pred_model.encode_token(best_prediction)
                else:
                    break
            else:
                break

        print(f"  Generated: '{generated}'")

def demo_word_completion():
    """Demo with word-level patterns."""
    print("\n=== Word Pattern Demo ===\n")

    # Simple repeated sentence
    text = "I like cats and dogs. I like dogs and cats. I like cats and birds."

    tokenizer = SimpleTokenizer(vocab_size=100)
    tokenizer.fit([text], min_freq=1)

    model = HierarchicalCodebookModel(
        num_layers=1,
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=[6],  # 6-character patterns
        context_sizes=[20]
    )

    tokens = tokenizer.encode(text)
    for token in tokens:
        model.encode_token(token)

    print(f"Trained on: '{text}'")
    print(f"Learned {len(model.codebooks[0].entries)} patterns")

    # Test "I like"
    test = "I like"
    print(f"\nTesting: '{test}'")

    pred_model = HierarchicalCodebookModel(
        num_layers=1,
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=[6],
        context_sizes=[20]
    )
    pred_model.codebooks[0] = model.codebooks[0]

    test_tokens = tokenizer.encode(test)
    for token in test_tokens:
        pred_model.encode_token(token)

    # Show possible completions
    current_pattern = pred_model.contexts[0].get_pattern(6)
    print(f"Current 6-char pattern: '{tokenizer.decode(current_pattern) if current_pattern else ''}'")

    predictions = []
    for entry in pred_model.codebooks[0].entries:
        if entry.pattern == current_pattern and entry.transitions:
            for next_idx, prob in entry.transitions.items():
                if next_idx < len(pred_model.codebooks[0].entries):
                    next_entry = pred_model.codebooks[0].entries[next_idx]
                    if next_entry.pattern:
                        # Get the new characters this transition would add
                        overlap = len(entry.pattern)
                        new_chars = tokenizer.decode(next_entry.pattern[overlap:]) if len(next_entry.pattern) > overlap else ""
                        if new_chars:
                            predictions.append((new_chars, prob))

    predictions.sort(key=lambda x: x[1], reverse=True)
    print("Top predictions:")
    for chars, prob in predictions[:3]:
        print(f"  '{chars}' (strength: {prob})")

if __name__ == "__main__":
    demo_text_patterns()
    demo_word_completion()