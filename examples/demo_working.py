#!/usr/bin/env python
"""
Working demo of FracLM with fixed prediction logic.
"""

import logging
logging.basicConfig(level=logging.INFO)

from fraclm import HierarchicalCodebookModel, SimpleTokenizer

def create_simple_model():
    """Create a simple model for demonstration."""
    # Use a very simple repetitive pattern
    text = "abcabcabcabcabc"

    # Create tokenizer
    tokenizer = SimpleTokenizer(vocab_size=50)
    tokenizer.fit([text], min_freq=1)

    print(f"Training text: '{text}'")
    print(f"Character mappings:")
    for char in "abc":
        token = tokenizer.char_to_token.get(char)
        print(f"  '{char}' -> {token}")

    # Create model with very short patterns for demo
    model = HierarchicalCodebookModel(
        num_layers=1,  # Just one layer for simplicity
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=[2],  # Very short patterns
        context_sizes=[6]     # Small context
    )

    # Train the model
    tokens = tokenizer.encode(text)
    print(f"\nTraining on tokens: {tokens}")

    for token in tokens:
        model.encode_token(token)

    print(f"\nModel trained!")
    print(f"Codebook size: {len(model.codebooks[0].entries)}")

    # Show learned patterns
    print("\nLearned patterns:")
    for i, entry in enumerate(model.codebooks[0].entries):
        pattern_chars = tokenizer.decode(entry.pattern) if entry.pattern else ""
        print(f"  Entry {i}: pattern='{pattern_chars}' (tokens: {entry.pattern})")
        print(f"    frequency: {entry.frequency}, transitions: {entry.transitions}")

    return model, tokenizer

def demo_text_completion():
    """Demonstrate text completion."""
    print("=== FracLM Text Completion Demo ===\n")

    model, tokenizer = create_simple_model()

    # Demo: predict what comes after "ab"
    test_sequence = "ab"
    print(f"\nTesting: What comes after '{test_sequence}'?")

    # Create a fresh model instance for prediction
    test_model = HierarchicalCodebookModel(
        num_layers=1,
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=[2],
        context_sizes=[6]
    )

    # Copy the learned codebook
    test_model.codebooks[0] = model.codebooks[0]

    # Feed the test sequence
    test_tokens = tokenizer.encode(test_sequence)
    print(f"Test tokens: {test_tokens}")

    for token in test_tokens:
        test_model.encode_token(token)

    # Simple prediction based on learned transitions
    current_pattern = test_model.contexts[0].get_pattern(2)
    print(f"Current pattern: {current_pattern}")

    if current_pattern:
        # Find the entry with this pattern
        for entry in test_model.codebooks[0].entries:
            if entry.pattern == current_pattern:
                print(f"Found matching entry: {entry}")

                # Look at transitions - each transition points to another entry
                if entry.transitions:
                    for next_entry_idx, prob in entry.transitions.items():
                        if next_entry_idx < len(test_model.codebooks[0].entries):
                            next_entry = test_model.codebooks[0].entries[next_entry_idx]
                            # The predicted token is the last token in the next entry's pattern
                            if next_entry.pattern:
                                predicted_token = next_entry.pattern[-1]
                                predicted_char = tokenizer.decode([predicted_token])
                                print(f"  Prediction: '{predicted_char}' (token: {predicted_token}, prob: {prob})")
                break

    print("\n=== Pattern Learning Verification ===")
    print("Expected: After 'ab' should come 'c', then 'a', then 'b', etc.")

    # Test sequence generation
    print(f"\nGenerating sequence starting with 'ab':")

    # Reset model
    gen_model = HierarchicalCodebookModel(
        num_layers=1,
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=[2],
        context_sizes=[6]
    )
    gen_model.codebooks[0] = model.codebooks[0]

    # Start with 'ab'
    generated = "ab"
    gen_tokens = tokenizer.encode("ab")

    for token in gen_tokens:
        gen_model.encode_token(token)

    # Generate next few characters
    for step in range(8):
        current_pattern = gen_model.contexts[0].get_pattern(2)

        if current_pattern:
            # Find matching entry
            matching_entry = None
            for entry in gen_model.codebooks[0].entries:
                if entry.pattern == current_pattern:
                    matching_entry = entry
                    break

            if matching_entry and matching_entry.transitions:
                # Get most likely next entry
                best_next_idx = max(matching_entry.transitions.items(), key=lambda x: x[1])[0]

                if best_next_idx < len(gen_model.codebooks[0].entries):
                    next_entry = gen_model.codebooks[0].entries[best_next_idx]

                    if next_entry.pattern:
                        # Predict the last token of the next pattern
                        next_token = next_entry.pattern[-1]
                        next_char = tokenizer.decode([next_token])

                        generated += next_char
                        gen_model.encode_token(next_token)

                        print(f"  Step {step + 1}: '{next_char}' -> generated so far: '{generated}'")
                        continue

        print(f"  Step {step + 1}: No prediction available")
        break

    print(f"\nFinal generated sequence: '{generated}'")
    print("Expected pattern: 'abcabcabcabc...'")

if __name__ == "__main__":
    demo_text_completion()