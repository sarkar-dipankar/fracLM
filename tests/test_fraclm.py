#!/usr/bin/env python
"""
Test script for the Hierarchical Lossy Codebook Model.

This script demonstrates how to test the model on a simple task
and evaluate its performance.
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import time
from typing import List, Dict, Any

from fraclm import (
    HierarchicalCodebookModel,
    CodebookTrainer,
    SimpleTokenizer,
    DataProcessor
)

def generate_synthetic_data(length: int = 10000, pattern_length: int = 5, num_patterns: int = 10):
    """
    Generate synthetic data with repeating patterns.
    
    Args:
        length: Total length of the sequence
        pattern_length: Length of each pattern
        num_patterns: Number of unique patterns
    
    Returns:
        List of tokens
    """
    # Create random patterns
    patterns = []
    for _ in range(num_patterns):
        pattern = np.random.randint(32, 127, size=pattern_length).tolist()
        patterns.append(pattern)
    
    # Generate sequence by repeating patterns
    sequence = []
    for _ in range(length // pattern_length):
        # Select a random pattern
        pattern = patterns[np.random.randint(0, num_patterns)]
        sequence.extend(pattern)
    
    return sequence[:length]

def test_model_on_synthetic_data():
    """Test the model on synthetic data."""
    print("Testing model on synthetic data...")
    
    # Generate synthetic data
    data = generate_synthetic_data(length=10000, pattern_length=5, num_patterns=10)
    
    # Split into train and test
    train_data = data[:8000]
    test_data = data[8000:]
    
    # Create model
    model = HierarchicalCodebookModel(
        num_layers=3,
        vocab_size=128,
        codebook_sizes=[256, 128, 64],
        context_sizes=[16, 8, 4],
        pattern_lengths=[5, 3, 2],
        similarity_thresholds=[0.9, 0.8, 0.7]
    )
    
    # Create trainer
    trainer = CodebookTrainer(
        model=model,
        update_interval=500,
        eval_interval=1000,
        save_interval=2000,
        save_path="./test_models",
        verbose=True
    )
    
    # Train model
    start_time = time.time()
    train_stats = trainer.train_on_data(
        data=train_data,
        num_epochs=1,
        batch_size=100,
        eval_data=test_data
    )
    training_time = time.time() - start_time
    
    # Evaluate model
    eval_results = trainer.evaluate(test_data)
    
    # Print results
    print("\nTraining complete!")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Tokens processed: {train_stats['tokens_processed']}")
    print(f"Updates performed: {train_stats['updates_performed']}")
    
    print("\nEvaluation Results:")
    print(f"Accuracy: {eval_results['accuracy']:.4f}")
    print(f"Perplexity: {eval_results['perplexity']:.4f}")
    print("Top-K Accuracy:")
    for k, acc in eval_results["top_k_accuracy"].items():
        print(f"  Top-{k}: {acc:.4f}")
    
    # Plot codebook sizes
    plt.figure(figsize=(10, 6))
    for layer in range(model.num_layers):
        plt.bar(layer, len(model.codebooks[layer]), label=f"Layer {layer}")
    plt.title("Codebook Sizes")
    plt.xlabel("Layer")
    plt.ylabel("Size")
    plt.legend()
    plt.savefig("./test_models/codebook_sizes.png")
    
    return model, trainer, eval_results

def test_model_on_text_data():
    """Test the model on text data."""
    print("\nTesting model on text data...")
    
    # Sample text
    text = """
    The quick brown fox jumps over the lazy dog. This is a sample text for
    testing the Hierarchical Lossy Codebook Model. It contains various
    patterns and sequences that the model can learn from. The model should be
    able to capture these patterns and use them to predict upcoming tokens.
    
    Let's include some repetitive patterns to make it easier for the model:
    - The quick brown fox jumps over the lazy dog.
    - The lazy dog is jumped over by the quick brown fox.
    - Brown foxes are known for being quick and jumping over lazy dogs.
    
    And some numerical sequences:
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10
    10, 20, 30, 40, 50, 60, 70, 80, 90, 100
    
    The model should learn these patterns at different levels of abstraction.
    """
    
    # Create tokenizer
    tokenizer = SimpleTokenizer(vocab_size=256)
    tokenizer.fit([text])
    
    # Encode text
    tokens = tokenizer.encode(text)
    
    # Split into train and test
    train_tokens = tokens[:int(len(tokens) * 0.8)]
    test_tokens = tokens[int(len(tokens) * 0.8):]
    
    # Create model
    model = HierarchicalCodebookModel(
        num_layers=3,
        vocab_size=tokenizer.vocab_size
    )
    
    # Create trainer
    trainer = CodebookTrainer(
        model=model,
        update_interval=100,
        eval_interval=200,
        save_interval=500,
        save_path="./test_models_text",
        verbose=True
    )
    
    # Train model
    start_time = time.time()
    train_stats = trainer.train_on_data(
        data=train_tokens,
        num_epochs=2,
        batch_size=50,
        eval_data=test_tokens
    )
    training_time = time.time() - start_time
    
    # Evaluate model
    eval_results = trainer.evaluate(test_tokens)
    
    # Print results
    print("\nTraining complete!")
    print(f"Training time: {training_time:.2f} seconds")
    print(f"Tokens processed: {train_stats['tokens_processed']}")
    print(f"Updates performed: {train_stats['updates_performed']}")
    
    print("\nEvaluation Results:")
    print(f"Accuracy: {eval_results['accuracy']:.4f}")
    print(f"Perplexity: {eval_results['perplexity']:.4f}")
    print("Top-K Accuracy:")
    for k, acc in eval_results["top_k_accuracy"].items():
        print(f"  Top-{k}: {acc:.4f}")
    
    # Generate text
    seed_text = "The quick"
    seed_tokens = tokenizer.encode(seed_text)
    
    # Feed seed tokens to model
    for token in seed_tokens:
        model.encode_token(token)
    
    # Generate new tokens
    generated_tokens = list(seed_tokens)
    
    for _ in range(50):
        # Get predictions
        predictions = model.predict_next()
        
        if not predictions:
            # If no predictions, use a random token
            next_token = np.random.randint(4, tokenizer.vocab_size)
        else:
            # Convert predictions to probabilities
            tokens, probs = zip(*predictions)
            
            # Apply temperature
            temperature = 0.8
            probs = np.array(probs) ** (1.0 / temperature)
            probs = probs / np.sum(probs)
            
            # Sample from distribution
            next_token = int(np.random.choice(tokens, p=probs))
        
        # Add to generated tokens
        generated_tokens.append(next_token)
        
        # Update model state
        model.encode_token(next_token)
    
    # Decode to text
    generated_text = tokenizer.decode(generated_tokens)
    
    print("\nGenerated Text:")
    print(generated_text)
    
    return model, tokenizer, eval_results

def main():
    """Main function."""
    # Create directories
    os.makedirs("./test_models", exist_ok=True)
    os.makedirs("./test_models_text", exist_ok=True)
    
    # Test on synthetic data
    model_synth, trainer_synth, eval_synth = test_model_on_synthetic_data()
    
    # Test on text data
    model_text, tokenizer_text, eval_text = test_model_on_text_data()
    
    print("\nTests complete!")

if __name__ == "__main__":
    main() 