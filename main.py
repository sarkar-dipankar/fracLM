#!/usr/bin/env python
"""
Hierarchical Lossy Codebook Model Demo

This script demonstrates how to use the Hierarchical Lossy Codebook Model
for sequence prediction, similar to the approach used in nanoGPT.
"""

import argparse
import os
import time
import numpy as np
import matplotlib.pyplot as plt
from typing import List, Dict, Any

from fraclm import (
    HierarchicalCodebookModel,
    CodebookTrainer,
    SimpleTokenizer,
    DataProcessor
)

def parse_args():
    parser = argparse.ArgumentParser(description="Hierarchical Lossy Codebook Model Demo")
    
    # Data arguments
    parser.add_argument("--data_path", type=str, default="data/input.txt",
                        help="Path to input text file")
    parser.add_argument("--save_dir", type=str, default="./models",
                        help="Directory to save models")
    
    # Model arguments
    parser.add_argument("--num_layers", type=int, default=3,
                        help="Number of hierarchical layers")
    parser.add_argument("--vocab_size", type=int, default=256,
                        help="Vocabulary size")
    
    # Training arguments
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for training")
    parser.add_argument("--num_epochs", type=int, default=1,
                        help="Number of training epochs")
    parser.add_argument("--update_interval", type=int, default=1000,
                        help="Interval for updating codebooks")
    parser.add_argument("--eval_interval", type=int, default=5000,
                        help="Interval for evaluation")
    parser.add_argument("--save_interval", type=int, default=10000,
                        help="Interval for saving checkpoints")
    
    # Generation arguments
    parser.add_argument("--gen_length", type=int, default=100,
                        help="Length of generated sequence")
    parser.add_argument("--gen_temperature", type=float, default=1.0,
                        help="Temperature for sampling")
    parser.add_argument("--gen_seed", type=str, default="The ",
                        help="Seed text for generation")
    
    # Mode arguments
    parser.add_argument("--mode", type=str, default="train",
                        choices=["train", "generate", "evaluate"],
                        help="Mode: train, generate, or evaluate")
    parser.add_argument("--model_path", type=str, default=None,
                        help="Path to load model (for generate/evaluate mode)")
    
    return parser.parse_args()

def prepare_data(args):
    """Prepare data for training and evaluation."""
    # Create data directory if it doesn't exist
    os.makedirs(os.path.dirname(args.data_path), exist_ok=True)
    
    # Check if data file exists, if not, create a sample
    if not os.path.exists(args.data_path):
        print(f"Data file {args.data_path} not found. Creating a sample...")
        sample_text = """
        The quick brown fox jumps over the lazy dog. This is a sample text for
        demonstrating the Hierarchical Lossy Codebook Model. It contains various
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
        
        with open(args.data_path, "w") as f:
            f.write(sample_text)
    
    # Load data
    with open(args.data_path, "r") as f:
        text = f.read()
    
    # Create tokenizer
    tokenizer = SimpleTokenizer(vocab_size=args.vocab_size)
    
    # Fit tokenizer on text with a lower min_freq to capture more characters
    tokenizer.fit([text], min_freq=1)
    
    # Debug: Print some info about the tokenizer
    print(f"Tokenizer vocab size: {len(tokenizer.char_to_token)}")
    print(f"Sample mappings: 'T' -> {tokenizer.char_to_token.get('T', 'NOT FOUND')}, "
          f"'h' -> {tokenizer.char_to_token.get('h', 'NOT FOUND')}, "
          f"'e' -> {tokenizer.char_to_token.get('e', 'NOT FOUND')}")
    
    # Create data processor
    processor = DataProcessor(tokenizer)
    
    # Prepare data
    train_tokens, eval_tokens = processor.prepare_data(
        [text], train_ratio=0.9, add_special_tokens=True
    )
    
    return tokenizer, processor, train_tokens, eval_tokens

def train_model(args, tokenizer, train_tokens, eval_tokens):
    """Train the model."""
    # Create model with better parameters similar to the synthetic data test
    model = HierarchicalCodebookModel(
        num_layers=args.num_layers,
        vocab_size=tokenizer.vocab_size,
        pattern_lengths=[5, 3, 2],  # Better for text data
        context_sizes=[16, 8, 4],   # Smaller context sizes for our data
        similarity_thresholds=[0.9, 0.8, 0.7],
        codebook_sizes=[256, 128, 64]  # Reasonable codebook sizes
    )
    
    # Create trainer
    trainer = CodebookTrainer(
        model=model,
        update_interval=args.update_interval,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        save_path=args.save_dir,
        verbose=True
    )
    
    # Training progress visualization
    eval_results = []
    
    def visualization_callback(data):
        eval_results.append(data["eval_results"])
        
        # Plot metrics
        plt.figure(figsize=(12, 8))
        
        # Plot accuracy
        plt.subplot(2, 2, 1)
        accuracies = [result["accuracy"] for result in eval_results]
        plt.plot(accuracies)
        plt.title("Prediction Accuracy")
        plt.xlabel("Evaluation")
        plt.ylabel("Accuracy")
        
        # Plot perplexity
        plt.subplot(2, 2, 2)
        perplexities = [result["perplexity"] for result in eval_results]
        plt.plot(perplexities)
        plt.title("Perplexity")
        plt.xlabel("Evaluation")
        plt.ylabel("Perplexity")
        
        # Plot top-k accuracy
        plt.subplot(2, 2, 3)
        top_k_values = list(eval_results[0]["top_k_accuracy"].keys())
        for k in top_k_values:
            values = [result["top_k_accuracy"][k] for result in eval_results]
            plt.plot(values, label=f"Top-{k}")
        plt.title("Top-K Accuracy")
        plt.xlabel("Evaluation")
        plt.ylabel("Accuracy")
        plt.legend()
        
        # Plot codebook sizes
        plt.subplot(2, 2, 4)
        for layer in range(model.num_layers):
            sizes = [data["model_stats"][f"codebook_size_layer_{layer}"] 
                    for data in [trainer.get_stats()]]
            plt.bar(layer, sizes[0], label=f"Layer {layer}")
        plt.title("Codebook Sizes")
        plt.xlabel("Layer")
        plt.ylabel("Size")
        
        plt.tight_layout()
        plt.savefig(os.path.join(args.save_dir, "training_progress.png"))
        plt.close()
    
    # Train model
    train_stats = trainer.train_on_data(
        data=train_tokens,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        eval_data=eval_tokens,
        callback=visualization_callback
    )
    
    # Save tokenizer
    tokenizer.save(os.path.join(args.save_dir, "tokenizer.json"))
    
    # Print final stats
    print("\nTraining complete!")
    print(f"Tokens processed: {train_stats['tokens_processed']}")
    print(f"Updates performed: {train_stats['updates_performed']}")
    print(f"Training time: {train_stats['training_time']:.2f} seconds")
    
    # Print final evaluation
    final_eval = trainer.evaluate(eval_tokens)
    print("\nFinal Evaluation:")
    print(f"Accuracy: {final_eval['accuracy']:.4f}")
    print(f"Perplexity: {final_eval['perplexity']:.4f}")
    print("Top-K Accuracy:")
    for k, acc in final_eval["top_k_accuracy"].items():
        print(f"  Top-{k}: {acc:.4f}")
    
    return model, trainer

def generate_text(model, tokenizer, seed_text, length, temperature=1.0):
    """Generate text using the model."""
    # Encode seed text
    seed_tokens = tokenizer.encode(seed_text)
    
    # Feed seed tokens to model
    for token in seed_tokens:
        model.encode_token(token)
    
    # Generate new tokens
    generated_tokens = list(seed_tokens)
    
    for _ in range(length):
        # Get predictions
        predictions = model.predict_next()
        
        if not predictions:
            # If no predictions, use a random token
            next_token = np.random.randint(4, tokenizer.vocab_size)
        else:
            # Convert predictions to probabilities
            tokens, probs = zip(*predictions)
            probs = np.array(probs)
            
            # Apply temperature
            if temperature != 1.0:
                probs = probs ** (1.0 / temperature)
            
            # Normalize probabilities
            probs_sum = np.sum(probs)
            if probs_sum > 0:
                probs = probs / probs_sum
            else:
                # If all probabilities are zero, use uniform distribution
                probs = np.ones_like(probs) / len(probs)
            
            # Sample from distribution
            next_token = np.random.choice(tokens, p=probs)
        
        # Add to generated tokens
        generated_tokens.append(next_token)
        
        # Update model state
        model.encode_token(next_token)
    
    # Decode to text
    generated_text = tokenizer.decode(generated_tokens)
    
    return generated_text

def evaluate_model(model, tokenizer, eval_tokens):
    """Evaluate the model."""
    # Create trainer for evaluation
    trainer = CodebookTrainer(model=model, verbose=False)
    
    # Evaluate
    eval_results = trainer.evaluate(eval_tokens)
    
    # Print results
    print("\nModel Evaluation:")
    print(f"Accuracy: {eval_results['accuracy']:.4f}")
    print(f"Perplexity: {eval_results['perplexity']:.4f}")
    print("Top-K Accuracy:")
    for k, acc in eval_results["top_k_accuracy"].items():
        print(f"  Top-{k}: {acc:.4f}")
    
    # Generate some sample text
    print("\nSample Generation:")
    sample_text = generate_text(
        model=model,
        tokenizer=tokenizer,
        seed_text="The ",
        length=50,
        temperature=0.8
    )
    print(sample_text)
    
    return eval_results

def main():
    """Main function."""
    args = parse_args()
    
    # Create save directory
    os.makedirs(args.save_dir, exist_ok=True)
    
    if args.mode == "train":
        # Prepare data
        tokenizer, processor, train_tokens, eval_tokens = prepare_data(args)
        
        # Train model
        model, trainer = train_model(args, tokenizer, train_tokens, eval_tokens)
        
        # Generate sample text
        print("\nSample Generation:")
        sample_text = generate_text(
            model=model,
            tokenizer=tokenizer,
            seed_text=args.gen_seed,
            length=args.gen_length,
            temperature=args.gen_temperature
        )
        print(sample_text)
    
    elif args.mode == "generate":
        # Load model
        if args.model_path is None:
            args.model_path = os.path.join(args.save_dir, "final_model")
        
        model = HierarchicalCodebookModel.load(args.model_path)
        
        # Load tokenizer
        tokenizer_path = os.path.join(os.path.dirname(args.model_path), "tokenizer.json")
        if not os.path.exists(tokenizer_path):
            tokenizer_path = os.path.join(args.save_dir, "tokenizer.json")
        
        tokenizer = SimpleTokenizer.load(tokenizer_path)
        
        # Generate text
        generated_text = generate_text(
            model=model,
            tokenizer=tokenizer,
            seed_text=args.gen_seed,
            length=args.gen_length,
            temperature=args.gen_temperature
        )
        
        print("\nGenerated Text:")
        print(generated_text)
    
    elif args.mode == "evaluate":
        # Load model
        if args.model_path is None:
            args.model_path = os.path.join(args.save_dir, "final_model")
        
        model = HierarchicalCodebookModel.load(args.model_path)
        
        # Load tokenizer
        tokenizer_path = os.path.join(os.path.dirname(args.model_path), "tokenizer.json")
        if not os.path.exists(tokenizer_path):
            tokenizer_path = os.path.join(args.save_dir, "tokenizer.json")
        
        tokenizer = SimpleTokenizer.load(tokenizer_path)
        
        # Prepare evaluation data
        _, processor, _, eval_tokens = prepare_data(args)
        
        # Evaluate model
        evaluate_model(model, tokenizer, eval_tokens)

if __name__ == "__main__":
    main()
