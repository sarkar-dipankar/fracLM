#!/usr/bin/env python
"""
Hierarchical Lossy Codebook Model Demo

This script demonstrates how to use the Hierarchical Lossy Codebook Model
for sequence prediction, similar to the approach used in nanoGPT.
"""

import argparse
import os
import random
import time
import numpy as np
import logging
from typing import List, Dict, Any

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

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
    parser.add_argument("--seed", type=int, default=0,
                        help="Non-negative random seed for reproducible training (default: 0)")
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

    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be non-negative")
    return args

def prepare_data(args):
    """Prepare data for training and evaluation."""
    try:
        # Create data directory if it doesn't exist
        data_dir = os.path.dirname(args.data_path)
        if data_dir:  # Only create if not empty
            os.makedirs(data_dir, exist_ok=True)
    except Exception as e:
        logger.error(f"Error creating data directory: {e}")
        raise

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
    try:
        with open(args.data_path, "r", encoding="utf-8") as f:
            text = f.read()
        if not text.strip():
            raise ValueError(f"Data file {args.data_path} is empty")
        logger.info(f"Loaded data from {args.data_path} ({len(text)} characters)")
    except Exception as e:
        logger.error(f"Error loading data from {args.data_path}: {e}")
        raise

    # Create tokenizer
    tokenizer = SimpleTokenizer(vocab_size=args.vocab_size)

    # Fit tokenizer on text with a lower min_freq to capture more characters
    tokenizer.fit([text], min_freq=1)

    # Log tokenizer information
    logger.info(f"Tokenizer vocab size: {len(tokenizer.char_to_token)}")
    logger.debug(f"Sample mappings: 'T' -> {tokenizer.char_to_token.get('T', 'NOT FOUND')}, "
                 f"'h' -> {tokenizer.char_to_token.get('h', 'NOT FOUND')}, "
                 f"'e' -> {tokenizer.char_to_token.get('e', 'NOT FOUND')}")

    # Create data processor
    processor = DataProcessor(tokenizer, rng=random.Random(args.seed))

    # Prepare data
    train_tokens, eval_tokens = processor.prepare_data(
        [text], train_ratio=0.9, add_special_tokens=True
    )

    return tokenizer, processor, train_tokens, eval_tokens

def train_model(args, tokenizer, train_tokens, eval_tokens):
    """Train the model."""
    # Create default parameters if not specified
    num_layers = args.num_layers

    # Generate reasonable defaults based on number of layers
    pattern_lengths = [max(2, 8 - 2*i) for i in range(num_layers)]
    context_sizes = [max(4, 32 // (2**i)) for i in range(num_layers)]
    similarity_thresholds = [max(0.5, 0.9 - 0.1*i) for i in range(num_layers)]
    codebook_sizes = [max(32, 512 // (2**i)) for i in range(num_layers)]

    logger.info(f"Creating model with {num_layers} layers")
    logger.info(f"Pattern lengths: {pattern_lengths}")
    logger.info(f"Context sizes: {context_sizes}")
    logger.info(f"Similarity thresholds: {similarity_thresholds}")
    logger.info(f"Codebook sizes: {codebook_sizes}")

    # Create model with computed parameters
    try:
        model = HierarchicalCodebookModel(
            num_layers=num_layers,
            vocab_size=tokenizer.vocab_size,
            pattern_lengths=pattern_lengths,
            context_sizes=context_sizes,
            similarity_thresholds=similarity_thresholds,
            codebook_sizes=codebook_sizes
        )
    except Exception as e:
        logger.error(f"Error creating model: {e}")
        raise

    # Create trainer
    trainer = CodebookTrainer(
        model=model,
        update_interval=args.update_interval,
        eval_interval=args.eval_interval,
        save_interval=args.save_interval,
        save_path=args.save_dir,
        verbose=True,
        rng=np.random.default_rng(args.seed)
    )

    # Training progress visualization
    eval_results = []

    def visualization_callback(data):
        eval_results.append(data["eval_results"])

        # Print progress
        print(f"Epoch {data['epoch']}/{data['num_epochs']}: "
              f"Tokens {data['tokens_processed']}/{data['total_tokens']} "
              f"Accuracy: {data['eval_results']['accuracy']:.4f}")

    # Train the model
    train_stats = trainer.train_on_data(
        train_tokens,
        num_epochs=args.num_epochs,
        eval_data=eval_tokens,
        callback=visualization_callback
    )

    # Save final tokenizer
    tokenizer.save(os.path.join(args.save_dir, "tokenizer.json"))

    print(f"Training completed in {train_stats['training_time']:.2f} seconds")
    print(f"Final model stats: {model.get_stats()}")

    return model, trainer

def generate_text(model, tokenizer, seed_text, length, temperature=1.0):
    """Generate text using the model."""
    # Encode seed text
    seed_tokens = tokenizer.encode(seed_text)

    # Encode seed into model
    for token in seed_tokens:
        model.encode_token(token)

    # Generate tokens
    generated_tokens = []
    for _ in range(length):
        predictions = model.predict_next()
        if not predictions:
            break

        # Simple sampling (could be improved with temperature)
        next_token = predictions[0][0]  # Take most likely
        generated_tokens.append(next_token)
        model.encode_token(next_token)

    # Decode generated tokens
    generated_text = tokenizer.decode(generated_tokens)
    return seed_text + generated_text

def evaluate_model(model, tokenizer, eval_tokens):
    """Evaluate the model."""
    # Create trainer for evaluation
    trainer = CodebookTrainer(model, verbose=True)

    # Evaluate
    eval_results = trainer.evaluate(eval_tokens)

    print("\nEvaluation Results:")
    print(f"Accuracy: {eval_results['accuracy']:.4f}")
    print(f"Perplexity: {eval_results['perplexity']:.4f}")

    return eval_results

def main():
    """Main function."""
    try:
        args = parse_args()

        # Validate arguments
        if args.mode in ["generate", "evaluate"] and args.model_path and not os.path.exists(args.model_path):
            logger.error(f"Model path does not exist: {args.model_path}")
            return 1

        # Create save directory
        os.makedirs(args.save_dir, exist_ok=True)
        logger.info(f"Using save directory: {args.save_dir}")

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

    except Exception as e:
        logger.error(f"Error in main execution: {e}")
        return 1

    return 0

if __name__ == "__main__":
    import sys
    sys.exit(main())