import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from collections import defaultdict
import time
import json
import os
import logging

from .codebook import Codebook, ContextWindow

# Set up logging
logger = logging.getLogger(__name__)

class HierarchicalCodebookModel:
    """
    Hierarchical Lossy Codebook Model for sequence prediction.
    """
    def __init__(
        self,
        num_layers: int = 3,
        vocab_size: int = 256,
        codebook_sizes: Optional[List[int]] = None,
        context_sizes: Optional[List[int]] = None,
        pattern_lengths: Optional[List[int]] = None,
        similarity_thresholds: Optional[List[float]] = None
    ):
        # Validate inputs
        if num_layers <= 0:
            raise ValueError(f"num_layers must be positive, got {num_layers}")
        if vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {vocab_size}")
        if num_layers > 10:
            logger.warning(f"Large number of layers ({num_layers}) may impact performance")
        if vocab_size > 100000:
            logger.warning(f"Large vocabulary size ({vocab_size}) may impact performance")
        self.num_layers = num_layers
        self.vocab_size = vocab_size
        
        # Default configurations if not provided
        if codebook_sizes is None:
            # Larger codebooks for lower layers
            codebook_sizes = [min(vocab_size * 4, 8192)]
            for i in range(1, num_layers):
                codebook_sizes.append(codebook_sizes[-1] // 2)
        
        if context_sizes is None:
            # Smaller contexts for higher layers
            context_sizes = [32]
            for i in range(1, num_layers):
                context_sizes.append(max(context_sizes[-1] // 2, 4))
        
        if pattern_lengths is None:
            # Pattern lengths for matching at each layer
            pattern_lengths = [8]
            for i in range(1, num_layers):
                pattern_lengths.append(max(pattern_lengths[-1] // 2, 2))
        
        if similarity_thresholds is None:
            # Higher threshold for lower layers (more precise matching)
            similarity_thresholds = [0.9]
            for i in range(1, num_layers):
                similarity_thresholds.append(max(similarity_thresholds[-1] - 0.1, 0.5))
        
        # Ensure all lists have the correct length
        assert len(codebook_sizes) == num_layers
        assert len(context_sizes) == num_layers
        assert len(pattern_lengths) == num_layers
        assert len(similarity_thresholds) == num_layers
        
        # Initialize codebooks and context windows for each layer
        self.codebooks = [Codebook(layer=i, max_size=size) for i, size in enumerate(codebook_sizes)]
        self.contexts = [ContextWindow(layer=i, max_length=size) for i, size in enumerate(context_sizes)]
        self.pattern_lengths = pattern_lengths
        self.similarity_thresholds = similarity_thresholds
        
        # Statistics and metrics
        self.stats = {
            "tokens_processed": 0,
            "exact_matches": [0] * num_layers,
            "approximate_matches": [0] * num_layers,
            "new_entries": [0] * num_layers,
            "prediction_accuracy": [0.0] * num_layers,
            "prediction_attempts": [0] * num_layers,
        }
        
        # For tracking prediction accuracy
        self.last_predictions = [[] for _ in range(num_layers)]
    
    def encode_token(self, token: int) -> List[int]:
        """
        Encode a single token through the hierarchy.
        Returns the indices at each layer.

        Args:
            token: Token to encode (must be in valid range)

        Returns:
            List of indices for each layer

        Raises:
            ValueError: If token is invalid
        """
        if not isinstance(token, int):
            raise TypeError(f"token must be an integer, got {type(token)}")
        if not 0 <= token < self.vocab_size:
            raise ValueError(f"token {token} out of vocabulary range [0, {self.vocab_size})")
        indices = []
        
        # Check if our last prediction was correct (for accuracy tracking)
        # This checks the prediction we made for the previous token
        if len(self.last_predictions[0]) > 0:
            # Get the actual token that came after our previous context
            actual_token = token  # The token we're encoding now
            predicted_token = self.last_predictions[0][0][0]  # Most likely prediction
            self.stats["prediction_attempts"][0] += 1
            if predicted_token == actual_token:
                self.stats["prediction_accuracy"][0] += 1
        
        # First, make a prediction for the next token based on current context
        # (before updating context with this token)
        predictions = self.predict_next()
        # Store predictions for accuracy tracking for the next token
        self.last_predictions[0] = predictions
        
        # Add the token to the context
        self.contexts[0].update(token)
        
        # Get the pattern at the bottom layer (including the new token for next prediction)
        pattern = self.contexts[0].get_pattern(self.pattern_lengths[0])
        
        # Log encoding details
        logger.debug(f"Encoding token {token}, pattern: {pattern}")
        
        # Find the best match in the codebook
        idx, similarity = self.codebooks[0].find_best_match(
            pattern, threshold=self.similarity_thresholds[0]
        )
        
        # Log matching details
        logger.debug(f"Matched entry {idx} with similarity {similarity}")
        
        if similarity == 1.0:
            self.stats["exact_matches"][0] += 1
        elif idx == len(self.codebooks[0].entries) - 1:  # If it's a new entry
            self.stats["new_entries"][0] += 1
        else:
            self.stats["approximate_matches"][0] += 1
        
        indices.append(idx)
        
        # Update transitions from previous state for bottom layer
        # We need to update transitions based on the context before and after adding the token
        # But we've already updated the context, so we need to reconstruct the previous context
        if len(pattern) >= 1:  # We need at least the token we just added
            # Reconstruct previous context (before adding current token)
            if len(self.contexts[0].indices) > 1:  # We had previous context
                # Get the context pattern before we added the current token
                prev_context_length = min(len(self.contexts[0].indices) - 1, self.pattern_lengths[0])
                if prev_context_length > 0:
                    prev_context_indices = list(self.contexts[0].indices)[:-1]  # Remove last token
                    prev_context_pattern = prev_context_indices[-prev_context_length:]
                    
                    # Find the entry for the previous context
                    prev_idx = self.codebooks[0].find_exact_match(prev_context_pattern)
                    if prev_idx is not None:
                        # Update transition from previous context to current context
                        self.codebooks[0].update_transitions(prev_idx, idx)
                        # Log transition update
                        logger.debug(f"Updated transition from {prev_idx} to {idx}")
        
        # Process higher layers
        for layer in range(1, self.num_layers):
            # Update the context with the index from the layer below
            self.contexts[layer].update(indices[layer-1])
            
            # Get the pattern at this layer
            pattern = self.contexts[layer].get_pattern(self.pattern_lengths[layer])
            
            if not pattern:  # If we don't have enough context yet
                idx = 0  # Default index
            else:
                # Find the best match in the codebook
                idx, similarity = self.codebooks[layer].find_best_match(
                    pattern, threshold=self.similarity_thresholds[layer]
                )
                
                if similarity == 1.0:
                    self.stats["exact_matches"][layer] += 1
                elif idx == len(self.codebooks[layer].entries) - 1:  # If it's a new entry
                    self.stats["new_entries"][layer] += 1
                else:
                    self.stats["approximate_matches"][layer] += 1
            
            indices.append(idx)
            
            # Update transitions from previous state
            if len(pattern) > 1:
                prev_idx = self.codebooks[layer].find_exact_match(pattern[:-1])
                if prev_idx is not None:
                    self.codebooks[layer].update_transitions(prev_idx, idx)
        
        self.stats["tokens_processed"] += 1
        return indices
    
    def encode_sequence(self, tokens: List[int]) -> List[List[int]]:
        """
        Encode a sequence of tokens.
        Returns a list of indices for each layer for each token.

        Args:
            tokens: List of tokens to encode

        Returns:
            List of indices for each token at each layer

        Raises:
            ValueError: If tokens list is invalid
        """
        if not isinstance(tokens, list):
            raise TypeError(f"tokens must be a list, got {type(tokens)}")
        if not tokens:
            raise ValueError("tokens list cannot be empty")
        all_indices = []
        for token in tokens:
            indices = self.encode_token(token)
            all_indices.append(indices)
        return all_indices
    
    def predict_next(self) -> List[Tuple[int, float]]:
        """
        Predict the next token based on current context.
        Returns a list of (token, probability) tuples.
        """
        # Get the current pattern at the bottom layer
        pattern = self.contexts[0].get_pattern(self.pattern_lengths[0])

        # Log current pattern
        logger.debug(f"Current pattern: {pattern}")
        
        if not pattern:  # If we don't have enough context yet
            logger.debug("No pattern available")
            return []
        
        # Find the exact match in the codebook
        idx = self.codebooks[0].find_exact_match(pattern)

        # Log exact match result
        logger.debug(f"Exact match index: {idx}")
        
        if idx is None:  # If no exact match
            # Find the best approximate match
            idx, _ = self.codebooks[0].find_best_match(
                pattern, threshold=self.similarity_thresholds[0]
            )
            # Log approximate match result
            logger.debug(f"Approximate match index: {idx}")
        
        # Check if the index is valid
        if idx < 0 or idx >= len(self.codebooks[0].entries):
            logger.warning(f"Invalid index: {idx}")
            return []
        
        # Get predictions from the bottom layer (these are transitions to other codebook entries)
        predictions = self.codebooks[0].predict_next(idx)

        # Log codebook predictions
        logger.debug(f"Codebook predictions: {predictions}")
        
        # Convert codebook entry transitions to token predictions
        token_predictions = []
        if predictions:
            for pred_idx, prob in predictions:
                if pred_idx < len(self.codebooks[0].entries):
                    entry = self.codebooks[0].entries[pred_idx]
                    # For entries in the bottom layer, the pattern consists of actual tokens
                    # If this entry's pattern extends our current pattern, 
                    # the next token is the next token in this entry's pattern
                    if len(entry.pattern) > len(pattern):
                        # Look for our pattern in this entry's pattern
                        # Our pattern should be a prefix of the entry's pattern
                        if entry.pattern[:len(pattern)] == pattern:
                            # Our pattern is a prefix, so the next token is the next token in the entry
                            next_token = entry.pattern[len(pattern)]
                            token_predictions.append((next_token, prob))
                            # Log prediction found
                            logger.debug(f"Found prediction: token {next_token}, prob {prob}")
        
        # Sort by probability
        token_predictions.sort(key=lambda x: x[1], reverse=True)

        # Log final predictions
        logger.debug(f"Final token predictions: {token_predictions}")
        
        return token_predictions
    
    def get_stats(self) -> Dict[str, Any]:
        """Get current statistics and metrics."""
        stats = self.stats.copy()
    
        # Calculate percentages
        for layer in range(self.num_layers):
            if stats["prediction_attempts"][layer] > 0:
                stats[f"accuracy_layer_{layer}"] = (
                    stats["prediction_accuracy"][layer] / stats["prediction_attempts"][layer]
                )
            else:
                stats[f"accuracy_layer_{layer}"] = 0.0
            
            total_matches = (
                stats["exact_matches"][layer] + 
                stats["approximate_matches"][layer] + 
                stats["new_entries"][layer]
            )
        
            if total_matches > 0:
                stats[f"exact_match_rate_layer_{layer}"] = stats["exact_matches"][layer] / total_matches
                stats[f"approx_match_rate_layer_{layer}"] = stats["approximate_matches"][layer] / total_matches
                stats[f"new_entry_rate_layer_{layer}"] = stats["new_entries"][layer] / total_matches
            else:
                stats[f"exact_match_rate_layer_{layer}"] = 0.0
                stats[f"approx_match_rate_layer_{layer}"] = 0.0
                stats[f"new_entry_rate_layer_{layer}"] = 0.0
    
        # Add codebook sizes
        for layer in range(self.num_layers):
            stats[f"codebook_size_layer_{layer}"] = len(self.codebooks[layer])
    
        return stats
    
    def save(self, path: str):
        """Save the model to a directory."""
        if not isinstance(path, str):
            raise TypeError(f"path must be a string, got {type(path)}")
        if not path.strip():
            raise ValueError("path cannot be empty")

        try:
            os.makedirs(path, exist_ok=True)
            logger.info(f"Saving model to {path}")
        except Exception as e:
            logger.error(f"Error creating directory {path}: {e}")
            raise
    
        # Save configuration
        config = {
            "num_layers": self.num_layers,
            "vocab_size": self.vocab_size,
            "pattern_lengths": self.pattern_lengths,
            "similarity_thresholds": self.similarity_thresholds,
            "stats": self.stats
        }
    
        with open(os.path.join(path, "config.json"), "w") as f:
            json.dump(config, f, indent=2)
    
        # Save codebooks
        for layer in range(self.num_layers):
            codebook_data = []
            for entry in self.codebooks[layer].entries:
                codebook_data.append({
                    "pattern": entry.pattern,
                    "frequency": entry.frequency,
                    "transitions": entry.transitions,
                    "recency": entry.recency
                })
        
            with open(os.path.join(path, f"codebook_layer_{layer}.json"), "w") as f:
                json.dump(codebook_data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'HierarchicalCodebookModel':
        """Load a model from a directory."""
        if not isinstance(path, str):
            raise TypeError(f"path must be a string, got {type(path)}")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Model directory not found: {path}")
        if not os.path.isdir(path):
            raise ValueError(f"Path is not a directory: {path}")

        config_path = os.path.join(path, "config.json")
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"Model config not found: {config_path}")

        try:
            with open(config_path, "r") as f:
                config = json.load(f)
            logger.info(f"Loading model from {path}")
        except Exception as e:
            logger.error(f"Error loading model config from {path}: {e}")
            raise
    
        model = cls(
            num_layers=config["num_layers"],
            vocab_size=config["vocab_size"],
            pattern_lengths=config["pattern_lengths"],
            similarity_thresholds=config["similarity_thresholds"]
        )
    
        model.stats = config["stats"]
    
        # Load codebooks
        for layer in range(model.num_layers):
            with open(os.path.join(path, f"codebook_layer_{layer}.json"), "r") as f:
                codebook_data = json.load(f)
        
            for entry_data in codebook_data:
                idx = model.codebooks[layer].add_entry(entry_data["pattern"])
                entry = model.codebooks[layer].entries[idx]
                entry.frequency = entry_data["frequency"]
                # JSON object keys are strings, but codebook indices are integers.
                entry.transitions = {
                    int(index): count for index, count in entry_data["transitions"].items()
                }
                entry.recency = entry_data["recency"]
    
        return model 