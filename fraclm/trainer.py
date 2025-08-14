import numpy as np
from typing import List, Dict, Tuple, Optional, Any, Callable
import time
import os
import json
from tqdm import tqdm

from .model import HierarchicalCodebookModel

class CodebookTrainer:
    """
    Trainer for the Hierarchical Lossy Codebook Model.
    """
    def __init__(
        self, 
        model: HierarchicalCodebookModel,
        update_interval: int = 1000,
        eval_interval: int = 5000,
        save_interval: int = 10000,
        save_path: str = "./models",
        verbose: bool = True
    ):
        self.model = model
        self.update_interval = update_interval
        self.eval_interval = eval_interval
        self.save_interval = save_interval
        self.save_path = save_path
        self.verbose = verbose
        
        # Training statistics
        self.train_stats = {
            "tokens_processed": 0,
            "updates_performed": 0,
            "training_time": 0.0,
            "evaluation_results": [],
        }
        
        # Ensure save directory exists
        os.makedirs(save_path, exist_ok=True)
    
    def train_on_data(
        self, 
        data: List[int], 
        num_epochs: int = 1,
        batch_size: int = 1024,
        eval_data: Optional[List[int]] = None,
        callback: Optional[Callable[[Dict[str, Any]], None]] = None
    ):
        """
        Train the model on a dataset.
        
        Args:
            data: List of token indices
            num_epochs: Number of training epochs
            batch_size: Number of tokens to process before reporting progress
            eval_data: Optional evaluation data
            callback: Optional callback function called after each evaluation
        """
        start_time = time.time()
        total_tokens = len(data) * num_epochs
        tokens_processed = 0
        
        for epoch in range(num_epochs):
            if self.verbose:
                print(f"Epoch {epoch+1}/{num_epochs}")
            
            # Process data in batches for progress reporting
            for i in range(0, len(data), batch_size):
                batch = data[i:i+batch_size]
                
                # Process each token in the batch
                for token in batch:
                    self.model.encode_token(token)
                    tokens_processed += 1
                    
                    # Perform periodic updates
                    if tokens_processed % self.update_interval == 0:
                        self._update_codebooks()
                        self.train_stats["updates_performed"] += 1
                    
                    # Evaluate model periodically
                    if eval_data is not None and tokens_processed % self.eval_interval == 0:
                        eval_results = self.evaluate(eval_data)
                        self.train_stats["evaluation_results"].append({
                            "tokens_processed": tokens_processed,
                            "results": eval_results
                        })
                        
                        if callback is not None:
                            callback_data = {
                                "tokens_processed": tokens_processed,
                                "total_tokens": total_tokens,
                                "epoch": epoch + 1,
                                "num_epochs": num_epochs,
                                "eval_results": eval_results,
                                "model_stats": self.model.get_stats()
                            }
                            callback(callback_data)
                    
                    # Save model periodically
                    if tokens_processed % self.save_interval == 0:
                        self._save_checkpoint(tokens_processed)
                
                # Report progress
                if self.verbose:
                    progress = (tokens_processed / total_tokens) * 100
                    print(f"Progress: {progress:.2f}% ({tokens_processed}/{total_tokens} tokens)")
        
        # Final update and save
        self._update_codebooks()
        self._save_checkpoint(tokens_processed, is_final=True)
        
        # Update training stats
        self.train_stats["tokens_processed"] = tokens_processed
        self.train_stats["training_time"] = time.time() - start_time
        
        return self.train_stats
    
    def _update_codebooks(self):
        """
        Update the codebooks based on recent patterns.
        This is where the learning algorithm is implemented.
        """
        # For each layer, optimize the codebook
        for layer in range(self.model.num_layers):
            codebook = self.model.codebooks[layer]
            
            # Prune rarely used entries
            self._prune_rare_entries(codebook)
            
            # Merge similar entries if beneficial
            self._merge_similar_entries(codebook)
    
    def _prune_rare_entries(self, codebook):
        """Prune rarely used entries from the codebook."""
        # Only prune if the codebook is getting full
        if len(codebook.entries) < codebook.max_size * 0.9:
            return
        
        # Calculate a threshold based on frequency and recency
        frequencies = [entry.frequency * entry.recency for entry in codebook.entries]
        if not frequencies:
            return
            
        threshold = np.percentile(frequencies, 10)  # Remove bottom 10%
        
        # Identify entries to remove
        indices_to_remove = []
        for idx, entry in enumerate(codebook.entries):
            if entry.frequency * entry.recency < threshold:
                indices_to_remove.append(idx)
        
        # Remove entries (from highest index to lowest to avoid shifting issues)
        for idx in sorted(indices_to_remove, reverse=True):
            # Remove the entry
            removed_entry = codebook.entries.pop(idx)
            
            # Remove from lookup table
            if removed_entry.hash in codebook.lookup_table:
                del codebook.lookup_table[removed_entry.hash]
            
            # Update all indices in the lookup table
            codebook.lookup_table = {h: (i if i < idx else i-1) 
                                   for h, i in codebook.lookup_table.items()}
            
            # Update length index
            pattern_length = removed_entry.pattern_length
            if pattern_length in codebook.length_index:
                # Remove the index from the list
                if idx in codebook.length_index[pattern_length]:
                    codebook.length_index[pattern_length].remove(idx)
                
                # Update all indices in the list
                codebook.length_index[pattern_length] = [
                    (i if i < idx else i-1) 
                    for i in codebook.length_index[pattern_length]
                ]
                
                # Remove empty lists
                if not codebook.length_index[pattern_length]:
                    del codebook.length_index[pattern_length]
    
    def _merge_similar_entries(self, codebook):
        """Merge very similar entries in the codebook."""
        # Only consider merging if the codebook is getting full
        if len(codebook.entries) < codebook.max_size * 0.8:
            return
        
        # Find pairs of entries with high similarity
        pairs_to_merge = []
        
        # This is an expensive operation, so we'll sample entries
        num_entries = len(codebook.entries)
        sample_size = min(100, num_entries)
        
        if sample_size < 2:
            return
            
        indices = np.random.choice(num_entries, sample_size, replace=False)
        
        for i in range(len(indices)):
            for j in range(i+1, len(indices)):
                idx1, idx2 = indices[i], indices[j]
                entry1, entry2 = codebook.entries[idx1], codebook.entries[idx2]
                
                # Skip if patterns have different lengths
                if entry1.pattern_length != entry2.pattern_length:
                    continue
                
                # Compute similarity using optimized method
                similarity = codebook._compute_similarity_optimized(
                    entry1.pattern, entry2.pattern, entry2.pattern_length)
                
                # If very similar, consider merging
                if similarity > 0.9:
                    # Prefer keeping the entry with higher frequency
                    if entry1.frequency >= entry2.frequency:
                        pairs_to_merge.append((idx2, idx1))  # Merge idx2 into idx1
                    else:
                        pairs_to_merge.append((idx1, idx2))  # Merge idx1 into idx2
        
        # Merge entries (from highest index to lowest to avoid shifting issues)
        pairs_to_merge.sort(reverse=True)
        
        merged_count = 0
        for source_idx, target_idx in pairs_to_merge:
            # Adjust indices if previous merges have shifted them
            adjusted_source_idx = source_idx - sum(1 for p in pairs_to_merge[:merged_count] if p[0] > source_idx)
            adjusted_target_idx = target_idx - sum(1 for p in pairs_to_merge[:merged_count] if p[0] > target_idx)
            
            if (adjusted_source_idx >= len(codebook.entries) or 
                adjusted_target_idx >= len(codebook.entries) or
                adjusted_source_idx < 0 or adjusted_target_idx < 0):
                continue  # Skip if indices are no longer valid
                
            # Merge source into target
            source_entry = codebook.entries[adjusted_source_idx]
            target_entry = codebook.entries[adjusted_target_idx]
            
            # Update target frequency
            target_entry.frequency += source_entry.frequency
            
            # Merge transitions
            for next_idx, count in source_entry.transitions.items():
                if next_idx in target_entry.transitions:
                    target_entry.transitions[next_idx] += count
                else:
                    target_entry.transitions[next_idx] = count
            
            # Remove source entry
            codebook.entries.pop(adjusted_source_idx)
            
            # Update lookup table
            source_hash = source_entry.hash
            if source_hash in codebook.lookup_table:
                del codebook.lookup_table[source_hash]
                
            # Update all indices in the lookup table
            codebook.lookup_table = {h: (i if i < adjusted_source_idx else i-1) 
                                   for h, i in codebook.lookup_table.items()}
            
            # Update length index
            pattern_length = source_entry.pattern_length
            if pattern_length in codebook.length_index:
                # Remove the index from the list
                if adjusted_source_idx in codebook.length_index[pattern_length]:
                    codebook.length_index[pattern_length].remove(adjusted_source_idx)
                
                # Update all indices in the list
                codebook.length_index[pattern_length] = [
                    (i if i < adjusted_source_idx else i-1) 
                    for i in codebook.length_index[pattern_length]
                ]
                
                # Remove empty lists
                if not codebook.length_index[pattern_length]:
                    del codebook.length_index[pattern_length]
            
            merged_count += 1
    
    def evaluate(self, eval_data: List[int], max_tokens: int = 1000) -> Dict[str, Any]:
        """
        Evaluate the model on a dataset.
        
        Args:
            eval_data: List of token indices
            max_tokens: Maximum number of tokens to evaluate
        
        Returns:
            Dictionary of evaluation metrics
        """
        # Limit evaluation data size
        eval_data = eval_data[:max_tokens]
        
        # Create a copy of the model for evaluation
        # This ensures training state is not affected
        model_copy = HierarchicalCodebookModel(
            num_layers=self.model.num_layers,
            vocab_size=self.model.vocab_size,
            pattern_lengths=self.model.pattern_lengths,
            similarity_thresholds=self.model.similarity_thresholds
        )
        
        # Copy codebooks (shallow copy is sufficient)
        for layer in range(self.model.num_layers):
            model_copy.codebooks[layer] = self.model.codebooks[layer]
        
        # Metrics to track
        metrics = {
            "accuracy": 0.0,
            "perplexity": 0.0,
            "top_k_accuracy": {1: 0.0, 3: 0.0, 5: 0.0, 10: 0.0},
            "layer_accuracy": [0.0] * self.model.num_layers
        }
        
        # Process each token
        correct_predictions = 0
        log_likelihood_sum = 0.0
        
        for i in range(len(eval_data) - 1):
            # Current token
            token = eval_data[i]
            
            # Next token (ground truth)
            next_token = eval_data[i + 1]
            
            # Encode the current token
            model_copy.encode_token(token)
            
            # Predict the next token
            predictions = model_copy.predict_next()
            
            # Check if prediction is correct
            if predictions and predictions[0][0] == next_token:
                correct_predictions += 1
            
            # Calculate log likelihood
            token_prob = 0.0
            for pred_token, prob in predictions:
                if pred_token == next_token:
                    token_prob = prob
                    break
            
            # Add a small epsilon to avoid log(0)
            token_prob = max(token_prob, 1e-10)
            log_likelihood_sum += np.log(token_prob)
            
            # Calculate top-k accuracy
            for k in metrics["top_k_accuracy"].keys():
                top_k_tokens = [t for t, _ in predictions[:k]]
                if next_token in top_k_tokens:
                    metrics["top_k_accuracy"][k] += 1
        
        # Calculate final metrics
        num_predictions = len(eval_data) - 1
        if num_predictions > 0:
            metrics["accuracy"] = correct_predictions / num_predictions
            
            # Perplexity = exp(-avg_log_likelihood)
            avg_log_likelihood = log_likelihood_sum / num_predictions
            metrics["perplexity"] = np.exp(-avg_log_likelihood)
            
            # Top-k accuracy
            for k in metrics["top_k_accuracy"].keys():
                metrics["top_k_accuracy"][k] /= num_predictions
        
        return metrics
    
    def _save_checkpoint(self, tokens_processed: int, is_final: bool = False):
        """Save a checkpoint of the model."""
        if is_final:
            path = os.path.join(self.save_path, "final_model")
        else:
            path = os.path.join(self.save_path, f"checkpoint_{tokens_processed}")
        
        self.model.save(path)
        
        # Save trainer stats
        with open(os.path.join(path, "trainer_stats.json"), "w") as f:
            json.dump(self.train_stats, f, indent=2)
        
        if self.verbose:
            print(f"Model saved to {path}")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get training statistics."""
        stats = self.train_stats.copy()
        stats["model_stats"] = self.model.get_stats()
        return stats 