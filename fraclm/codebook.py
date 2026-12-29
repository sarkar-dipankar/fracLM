import numpy as np
from typing import List, Dict, Tuple, Optional, Deque
from collections import deque
import hashlib
import logging

# Set up logging
logger = logging.getLogger(__name__)

class CodebookEntry:
    """
    Represents a single entry in a codebook.
    """
    def __init__(self, pattern: List[int], layer: int):
        self.pattern = pattern
        self.frequency = 1.0
        self.transitions: Dict[int, float] = {}  # Maps to other entry indices
        self.recency = 1.0  # For LRU-based pruning
        self.layer = layer
        self.hash = self._compute_hash()
        # Cache for pattern length to avoid repeated computation
        self.pattern_length = len(pattern)
    
    def _compute_hash(self) -> str:
        """Compute a hash for this pattern using SHA-256."""
        pattern_str = ','.join(map(str, self.pattern))
        return hashlib.sha256(pattern_str.encode()).hexdigest()
    
    def update_frequency(self, increment: float = 1.0):
        """Update the frequency of this entry."""
        self.frequency += increment
    
    def update_transition(self, next_index: int, increment: float = 1.0):
        """Update the transition probability to another entry."""
        if next_index in self.transitions:
            self.transitions[next_index] += increment
        else:
            self.transitions[next_index] = increment
    
    def get_transition_probs(self) -> Dict[int, float]:
        """Get normalized transition probabilities."""
        total = sum(self.transitions.values())
        if total == 0:
            return {}
        return {idx: count/total for idx, count in self.transitions.items()}
    
    def __repr__(self):
        return f"CodebookEntry(pattern={self.pattern}, freq={self.frequency:.1f}, transitions={len(self.transitions)})"


class Codebook:
    """
    A collection of codebook entries for a specific layer.
    """
    def __init__(self, layer: int, max_size: int = 1024):
        self.layer = layer
        self.max_size = max_size
        self.entries: List[CodebookEntry] = []
        self.lookup_table: Dict[str, int] = {}  # Maps pattern hash to entry index
        # Add length-based indexing for more efficient approximate matching
        self.length_index: Dict[int, List[int]] = {}  # Maps pattern length to entry indices
        # Cache for hash computations to avoid repeated calculations
        self._hash_cache: Dict[tuple, str] = {}
    
    def add_entry(self, pattern: List[int]) -> int:
        """
        Add a new entry to the codebook.
        Returns the index of the entry.
        """
        entry = CodebookEntry(pattern, self.layer)
        pattern_hash = entry.hash
        
        # Check if pattern already exists
        if pattern_hash in self.lookup_table:
            idx = self.lookup_table[pattern_hash]
            self.entries[idx].update_frequency()
            return idx
        
        # Add new entry
        if len(self.entries) >= self.max_size:
            self._prune_entries()
        
        idx = len(self.entries)
        self.entries.append(entry)
        self.lookup_table[pattern_hash] = idx
        
        # Update length index
        pattern_length = entry.pattern_length
        if pattern_length not in self.length_index:
            self.length_index[pattern_length] = []
        self.length_index[pattern_length].append(idx)
        
        return idx
    
    def find_exact_match(self, pattern: List[int]) -> Optional[int]:
        """Find an exact match for the pattern in the codebook."""
        # Use tuple for faster hashing and caching
        pattern_tuple = tuple(pattern)

        # Check cache first
        if pattern_tuple in self._hash_cache:
            pattern_hash = self._hash_cache[pattern_tuple]
        else:
            pattern_str = ','.join(map(str, pattern))
            pattern_hash = hashlib.sha256(pattern_str.encode()).hexdigest()
            # Cache the result (limit cache size to prevent memory issues)
            if len(self._hash_cache) < 10000:
                self._hash_cache[pattern_tuple] = pattern_hash

        return self.lookup_table.get(pattern_hash)
    
    def find_best_match(self, pattern: List[int], threshold: float = 0.7) -> Tuple[int, float]:
        """
        Find the best matching entry for the pattern.
        Returns (index, similarity) tuple.
        """
        # Try exact match first
        exact_match = self.find_exact_match(pattern)
        if exact_match is not None:
            return exact_match, 1.0
        
        # Fall back to approximate matching using length index for efficiency
        pattern_length = len(pattern)
        best_idx = -1
        best_similarity = 0.0
        
        # Check entries with similar lengths first
        candidate_indices = []
        for length in range(max(1, pattern_length - 2), pattern_length + 3):
            if length in self.length_index:
                candidate_indices.extend(self.length_index[length])
        
        # If no candidates found, use all entries
        if not candidate_indices:
            candidate_indices = range(len(self.entries))
        
        # Calculate similarities for candidates
        for idx in candidate_indices:
            if idx >= len(self.entries):  # Skip invalid indices
                logger.warning(f"Skipping invalid index {idx} in similarity calculation")
                continue
            entry = self.entries[idx]
            similarity = self._compute_similarity_optimized(pattern, entry.pattern, entry.pattern_length)
            if similarity > best_similarity:
                best_similarity = similarity
                best_idx = idx
        
        if best_similarity >= threshold and best_idx != -1:
            return best_idx, best_similarity
        
        # If no good match, add a new entry
        new_idx = self.add_entry(pattern)
        return new_idx, 1.0
    
    def _compute_similarity_optimized(self, pattern1: List[int], pattern2: List[int], pattern2_length: int) -> float:
        """
        Compute similarity between two patterns with optimizations.
        Returns a value between 0 (no similarity) and 1 (identical).
        """
        len1 = len(pattern1)
        len2 = pattern2_length  # Use cached length
        
        # If lengths are very different, similarity is low
        if abs(len1 - len2) > min(len1, len2) // 2:
            return 0.0
        
        # For patterns of different lengths, use the shorter one
        min_len = min(len1, len2)
        matches = sum(1 for i in range(min_len) if pattern1[i] == pattern2[i])
        
        # Early exit if too few matches
        if matches < min_len * 0.3:  # Less than 30% matches
            return 0.0
        
        # Position-weighted similarity
        weighted_matches = 0
        for i in range(min_len):
            if pattern1[i] == pattern2[i]:
                # More recent matches are more important
                weight = 1.0 - 0.5 * (min_len - i - 1) / min_len
                weighted_matches += weight
        
        return weighted_matches / min_len
    
    def _compute_similarity(self, pattern1: List[int], pattern2: List[int]) -> float:
        """
        Compute similarity between two patterns.
        Returns a value between 0 (no similarity) and 1 (identical).
        """
        # Simple implementation using Jaccard similarity
        len1, len2 = len(pattern1), len(pattern2)
        
        # If lengths are very different, similarity is low
        if abs(len1 - len2) > min(len1, len2) // 2:
            return 0.0
        
        # For patterns of different lengths, use the shorter one
        min_len = min(len1, len2)
        matches = sum(1 for i in range(min_len) if pattern1[i] == pattern2[i])
        
        # Position-weighted similarity
        weighted_matches = 0
        for i in range(min_len):
            if pattern1[i] == pattern2[i]:
                # More recent matches are more important
                weight = 1.0 - 0.5 * (min_len - i - 1) / min_len
                weighted_matches += weight
        
        return weighted_matches / min_len
    
    def _prune_entries(self):
        """Remove least useful entries when codebook is full."""
        # Simple strategy: remove entries with lowest frequency * recency
        if not self.entries:
            return

        scores = [entry.frequency * entry.recency for entry in self.entries]
        min_idx = np.argmin(scores)

        logger.debug(f"Pruning entry at index {min_idx} from codebook layer {self.layer}")

        # Remove the entry safely
        self._remove_entry_at_index(min_idx)

    def _remove_entry_at_index(self, idx: int):
        """Safely remove an entry at the given index and update all data structures."""
        if idx < 0 or idx >= len(self.entries):
            logger.warning(f"Invalid index {idx} for removal in codebook layer {self.layer}")
            return

        removed_entry = self.entries[idx]

        # Remove from lookup table
        if removed_entry.hash in self.lookup_table:
            del self.lookup_table[removed_entry.hash]

        # Remove from length index
        pattern_length = removed_entry.pattern_length
        if pattern_length in self.length_index:
            if idx in self.length_index[pattern_length]:
                self.length_index[pattern_length].remove(idx)
            if not self.length_index[pattern_length]:
                del self.length_index[pattern_length]

        # Remove the entry from the list
        self.entries.pop(idx)

        # Transition targets are positions in the same list. Drop edges to the
        # removed entry and shift later destinations along with their entries.
        for entry in self.entries:
            entry.transitions = {
                (target - 1 if target > idx else target): count
                for target, count in entry.transitions.items()
                if target != idx
            }

        # Rebuild lookup table and length index to avoid corruption
        self._rebuild_indices()

    def _rebuild_indices(self):
        """Rebuild lookup table and length index from current entries."""
        self.lookup_table.clear()
        self.length_index.clear()

        for idx, entry in enumerate(self.entries):
            # Rebuild lookup table
            self.lookup_table[entry.hash] = idx

            # Rebuild length index
            pattern_length = entry.pattern_length
            if pattern_length not in self.length_index:
                self.length_index[pattern_length] = []
            self.length_index[pattern_length].append(idx)
    
    def update_transitions(self, from_idx: int, to_idx: int):
        """Update transition probabilities between entries."""
        if 0 <= from_idx < len(self.entries) and 0 <= to_idx < len(self.entries):
            self.entries[from_idx].update_transition(to_idx)
    
    def predict_next(self, current_idx: int) -> List[Tuple[int, float]]:
        """
        Predict the next likely indices based on transition probabilities.
        Returns a list of (index, probability) tuples.
        """
        if not (0 <= current_idx < len(self.entries)):
            return []
        
        transitions = self.entries[current_idx].get_transition_probs()
        return sorted(transitions.items(), key=lambda x: x[1], reverse=True)
    
    def __len__(self):
        return len(self.entries)
    
    def __repr__(self):
        return f"Codebook(layer={self.layer}, entries={len(self.entries)}/{self.max_size})"


class ContextWindow:
    """
    Maintains a sliding window of indices at a specific layer.
    """
    def __init__(self, layer: int, max_length: int = 32):
        self.layer = layer
        self.max_length = max_length
        self.indices: Deque[int] = deque(maxlen=max_length)
    
    def update(self, index: int):
        """Add a new index to the context window."""
        self.indices.append(index)
    
    def get_pattern(self, length: Optional[int] = None) -> List[int]:
        """Get the current pattern in the context window."""
        if length is None or length > len(self.indices):
            return list(self.indices)
        return list(self.indices)[-length:]
    
    def __len__(self):
        return len(self.indices)
    
    def __repr__(self):
        return f"ContextWindow(layer={self.layer}, size={len(self.indices)}/{self.max_length})" 