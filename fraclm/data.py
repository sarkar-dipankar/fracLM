import numpy as np
from typing import List, Dict, Tuple, Optional, Any, Union
import os
import json
import random
import logging
from collections import Counter

# Set up logging
logger = logging.getLogger(__name__)

class SimpleTokenizer:
    """
    A simple character-level tokenizer.
    """
    def __init__(self, vocab_size: int = 256):
        self.vocab_size = vocab_size
        self.char_to_token = {}
        self.token_to_char = {}
        
        # Special tokens
        self.PAD_TOKEN = 0
        self.UNK_TOKEN = 1
        self.BOS_TOKEN = 2
        self.EOS_TOKEN = 3
        
        # Initialize with special tokens
        self.char_to_token["<PAD>"] = self.PAD_TOKEN
        self.char_to_token["<UNK>"] = self.UNK_TOKEN
        self.char_to_token["<BOS>"] = self.BOS_TOKEN
        self.char_to_token["<EOS>"] = self.EOS_TOKEN
        
        self.token_to_char[self.PAD_TOKEN] = "<PAD>"
        self.token_to_char[self.UNK_TOKEN] = "<UNK>"
        self.token_to_char[self.BOS_TOKEN] = "<BOS>"
        self.token_to_char[self.EOS_TOKEN] = "<EOS>"
        
        # Initialize with ASCII characters
        for i in range(32, 127):
            char = chr(i)
            token = i + 4  # Offset for special tokens
            if token < vocab_size:
                self.char_to_token[char] = token
                self.token_to_char[token] = char
    
    def fit(self, texts: List[str], min_freq: int = 5):
        """
        Build vocabulary from texts.

        Args:
            texts: List of text strings
            min_freq: Minimum frequency for a character to be included

        Raises:
            ValueError: If texts is empty or min_freq is invalid
        """
        if not texts:
            raise ValueError("texts cannot be empty")
        if min_freq < 1:
            raise ValueError("min_freq must be at least 1")

        logger.info(f"Building vocabulary from {len(texts)} texts with min_freq={min_freq}")
        # Count character frequencies
        counter = Counter()
        for text in texts:
            counter.update(text)
        
        # Sort by frequency
        chars = [char for char, count in counter.most_common() 
                if count >= min_freq]
        
        # Add characters to vocabulary (up to vocab_size)
        next_token = len(self.char_to_token)
        for char in chars:
            if char not in self.char_to_token and next_token < self.vocab_size:
                self.char_to_token[char] = next_token
                self.token_to_char[next_token] = char
                next_token += 1
    
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """
        Encode text to token indices.

        Args:
            text: Input text string
            add_special_tokens: Whether to add BOS/EOS tokens

        Returns:
            List of token indices

        Raises:
            TypeError: If text is not a string
        """
        if not isinstance(text, str):
            raise TypeError(f"text must be a string, got {type(text)}")
        tokens = []
        
        if add_special_tokens:
            tokens.append(self.BOS_TOKEN)
        
        for char in text:
            token = self.char_to_token.get(char, self.UNK_TOKEN)
            tokens.append(token)
        
        if add_special_tokens:
            tokens.append(self.EOS_TOKEN)
        
        return tokens
    
    def decode(self, tokens: List[int]) -> str:
        """
        Decode token indices to text.

        Args:
            tokens: List of token indices

        Returns:
            Decoded text string

        Raises:
            TypeError: If tokens is not a list
            ValueError: If tokens contains invalid values
        """
        if not isinstance(tokens, list):
            raise TypeError(f"tokens must be a list, got {type(tokens)}")
        if not all(isinstance(token, int) for token in tokens):
            raise ValueError("all tokens must be integers")
        chars = []
        for token in tokens:
            char = self.token_to_char.get(token, "<UNK>")
            if char not in ["<PAD>", "<BOS>", "<EOS>"]:
                chars.append(char)
        
        return "".join(chars)
    
    def save(self, path: str):
        """Save tokenizer to a file."""
        data = {
            "vocab_size": self.vocab_size,
            "char_to_token": self.char_to_token,
            "token_to_char": {str(k): v for k, v in self.token_to_char.items()}
        }
        
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
    
    @classmethod
    def load(cls, path: str) -> 'SimpleTokenizer':
        """Load tokenizer from a file."""
        with open(path, "r") as f:
            data = json.load(f)
        
        tokenizer = cls(vocab_size=data["vocab_size"])
        tokenizer.char_to_token = data["char_to_token"]
        tokenizer.token_to_char = {int(k): v for k, v in data["token_to_char"].items()}
        
        return tokenizer


class DataProcessor:
    """
    Process and prepare data for training and evaluation.
    """
    def __init__(self, tokenizer: SimpleTokenizer, rng: Optional[random.Random] = None):
        self.tokenizer = tokenizer
        # Preserve the global-random behavior for callers that do not supply a generator.
        self.rng = rng if rng is not None else random
    
    def prepare_data(
        self,
        texts: List[str],
        train_ratio: float = 0.9,
        add_special_tokens: bool = False,
        shuffle: bool = True
    ) -> Tuple[List[int], List[int]]:
        """
        Prepare data for training and evaluation.

        Args:
            texts: List of text strings
            train_ratio: Ratio of data to use for training (0.0 to 1.0)
            add_special_tokens: Whether to add BOS/EOS tokens
            shuffle: Whether to shuffle the order of texts (preserves sequence structure)

        Returns:
            Tuple of (train_tokens, eval_tokens)
        """
        # Validate inputs
        if not texts:
            raise ValueError("texts cannot be empty")
        if not 0.0 <= train_ratio <= 1.0:
            raise ValueError("train_ratio must be between 0.0 and 1.0")

        logger.info(f"Preparing data from {len(texts)} texts, train_ratio={train_ratio}")

        # Shuffle texts before processing if requested
        # This preserves sequence structure within each text
        if shuffle:
            logger.debug("Shuffling text order")
            texts = texts.copy()  # Don't modify original list
            self.rng.shuffle(texts)

        # Encode all texts
        all_tokens = []
        for text in texts:
            tokens = self.tokenizer.encode(text, add_special_tokens=add_special_tokens)
            all_tokens.extend(tokens)

        # Split into train and eval
        split_idx = int(len(all_tokens) * train_ratio)
        train_tokens = all_tokens[:split_idx]
        eval_tokens = all_tokens[split_idx:]

        logger.info(f"Data prepared: {len(train_tokens)} train tokens, {len(eval_tokens)} eval tokens")

        return train_tokens, eval_tokens
    
    def load_text_file(self, file_path: str) -> str:
        """Load text from a file."""
        if not isinstance(file_path, str):
            raise TypeError(f"file_path must be a string, got {type(file_path)}")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        try:
            with open(file_path, "r", encoding="utf-8") as f:
                content = f.read()
            logger.info(f"Loaded text file: {file_path} ({len(content)} characters)")
            return content
        except Exception as e:
            logger.error(f"Error loading file {file_path}: {e}")
            raise
    
    def load_text_files(self, directory: str, extension: str = ".txt") -> List[str]:
        """Load all text files from a directory."""
        if not isinstance(directory, str):
            raise TypeError(f"directory must be a string, got {type(directory)}")
        if not os.path.exists(directory):
            raise FileNotFoundError(f"Directory not found: {directory}")
        if not os.path.isdir(directory):
            raise ValueError(f"Path is not a directory: {directory}")

        texts = []
        try:
            for filename in os.listdir(directory):
                if filename.endswith(extension):
                    file_path = os.path.join(directory, filename)
                    text = self.load_text_file(file_path)
                    texts.append(text)
            logger.info(f"Loaded {len(texts)} text files from {directory}")
            return texts
        except Exception as e:
            logger.error(f"Error loading files from directory {directory}: {e}")
            raise
    
    def create_batches(
        self,
        tokens: List[int],
        batch_size: int,
        sequence_length: int
    ) -> List[np.ndarray]:
        """
        Create batches of sequences for training.

        Args:
            tokens: List of token indices
            batch_size: Number of sequences per batch
            sequence_length: Length of each sequence

        Returns:
            List of batches, each a numpy array of shape (batch_size, sequence_length)

        Raises:
            ValueError: If parameters are invalid
        """
        if not isinstance(tokens, list):
            raise TypeError(f"tokens must be a list, got {type(tokens)}")
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        if sequence_length <= 0:
            raise ValueError(f"sequence_length must be positive, got {sequence_length}")
        if len(tokens) < batch_size * sequence_length:
            raise ValueError(f"Not enough tokens ({len(tokens)}) for batch_size={batch_size} and sequence_length={sequence_length}")
        # Ensure tokens is a multiple of (batch_size * sequence_length)
        num_batches = len(tokens) // (batch_size * sequence_length)
        if num_batches == 0:
            raise ValueError("Not enough tokens to create even one batch")

        tokens = tokens[:num_batches * batch_size * sequence_length]

        try:
            # Use more efficient array operations
            tokens_array = np.array(tokens[:num_batches * batch_size * sequence_length], dtype=np.int32)
            tokens_reshaped = tokens_array.reshape(num_batches, batch_size, sequence_length)

            # Convert to list of batches more efficiently
            batches = [tokens_reshaped[i] for i in range(num_batches)]

            logger.info(f"Created {len(batches)} batches of shape ({batch_size}, {sequence_length})")
            return batches
        except Exception as e:
            logger.error(f"Error creating batches: {e}")
            raise 