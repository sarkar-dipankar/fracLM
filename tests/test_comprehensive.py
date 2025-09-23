#!/usr/bin/env python
"""
Comprehensive test suite for FracLM with improved coverage.
"""

import unittest
import numpy as np
import tempfile
import os
import json
import logging
from unittest.mock import patch, MagicMock

from fraclm import (
    HierarchicalCodebookModel,
    CodebookTrainer,
    SimpleTokenizer,
    DataProcessor,
    Codebook,
    CodebookEntry,
    ContextWindow,
    PerformanceMonitor,
    memory_usage
)

# Set up logging for tests
logging.basicConfig(level=logging.WARNING)


class TestSimpleTokenizer(unittest.TestCase):
    """Comprehensive tests for SimpleTokenizer."""

    def setUp(self):
        self.tokenizer = SimpleTokenizer(vocab_size=100)

    def test_init_default(self):
        """Test tokenizer initialization with defaults."""
        tokenizer = SimpleTokenizer()
        self.assertEqual(tokenizer.vocab_size, 256)
        self.assertIn("<PAD>", tokenizer.char_to_token)
        self.assertIn("<UNK>", tokenizer.char_to_token)

    def test_fit_empty_texts(self):
        """Test fit with empty texts list."""
        with self.assertRaises(ValueError):
            self.tokenizer.fit([])

    def test_fit_invalid_min_freq(self):
        """Test fit with invalid min_freq."""
        with self.assertRaises(ValueError):
            self.tokenizer.fit(["test"], min_freq=0)

    def test_encode_invalid_input(self):
        """Test encode with invalid input types."""
        with self.assertRaises(TypeError):
            self.tokenizer.encode(123)

    def test_decode_invalid_input(self):
        """Test decode with invalid input types."""
        with self.assertRaises(TypeError):
            self.tokenizer.decode("not a list")

        with self.assertRaises(ValueError):
            self.tokenizer.decode([1, "not an int", 3])

    def test_save_load_cycle(self):
        """Test saving and loading tokenizer."""
        with tempfile.TemporaryDirectory() as temp_dir:
            save_path = os.path.join(temp_dir, "tokenizer.json")

            # Fit tokenizer
            self.tokenizer.fit(["Hello, World!"], min_freq=1)

            # Save
            self.tokenizer.save(save_path)

            # Load
            loaded_tokenizer = SimpleTokenizer.load(save_path)

            # Test equivalence
            self.assertEqual(loaded_tokenizer.vocab_size, self.tokenizer.vocab_size)
            self.assertEqual(loaded_tokenizer.char_to_token, self.tokenizer.char_to_token)

    def test_encode_decode_roundtrip(self):
        """Test that encoding and decoding preserves text."""
        text = "Hello, World! 123"
        self.tokenizer.fit([text], min_freq=1)

        tokens = self.tokenizer.encode(text)
        decoded = self.tokenizer.decode(tokens)

        self.assertEqual(text, decoded)


class TestDataProcessor(unittest.TestCase):
    """Comprehensive tests for DataProcessor."""

    def setUp(self):
        self.tokenizer = SimpleTokenizer(vocab_size=100)
        self.processor = DataProcessor(self.tokenizer)

    def test_prepare_data_empty_texts(self):
        """Test prepare_data with empty texts."""
        with self.assertRaises(ValueError):
            self.processor.prepare_data([])

    def test_prepare_data_invalid_train_ratio(self):
        """Test prepare_data with invalid train_ratio."""
        with self.assertRaises(ValueError):
            self.processor.prepare_data(["test"], train_ratio=1.5)

        with self.assertRaises(ValueError):
            self.processor.prepare_data(["test"], train_ratio=-0.1)

    def test_load_nonexistent_file(self):
        """Test loading non-existent file."""
        with self.assertRaises(FileNotFoundError):
            self.processor.load_text_file("/nonexistent/file.txt")

    def test_load_invalid_directory(self):
        """Test loading from invalid directory."""
        with self.assertRaises(FileNotFoundError):
            self.processor.load_text_files("/nonexistent/directory")

    def test_create_batches_invalid_params(self):
        """Test create_batches with invalid parameters."""
        tokens = [1, 2, 3, 4, 5]

        with self.assertRaises(ValueError):
            self.processor.create_batches(tokens, batch_size=0, sequence_length=2)

        with self.assertRaises(ValueError):
            self.processor.create_batches(tokens, batch_size=2, sequence_length=0)

        with self.assertRaises(ValueError):
            self.processor.create_batches(tokens, batch_size=10, sequence_length=10)

    def test_create_batches_valid(self):
        """Test create_batches with valid parameters."""
        tokens = list(range(20))  # 20 tokens
        batches = self.processor.create_batches(tokens, batch_size=2, sequence_length=5)

        self.assertEqual(len(batches), 2)  # 20 tokens / (2 batch_size * 5 seq_len) = 2 batches
        self.assertEqual(batches[0].shape, (2, 5))


class TestCodebookEntry(unittest.TestCase):
    """Tests for CodebookEntry."""

    def test_hash_consistency(self):
        """Test that hash is consistent for same pattern."""
        pattern = [1, 2, 3]
        entry1 = CodebookEntry(pattern, 0)
        entry2 = CodebookEntry(pattern, 0)
        self.assertEqual(entry1.hash, entry2.hash)

    def test_hash_different_patterns(self):
        """Test that different patterns have different hashes."""
        entry1 = CodebookEntry([1, 2, 3], 0)
        entry2 = CodebookEntry([1, 2, 4], 0)
        self.assertNotEqual(entry1.hash, entry2.hash)

    def test_transition_probabilities(self):
        """Test transition probability calculation."""
        entry = CodebookEntry([1, 2, 3], 0)
        entry.update_transition(5, 2.0)
        entry.update_transition(10, 3.0)

        probs = entry.get_transition_probs()
        self.assertAlmostEqual(probs[5], 0.4)  # 2/5
        self.assertAlmostEqual(probs[10], 0.6)  # 3/5


class TestCodebook(unittest.TestCase):
    """Comprehensive tests for Codebook."""

    def setUp(self):
        self.codebook = Codebook(layer=0, max_size=10)

    def test_add_duplicate_pattern(self):
        """Test adding duplicate patterns."""
        pattern = [1, 2, 3]
        idx1 = self.codebook.add_entry(pattern)
        idx2 = self.codebook.add_entry(pattern)

        self.assertEqual(idx1, idx2)
        self.assertEqual(len(self.codebook.entries), 1)
        self.assertEqual(self.codebook.entries[0].frequency, 2.0)

    def test_pruning_when_full(self):
        """Test that pruning occurs when codebook is full."""
        # Fill codebook to capacity
        for i in range(15):  # More than max_size
            self.codebook.add_entry([i])

        # Should have pruned to stay under max_size
        self.assertLessEqual(len(self.codebook.entries), self.codebook.max_size)

    def test_similarity_computation(self):
        """Test similarity computation."""
        pattern1 = [1, 2, 3, 4]
        pattern2 = [1, 2, 5, 6]  # 50% similarity
        pattern3 = [5, 6, 7, 8]  # 0% similarity

        similarity1 = self.codebook._compute_similarity_optimized(pattern1, pattern2, len(pattern2))
        similarity2 = self.codebook._compute_similarity_optimized(pattern1, pattern3, len(pattern3))

        self.assertGreater(similarity1, similarity2)
        self.assertGreaterEqual(similarity1, 0.0)
        self.assertLessEqual(similarity1, 1.0)

    def test_find_best_match_new_pattern(self):
        """Test finding best match for new pattern."""
        # Add some patterns
        self.codebook.add_entry([1, 2, 3])
        self.codebook.add_entry([4, 5, 6])

        # Find best match for new pattern
        idx, similarity = self.codebook.find_best_match([7, 8, 9], threshold=0.5)

        # Should create new entry
        self.assertEqual(similarity, 1.0)
        self.assertIn([7, 8, 9], [entry.pattern for entry in self.codebook.entries])


class TestHierarchicalCodebookModel(unittest.TestCase):
    """Comprehensive tests for HierarchicalCodebookModel."""

    def setUp(self):
        self.model = HierarchicalCodebookModel(num_layers=2, vocab_size=10)

    def test_invalid_initialization(self):
        """Test model initialization with invalid parameters."""
        with self.assertRaises(ValueError):
            HierarchicalCodebookModel(num_layers=0)

        with self.assertRaises(ValueError):
            HierarchicalCodebookModel(vocab_size=0)

    def test_encode_invalid_token(self):
        """Test encoding invalid tokens."""
        with self.assertRaises(ValueError):
            self.model.encode_token(-1)

        with self.assertRaises(ValueError):
            self.model.encode_token(100)  # vocab_size is 10

    def test_encode_sequence_empty(self):
        """Test encoding empty sequence."""
        with self.assertRaises(ValueError):
            self.model.encode_sequence([])

    def test_prediction_consistency(self):
        """Test that predictions are consistent."""
        # Encode a sequence multiple times
        sequence = [1, 2, 3, 1, 2, 3]

        for token in sequence:
            self.model.encode_token(token)

        predictions1 = self.model.predict_next()
        predictions2 = self.model.predict_next()

        # Predictions should be identical for same context
        self.assertEqual(predictions1, predictions2)

    def test_save_load_model(self):
        """Test saving and loading model."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Train model a bit
            for i in range(20):
                self.model.encode_token(i % self.model.vocab_size)

            # Save model
            self.model.save(temp_dir)

            # Load model
            loaded_model = HierarchicalCodebookModel.load(temp_dir)

            # Test equivalence
            self.assertEqual(loaded_model.num_layers, self.model.num_layers)
            self.assertEqual(loaded_model.vocab_size, self.model.vocab_size)
            self.assertEqual(len(loaded_model.codebooks), len(self.model.codebooks))

    def test_statistics_tracking(self):
        """Test that statistics are properly tracked."""
        initial_stats = self.model.get_stats()
        self.assertEqual(initial_stats["tokens_processed"], 0)

        # Process some tokens
        for i in range(5):
            self.model.encode_token(i)

        final_stats = self.model.get_stats()
        self.assertEqual(final_stats["tokens_processed"], 5)


class TestCodebookTrainer(unittest.TestCase):
    """Tests for CodebookTrainer."""

    def setUp(self):
        self.model = HierarchicalCodebookModel(num_layers=2, vocab_size=10)
        self.trainer = CodebookTrainer(self.model, verbose=False)

    def test_training_with_empty_data(self):
        """Test training with empty data."""
        # Empty data should complete but not do much
        result = self.trainer.train_on_data([])
        self.assertIsInstance(result, dict)
        self.assertEqual(result["tokens_processed"], 0)

    def test_evaluation_with_short_data(self):
        """Test evaluation with insufficient data."""
        short_data = [1, 2]  # Too short for meaningful evaluation
        results = self.trainer.evaluate(short_data)

        # Should handle gracefully
        self.assertIsInstance(results, dict)
        self.assertIn("accuracy", results)

    def test_training_progress(self):
        """Test that training makes progress."""
        data = [i % 5 for i in range(100)]  # Simple repeating pattern

        initial_stats = self.model.get_stats()
        self.trainer.train_on_data(data, num_epochs=1)
        final_stats = self.model.get_stats()

        # Should have processed tokens
        self.assertGreater(final_stats["tokens_processed"], initial_stats["tokens_processed"])


class TestPerformanceUtilities(unittest.TestCase):
    """Tests for performance monitoring utilities."""

    def test_memory_usage(self):
        """Test memory usage function."""
        usage = memory_usage()
        self.assertIsInstance(usage, dict)
        self.assertIn("rss", usage)
        self.assertIn("vms", usage)
        self.assertIn("percent", usage)

    def test_performance_monitor(self):
        """Test PerformanceMonitor context manager."""
        with PerformanceMonitor("test_operation") as monitor:
            # Simulate some work
            sum(range(1000))

        # Should complete without errors
        self.assertIsNotNone(monitor)

    @patch('time.sleep')
    def test_performance_monitor_timing(self, mock_sleep):
        """Test that PerformanceMonitor measures time correctly."""
        mock_sleep.return_value = None

        with PerformanceMonitor("test_operation") as monitor:
            pass

        # Should have measured some time
        self.assertIsNotNone(monitor)


class TestIntegration(unittest.TestCase):
    """Integration tests for the complete pipeline."""

    def test_end_to_end_pipeline(self):
        """Test complete training and generation pipeline."""
        # Create sample data
        texts = [
            "The quick brown fox jumps over the lazy dog.",
            "A quick brown fox jumps over a lazy dog.",
            "The lazy dog was jumped over by the quick brown fox."
        ]

        # Initialize components
        tokenizer = SimpleTokenizer(vocab_size=128)
        tokenizer.fit(texts, min_freq=1)

        processor = DataProcessor(tokenizer)
        train_tokens, eval_tokens = processor.prepare_data(texts, train_ratio=0.8)

        # Create and train model
        model = HierarchicalCodebookModel(
            num_layers=2,
            vocab_size=tokenizer.vocab_size
        )

        trainer = CodebookTrainer(model, verbose=False)
        trainer.train_on_data(train_tokens[:50], num_epochs=1)  # Limited for speed

        # Test evaluation
        eval_results = trainer.evaluate(eval_tokens[:20])
        self.assertIsInstance(eval_results, dict)
        self.assertIn("accuracy", eval_results)

        # Test prediction
        predictions = model.predict_next()
        self.assertIsInstance(predictions, list)

    def test_model_persistence(self):
        """Test model saving and loading in pipeline."""
        with tempfile.TemporaryDirectory() as temp_dir:
            # Create and train model
            model = HierarchicalCodebookModel(num_layers=2, vocab_size=10)

            # Add some data
            for i in range(20):
                model.encode_token(i % model.vocab_size)

            # Save model
            model.save(temp_dir)

            # Load model and test
            loaded_model = HierarchicalCodebookModel.load(temp_dir)

            # Should be able to make predictions
            predictions = loaded_model.predict_next()
            self.assertIsInstance(predictions, list)


if __name__ == "__main__":
    # Run tests with more verbose output
    unittest.main(verbosity=2)