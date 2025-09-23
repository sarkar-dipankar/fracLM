import unittest
import numpy as np
import tempfile
import os
from fraclm.model import HierarchicalCodebookModel

class TestHierarchicalCodebookModel(unittest.TestCase):
    def test_init(self):
        model = HierarchicalCodebookModel(num_layers=3, vocab_size=256)
        self.assertEqual(model.num_layers, 3)
        self.assertEqual(model.vocab_size, 256)
        self.assertEqual(len(model.codebooks), 3)
        self.assertEqual(len(model.contexts), 3)
    
    def test_encode_token(self):
        model = HierarchicalCodebookModel(num_layers=2, vocab_size=10)
        token = 5
        indices = model.encode_token(token)
        
        # Should return indices for each layer
        self.assertEqual(len(indices), 2)
        self.assertEqual(model.stats["tokens_processed"], 1)
    
    def test_encode_sequence(self):
        model = HierarchicalCodebookModel(num_layers=2, vocab_size=10)
        tokens = [1, 2, 3, 4, 5]
        all_indices = model.encode_sequence(tokens)
        
        # Should return indices for each token at each layer
        self.assertEqual(len(all_indices), 5)
        self.assertEqual(len(all_indices[0]), 2)
        self.assertEqual(model.stats["tokens_processed"], 5)
    
    def test_predict_next(self):
        model = HierarchicalCodebookModel(num_layers=2, vocab_size=10)
        tokens = [1, 2, 3, 4, 5]
        
        # Encode some tokens first
        for token in tokens:
            model.encode_token(token)
        
        # Then make a prediction
        predictions = model.predict_next()
        
        # Should return a list of (token, probability) tuples
        self.assertIsInstance(predictions, list)
    
    def test_get_stats(self):
        model = HierarchicalCodebookModel(num_layers=2, vocab_size=10)
        tokens = [1, 2, 3, 4, 5]
        
        # Encode some tokens
        for token in tokens:
            model.encode_token(token)
        
        stats = model.get_stats()
        
        # Should return a dictionary with stats
        self.assertIsInstance(stats, dict)
        self.assertIn("tokens_processed", stats)
        self.assertEqual(stats["tokens_processed"], 5)
        self.assertIn("accuracy_layer_0", stats)
        self.assertIn("codebook_size_layer_0", stats)

    def test_invalid_parameters(self):
        """Test model creation with invalid parameters."""
        with self.assertRaises(ValueError):
            HierarchicalCodebookModel(num_layers=0)

        with self.assertRaises(ValueError):
            HierarchicalCodebookModel(vocab_size=0)

    def test_invalid_token_encoding(self):
        """Test encoding invalid tokens."""
        model = HierarchicalCodebookModel(num_layers=2, vocab_size=10)

        with self.assertRaises(ValueError):
            model.encode_token(-1)

        with self.assertRaises(ValueError):
            model.encode_token(10)  # Outside vocab range

        with self.assertRaises(TypeError):
            model.encode_token("not an int")

    def test_save_load(self):
        """Test model save and load functionality."""
        model = HierarchicalCodebookModel(num_layers=2, vocab_size=10)

        # Train model a bit
        tokens = [1, 2, 3, 4, 5]
        for token in tokens:
            model.encode_token(token)

        with tempfile.TemporaryDirectory() as temp_dir:
            # Save model
            model.save(temp_dir)

            # Load model
            loaded_model = HierarchicalCodebookModel.load(temp_dir)

            # Test that key properties are preserved
            self.assertEqual(loaded_model.num_layers, model.num_layers)
            self.assertEqual(loaded_model.vocab_size, model.vocab_size)
            self.assertEqual(len(loaded_model.codebooks), len(model.codebooks))

    def test_prediction_after_training(self):
        """Test that model can make predictions after training."""
        model = HierarchicalCodebookModel(num_layers=2, vocab_size=5)

        # Train on a simple repeating pattern
        pattern = [1, 2, 3, 1, 2, 3, 1, 2, 3]
        for token in pattern:
            model.encode_token(token)

        # Should be able to make predictions
        predictions = model.predict_next()
        self.assertIsInstance(predictions, list)
        # After seeing pattern 1,2,3 repeatedly, might predict something
        # (exact prediction depends on internal state)

    def test_empty_sequence_encoding(self):
        """Test encoding empty sequence."""
        model = HierarchicalCodebookModel(num_layers=2, vocab_size=10)

        with self.assertRaises(ValueError):
            model.encode_sequence([])

        with self.assertRaises(TypeError):
            model.encode_sequence("not a list")

if __name__ == '__main__':
    unittest.main()