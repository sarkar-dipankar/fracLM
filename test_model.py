import unittest
import numpy as np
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

if __name__ == '__main__':
    unittest.main()