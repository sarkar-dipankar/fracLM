import unittest
import numpy as np
from fraclm.codebook import CodebookEntry, Codebook, ContextWindow

class TestCodebookEntry(unittest.TestCase):
    def test_init(self):
        pattern = [1, 2, 3]
        entry = CodebookEntry(pattern, 0)
        self.assertEqual(entry.pattern, pattern)
        self.assertEqual(entry.frequency, 1.0)
        self.assertEqual(entry.layer, 0)
        self.assertIsInstance(entry.hash, str)
    
    def test_update_frequency(self):
        entry = CodebookEntry([1, 2, 3], 0)
        entry.update_frequency(2.0)
        self.assertEqual(entry.frequency, 3.0)
    
    def test_update_transition(self):
        entry = CodebookEntry([1, 2, 3], 0)
        entry.update_transition(5, 2.0)
        self.assertEqual(entry.transitions[5], 2.0)
        
        entry.update_transition(5, 1.0)
        self.assertEqual(entry.transitions[5], 3.0)
    
    def test_get_transition_probs(self):
        entry = CodebookEntry([1, 2, 3], 0)
        entry.update_transition(5, 2.0)
        entry.update_transition(10, 3.0)
        
        probs = entry.get_transition_probs()
        self.assertAlmostEqual(probs[5], 2.0/5.0)
        self.assertAlmostEqual(probs[10], 3.0/5.0)

class TestCodebook(unittest.TestCase):
    def test_init(self):
        codebook = Codebook(0, 100)
        self.assertEqual(codebook.layer, 0)
        self.assertEqual(codebook.max_size, 100)
        self.assertEqual(len(codebook.entries), 0)
    
    def test_add_entry(self):
        codebook = Codebook(0, 100)
        pattern = [1, 2, 3]
        idx = codebook.add_entry(pattern)
        
        self.assertEqual(len(codebook.entries), 1)
        self.assertEqual(codebook.entries[idx].pattern, pattern)
        self.assertIn(codebook.entries[idx].hash, codebook.lookup_table)
    
    def test_find_exact_match(self):
        codebook = Codebook(0, 100)
        pattern = [1, 2, 3]
        idx = codebook.add_entry(pattern)
        
        found_idx = codebook.find_exact_match(pattern)
        self.assertEqual(found_idx, idx)
        
        not_found = codebook.find_exact_match([4, 5, 6])
        self.assertIsNone(not_found)
    
    def test_find_best_match(self):
        codebook = Codebook(0, 100)
        pattern1 = [1, 2, 3]
        pattern2 = [1, 2, 4]
        
        idx1 = codebook.add_entry(pattern1)
        idx2 = codebook.add_entry(pattern2)
        
        # Exact match
        found_idx, similarity = codebook.find_best_match(pattern1, 0.7)
        self.assertEqual(found_idx, idx1)
        self.assertEqual(similarity, 1.0)
        
        # Approximate match
        query_pattern = [1, 2, 5]  # Similar to pattern1
        found_idx, similarity = codebook.find_best_match(query_pattern, 0.7)
        self.assertGreaterEqual(similarity, 0.7)
    
    def test_update_transitions(self):
        codebook = Codebook(0, 100)
        pattern1 = [1, 2, 3]
        pattern2 = [4, 5, 6]
        
        idx1 = codebook.add_entry(pattern1)
        idx2 = codebook.add_entry(pattern2)
        
        codebook.update_transitions(idx1, idx2)
        transitions = codebook.entries[idx1].get_transition_probs()
        self.assertIn(idx2, transitions)
    
    def test_predict_next(self):
        codebook = Codebook(0, 100)
        pattern1 = [1, 2, 3]
        pattern2 = [4, 5, 6]
        
        idx1 = codebook.add_entry(pattern1)
        idx2 = codebook.add_entry(pattern2)
        
        codebook.update_transitions(idx1, idx2)
        predictions = codebook.predict_next(idx1)
        
        self.assertEqual(len(predictions), 1)
        self.assertEqual(predictions[0][0], idx2)

class TestContextWindow(unittest.TestCase):
    def test_init(self):
        window = ContextWindow(0, 5)
        self.assertEqual(window.layer, 0)
        self.assertEqual(window.max_length, 5)
        self.assertEqual(len(window.indices), 0)
    
    def test_update(self):
        window = ContextWindow(0, 3)
        window.update(1)
        window.update(2)
        window.update(3)
        
        self.assertEqual(list(window.indices), [1, 2, 3])
        
        # Test that it maintains max length
        window.update(4)
        self.assertEqual(list(window.indices), [2, 3, 4])
    
    def test_get_pattern(self):
        window = ContextWindow(0, 5)
        window.update(1)
        window.update(2)
        window.update(3)
        
        pattern = window.get_pattern()
        self.assertEqual(pattern, [1, 2, 3])
        
        pattern = window.get_pattern(2)
        self.assertEqual(pattern, [2, 3])

if __name__ == '__main__':
    unittest.main()