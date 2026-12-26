"""A training seed controls both random sources, without global state changes."""

import json
from pathlib import Path
import random
import subprocess
import sys
from unittest.mock import Mock

import numpy as np

from fraclm import CodebookTrainer, DataProcessor, HierarchicalCodebookModel, SimpleTokenizer


ROOT = Path(__file__).resolve().parent.parent


def test_training_cli_repeats_artifacts(tmp_path):
    # Diverse windows fill the small CLI model's codebook, exercising maintenance.
    data = tmp_path / "training.txt"
    data.write_text("".join(random.Random(123).choices("abcdefghijklmnopqrstuvwxyz", k=650)), encoding="utf-8")
    artifacts = []
    for name in ("first", "second"):
        output = tmp_path / name
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "main.py"), "--mode", "train",
             "--data_path", str(data), "--save_dir", str(output), "--num_layers", "1",
             "--vocab_size", "32", "--update_interval", "500", "--gen_length", "0", "--seed", "42"],
            cwd=tmp_path, capture_output=True, text=True, timeout=120,
        )
        assert result.returncode == 0, result.stderr
        final = output / "final_model"
        # A full codebook reaches the sampling threshold even if no similar pair is merged.
        assert len(json.loads((final / "codebook_layer_0.json").read_text())) >= 0.8 * 512
        artifacts.append({p.name: p.read_bytes() for p in [final / "config.json", *final.glob("codebook_layer_*.json")]})
    assert artifacts[0].keys() == {"config.json", "codebook_layer_0.json"}
    assert artifacts[0] == artifacts[1]


def test_injected_python_rng_repeats_shuffle_without_global_state():
    texts = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
    tokenizer = SimpleTokenizer(vocab_size=32)
    tokenizer.fit(texts, min_freq=1)
    original_state = random.getstate()
    first = DataProcessor(tokenizer, rng=random.Random(42)).prepare_data(texts)
    assert first == DataProcessor(tokenizer, rng=random.Random(42)).prepare_data(texts)
    assert first != DataProcessor(tokenizer, rng=random.Random(43)).prepare_data(texts)
    assert random.getstate() == original_state


def test_injected_numpy_rng_is_used_in_codebook_maintenance(tmp_path):
    model = HierarchicalCodebookModel(num_layers=1, codebook_sizes=[4])
    for value in range(4):
        model.codebooks[0].add_entry([value, value])
    # Wrap the seeded generator to verify that the actual maintenance call reaches it.
    rng = Mock(wraps=np.random.default_rng(42))
    original_state = np.random.get_state()
    trainer = CodebookTrainer(model, save_path=str(tmp_path), verbose=False, rng=rng)
    trainer._merge_similar_entries(model.codebooks[0])
    rng.choice.assert_called_once_with(4, 4, replace=True)
    current_state = np.random.get_state()
    assert current_state[0] == original_state[0]
    np.testing.assert_array_equal(current_state[1], original_state[1])
    assert current_state[2:] == original_state[2:]
