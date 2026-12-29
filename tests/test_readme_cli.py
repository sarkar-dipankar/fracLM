"""Regression checks for README generation and evaluation after saving a model."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

from fraclm import HierarchicalCodebookModel, SimpleTokenizer
from fraclm.codebook import Codebook
from scripts.main import main, prepare_data


def test_evaluation_uses_the_training_vocabulary(tmp_path):
    tokenizer = SimpleTokenizer()
    tokenizer.fit(["aΩ"], min_freq=1)
    data = tmp_path / "held-out.txt"
    data.write_text("aΩλ", encoding="utf-8")
    args = SimpleNamespace(mode="evaluate", data_path=str(data), vocab_size=256)

    used, _, train, evaluation = prepare_data(args, tokenizer=tokenizer)

    assert used is tokenizer
    assert train + evaluation == [
        tokenizer.BOS_TOKEN,
        tokenizer.char_to_token["a"],
        tokenizer.char_to_token["Ω"],
        tokenizer.UNK_TOKEN,
        tokenizer.EOS_TOKEN,
    ]
    assert "λ" not in tokenizer.char_to_token


def test_evaluate_passes_unknown_characters_to_the_model_as_unk(tmp_path):
    model_dir = tmp_path / "final_model"
    HierarchicalCodebookModel(num_layers=1).save(str(model_dir))
    tokenizer = SimpleTokenizer()
    tokenizer.fit(["aΩ"], min_freq=1)
    tokenizer.save(str(tmp_path / "tokenizer.json"))
    held_out = tmp_path / "held-out.txt"
    held_out.write_text("a" * 25 + "λ", encoding="utf-8")
    argv = [
        "main.py", "--mode", "evaluate", "--model_path", str(model_dir),
        "--save_dir", str(tmp_path), "--data_path", str(held_out),
    ]

    with patch.object(sys, "argv", argv), patch("scripts.main.evaluate_model") as evaluate:
        assert main() == 0
    assert evaluate.call_args.args[2][-2:] == [tokenizer.UNK_TOKEN, tokenizer.EOS_TOKEN]


def test_evaluate_rejects_a_missing_file_without_creating_a_sample(tmp_path, caplog):
    model_dir = tmp_path / "final_model"
    HierarchicalCodebookModel(num_layers=1).save(str(model_dir))
    SimpleTokenizer().save(str(tmp_path / "tokenizer.json"))
    missing = tmp_path / "missing.txt"
    argv = [
        "main.py", "--mode", "evaluate", "--model_path", str(model_dir),
        "--save_dir", str(tmp_path), "--data_path", str(missing),
    ]

    with patch.object(sys, "argv", argv):
        assert main() == 1
    assert not missing.exists()
    assert str(missing) in caplog.text


def test_load_restores_integer_transition_indices(tmp_path):
    model = HierarchicalCodebookModel(num_layers=1, vocab_size=10, pattern_lengths=[2])
    model.encode_sequence([1, 2, 3, 1, 2])
    original = [entry.transitions for entry in model.codebooks[0].entries]
    assert any(original)
    model.save(str(tmp_path))

    restored = HierarchicalCodebookModel.load(str(tmp_path))
    assert [entry.transitions for entry in restored.codebooks[0].entries] == original


def test_prediction_continues_when_a_full_window_slides():
    model = HierarchicalCodebookModel(num_layers=1, vocab_size=10, pattern_lengths=[2])
    # The observed transition from [1, 2] to [2, 3] predicts 3.
    model.encode_sequence([1, 2, 3, 1, 2])
    assert model.predict_next() == [(3, 1.0)]


def test_pruning_preserves_surviving_transition_targets():
    book = Codebook(layer=0, max_size=4)
    for token in [10, 11, 12, 13]:
        book.add_entry([token])
    for target in range(4):
        book.entries[0].update_transition(target, increment=target + 1)
    book._remove_entry_at_index(1)
    assert book.entries[0].transitions == {0: 1, 1: 3, 2: 4}
