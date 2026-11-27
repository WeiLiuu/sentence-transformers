from __future__ import annotations

import pytest

from sentence_transformers.sentence_transformer.modules.tokenizer import PhraseTokenizer, WhitespaceTokenizer


def test_whitespace_tokenizer_set_vocab_accepts_iterator():
    tokenizer = WhitespaceTokenizer(vocab=iter(["hello", "world"]), stop_words=[])

    assert list(tokenizer.get_vocab()) == ["hello", "world"]
    assert tokenizer.tokenize("hello world") == [0, 1]


def test_phrase_tokenizer_set_vocab_accepts_iterator():
    pytest.importorskip("nltk")
    tokenizer = PhraseTokenizer(vocab=iter(["New_York", "City"]), stop_words=[])

    assert list(tokenizer.get_vocab()) == ["New_York", "City"]
    assert tokenizer.tokenize("New York City") == [0, 1]
