"""Boundary tests for cleaning and tokenizing and chunking."""

import pytest

from pipeline import chunk, clean, tokenize


def test_clean_handles_none_and_collapses_all_whitespace():
    assert clean(None) == ""
    assert clean("  alpha\n\t beta   gamma  ") == "alpha beta gamma"


def test_tokenize_splits_punctuation_and_keeps_numbers():
    assert tokenize("Don't split co-operate in 30 days.") == [
        "don",
        "t",
        "split",
        "co",
        "operate",
        "30",
        "days",
    ]


def test_tokenize_returns_empty_list_for_punctuation_only():
    assert tokenize("... ?! ") == []
    assert tokenize("") == []


def test_chunk_at_exact_size_returns_one_chunk():
    assert chunk("one two three", size=3, overlap=0) == ["one two three"]


def test_chunk_one_word_past_size_returns_short_tail():
    assert chunk("one two three four", size=3, overlap=0) == [
        "one two three",
        "four",
    ]


def test_chunk_with_size_one_returns_each_word():
    assert chunk("one two three", size=1, overlap=0) == ["one", "two", "three"]


@pytest.mark.parametrize("overlap", [3, 4])
def test_chunk_rejects_overlap_at_or_above_size(overlap):
    with pytest.raises(ValueError):
        chunk("one two three", size=3, overlap=overlap)


def test_chunk_empty_text_returns_no_chunks():
    assert chunk("   ", size=3, overlap=1) == []
