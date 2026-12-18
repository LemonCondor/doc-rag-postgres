import pytest

from app.chunking import chunk_text


def test_empty_text_gives_no_chunk():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_short_text_single_chunk():
    assert chunk_text("Bonjour le monde", chunk_size=800) == ["Bonjour le monde"]


def test_chunks_respect_size_and_overlap():
    text = " ".join(f"mot{i}" for i in range(500))
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 for c in chunks)
    # Le début du chunk suivant reprend des mots de la fin du précédent.
    first_words = set(chunks[0].split())
    second_words = set(chunks[1].split())
    assert first_words & second_words


def test_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("texte", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("texte", chunk_size=100, overlap=100)
