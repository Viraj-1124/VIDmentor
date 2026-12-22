import pytest

from app.services.chunking import (
    create_chunks,
    count_tokens
)


def sample_segments():

    return [
        {
            "text": (
                f"Segment {i}. "
                "Machine learning models learn patterns "
                "from training data and make predictions."
            ),
            "start_ms": i * 5000,
            "end_ms": (i + 1) * 5000
        }
        for i in range(20)
    ]


def test_empty_transcript():

    chunks = create_chunks([])

    assert chunks == []


def test_single_segment():

    segments = [{
        "text": "Introduction to machine learning.",
        "start_ms": 0,
        "end_ms": 5000
    }]

    chunks = create_chunks(segments)

    assert len(chunks) == 1

    assert chunks[0].start_ms == 0

    assert chunks[0].end_ms == 5000

    assert chunks[0].text == segments[0]["text"]


def test_token_limit():

    chunks = create_chunks(
        sample_segments(),
        chunk_size=80,
        chunk_overlap=20
    )

    assert len(chunks) > 1

    for chunk in chunks:

        assert chunk.token_count <= 80

        assert count_tokens(
            chunk.text
        ) <= 80


def test_timestamp_preservation():

    chunks = create_chunks(
        sample_segments(),
        chunk_size=80,
        chunk_overlap=20
    )

    assert chunks[0].start_ms == 0

    assert chunks[-1].end_ms == 100000

    for chunk in chunks:

        assert chunk.end_ms >= chunk.start_ms


def test_chunk_indexes():

    chunks = create_chunks(
        sample_segments(),
        chunk_size=80,
        chunk_overlap=20
    )

    assert [
        chunk.chunk_index
        for chunk in chunks
    ] == list(range(len(chunks)))


def test_chunk_overlap():

    chunks = create_chunks(
        sample_segments(),
        chunk_size=80,
        chunk_overlap=25
    )

    assert len(chunks) > 1

    assert any(
        chunks[i + 1].start_ms < chunks[i].end_ms
        for i in range(len(chunks) - 1)
    )


def test_no_overlap():

    chunks = create_chunks(
        sample_segments(),
        chunk_size=80,
        chunk_overlap=0
    )

    for i in range(len(chunks) - 1):

        assert (
            chunks[i].end_ms
            <= chunks[i + 1].start_ms
        )


def test_invalid_overlap():

    with pytest.raises(ValueError):

        create_chunks(
            sample_segments(),
            chunk_size=80,
            chunk_overlap=80
        )


def test_invalid_timestamp():

    segments = [{
        "text": "Invalid segment",
        "start_ms": 5000,
        "end_ms": 1000
    }]

    with pytest.raises(ValueError):

        create_chunks(segments)


def test_large_segment():

    segments = [{
        "text": "machine learning " * 500,
        "start_ms": 0,
        "end_ms": 10000
    }]

    chunks = create_chunks(
        segments,
        chunk_size=80,
        chunk_overlap=20
    )

    assert len(chunks) > 1

    for chunk in chunks:

        assert chunk.token_count <= 80

        assert chunk.start_ms == 0

        assert chunk.end_ms == 10000


def test_blank_segments():

    segments = [{
        "text": "   ",
        "start_ms": 0,
        "end_ms": 1000
    }]

    assert create_chunks(segments) == []


def test_no_content_loss():

    segments = sample_segments()

    chunks = create_chunks(
        segments,
        chunk_size=80,
        chunk_overlap=20
    )

    combined = " ".join(
        chunk.text
        for chunk in chunks
    )

    for segment in segments:

        assert segment["text"] in combined