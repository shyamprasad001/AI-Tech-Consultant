"""Tests for the three role-played meeting transcripts, linkage, and overlapping chunking."""

from __future__ import annotations

from agents.extractor import DeterministicChunkExtractor
from agents.merger import ProjectScopeMerger
from app.chunker import TranscriptChunkConfig, TranscriptChunker
from app.schemas import ChunkExtractionResult, ExtractedRequirement, SourcePassageRef
from transcripts.loader import load_all_sample_transcripts, load_transcript_file, TRANSCRIPTS_DIR


def test_three_sample_transcripts_and_meeting_a_c_linkage() -> None:
    docs = load_all_sample_transcripts()
    assert len(docs) == 3

    by_id = {d.meeting_id: d for d in docs}
    assert {"mtg-a-website-001", "mtg-b-ecom-001", "mtg-c-website-002"} <= set(by_id.keys())

    mtg_a = by_id["mtg-a-website-001"]
    mtg_b = by_id["mtg-b-ecom-001"]
    mtg_c = by_id["mtg-c-website-002"]

    assert mtg_a.project_id == "proj-greenvalley-web"
    assert mtg_a.parent_meeting_id is None
    assert mtg_c.project_id == "proj-greenvalley-web"
    assert mtg_c.parent_meeting_id == "mtg-a-website-001"
    assert mtg_b.project_id == "proj-artisan-ecom"

    for doc in docs:
        assert doc.raw_text
        assert len(doc.raw_sha256) == 64
        assert len(doc.turns) >= 10
        assert all(t.timestamp and t.speaker and t.text for t in doc.turns)


def test_long_transcript_chunking_preserves_speakers_timestamps_and_overlap() -> None:
    mtg_a = load_transcript_file(TRANSCRIPTS_DIR / "meeting_a_website_improvements.txt")

    # Force multi-chunk splits inside sections using small max_turns & overlap_turns=2
    chunker = TranscriptChunker(
        TranscriptChunkConfig(max_chars=1200, max_turns=4, overlap_turns=2)
    )
    chunks = chunker.chunk_document(mtg_a)

    assert len(chunks) >= 6
    assert any(c.overlap_turn_count > 0 for c in chunks[1:])
    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_index == idx
        assert chunk.meeting_id == mtg_a.meeting_id
        assert chunk.speakers
        assert chunk.timestamp_start <= chunk.timestamp_end
        assert chunk.turn_start <= chunk.turn_end
        assert "[Turn " in chunk.formatted_text


def test_merge_meeting_deduplicates_overlapping_extractions() -> None:
    mtg_a = load_transcript_file(TRANSCRIPTS_DIR / "meeting_a_website_improvements.txt")
    chunker = TranscriptChunker(TranscriptChunkConfig(max_chars=1200, max_turns=4, overlap_turns=2))
    chunks = chunker.chunk_document(mtg_a)

    ref_chunk0 = SourcePassageRef(
        meeting_id=mtg_a.meeting_id,
        meeting_date=mtg_a.meeting_date,
        chunk_id=chunks[0].chunk_id,
        speaker="Maya Lin",
        timestamp_start="00:01:32",
        timestamp_end="00:01:32",
        turn_start=3,
        turn_end=3,
        quote="We definitely need location autocomplete",
    )
    ref_chunk1 = SourcePassageRef(
        meeting_id=mtg_a.meeting_id,
        meeting_date=mtg_a.meeting_date,
        chunk_id=chunks[1].chunk_id,
        speaker="Maya Lin",
        timestamp_start="00:01:32",
        timestamp_end="00:01:32",
        turn_start=3,
        turn_end=3,
        quote="We definitely need location autocomplete",
    )
    req_0 = ExtractedRequirement(
        requirement_id="r0",
        description="Add location autocomplete to search bar",
        source_ref=ref_chunk0,
    )
    req_1 = ExtractedRequirement(
        requirement_id="r1",
        description="Add location autocomplete to search bar",
        source_ref=ref_chunk1,
    )

    merged = ProjectScopeMerger().merge_meeting(
        mtg_a,
        chunks[:2],
        [
            ChunkExtractionResult(chunk_id=chunks[0].chunk_id, requirements=[req_0]),
            ChunkExtractionResult(chunk_id=chunks[1].chunk_id, requirements=[req_1]),
        ],
    )
    assert len(merged.requirements) == 1
    assert len(merged.requirements[0].additional_source_refs) == 1
