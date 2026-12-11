"""Section- and overlap-aware transcript chunker preserving speaker and timestamp context."""

from __future__ import annotations

from dataclasses import dataclass

from app.config import MeetingScopeSettings, get_settings
from app.schemas import TranscriptChunk, TranscriptDocument, TranscriptTurn


@dataclass(slots=True)
class TranscriptChunkConfig:
    """Configurable chunk size and turn-overlap settings for long transcripts."""

    max_chars: int = 2800
    max_turns: int = 14
    overlap_turns: int = 2

    @classmethod
    def from_settings(cls, settings: MeetingScopeSettings | None = None) -> TranscriptChunkConfig:
        cfg = settings or get_settings()
        return cls(
            max_chars=max(300, cfg.transcript_chunk_max_chars),
            max_turns=max(2, cfg.transcript_chunk_max_turns),
            overlap_turns=max(0, cfg.transcript_chunk_overlap_turns),
        )


def _format_turn_line(turn: TranscriptTurn) -> str:
    role_suffix = f" ({turn.role})" if turn.role else ""
    return f"[Turn {turn.turn_index} | {turn.timestamp}] {turn.speaker}{role_suffix}: {turn.text}"


class TranscriptChunker:
    """Splits long transcripts into topic sections and overlapping turn windows."""

    def __init__(self, config: TranscriptChunkConfig | None = None) -> None:
        self.config = config or TranscriptChunkConfig()

    def chunk_document(self, doc: TranscriptDocument) -> list[TranscriptChunk]:
        """Split `doc` into ordered overlapping chunks retaining speaker and timestamp context."""
        if not doc.turns:
            return []

        # Group contiguous turns by explicit section title first
        section_groups: list[tuple[str, list[TranscriptTurn]]] = []
        current_title = doc.turns[0].section or "General Discussion"
        current_turns: list[TranscriptTurn] = []

        for turn in doc.turns:
            sec = turn.section or current_title
            if sec != current_title and current_turns:
                section_groups.append((current_title, current_turns))
                current_title = sec
                current_turns = [turn]
            else:
                current_turns.append(turn)
        if current_turns:
            section_groups.append((current_title, current_turns))

        chunks: list[TranscriptChunk] = []
        previous_tail_turns: list[TranscriptTurn] = []

        for sec_title, sec_turns in section_groups:
            pos = 0
            while pos < len(sec_turns):
                # Include controlled overlap turns from the preceding chunk for cross-boundary context
                overlap_slice = (
                    previous_tail_turns[-self.config.overlap_turns :]
                    if self.config.overlap_turns > 0 and previous_tail_turns
                    else []
                )

                window_turns: list[TranscriptTurn] = []
                char_total = 0
                while pos < len(sec_turns):
                    candidate = sec_turns[pos]
                    line_len = len(_format_turn_line(candidate)) + 1
                    if window_turns and (
                        len(window_turns) >= self.config.max_turns
                        or char_total + line_len > self.config.max_chars
                    ):
                        break
                    window_turns.append(candidate)
                    char_total += line_len
                    pos += 1

                combined_turns = [*overlap_slice, *window_turns]
                chunk_idx = len(chunks)
                chunk_id = f"{doc.meeting_id}::chunk::{chunk_idx}"
                header = (
                    f"Meeting: {doc.title} ({doc.meeting_id}, Date: {doc.meeting_date})\n"
                    f"Project: {doc.project_id} | Section: {sec_title}\n"
                )
                body_lines = [_format_turn_line(t) for t in combined_turns]
                formatted_text = header + "\n".join(body_lines)

                speakers = list(dict.fromkeys(t.speaker for t in combined_turns))
                chunks.append(
                    TranscriptChunk(
                        chunk_id=chunk_id,
                        meeting_id=doc.meeting_id,
                        project_id=doc.project_id,
                        meeting_date=doc.meeting_date,
                        section_title=sec_title,
                        chunk_index=chunk_idx,
                        turn_start=combined_turns[0].turn_index,
                        turn_end=combined_turns[-1].turn_index,
                        timestamp_start=combined_turns[0].timestamp,
                        timestamp_end=combined_turns[-1].timestamp,
                        speakers=speakers,
                        overlap_turn_count=len(overlap_slice),
                        formatted_text=formatted_text,
                    )
                )
                previous_tail_turns = window_turns

        return chunks
