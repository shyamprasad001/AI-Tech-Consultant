"""Transcript loader preserving raw text, SHA-256 hash, metadata, and timestamped turns."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

from app.schemas import TranscriptDocument, TranscriptTurn

TRANSCRIPTS_DIR = Path(__file__).resolve().parent

HEADER_LINE_PATTERN = re.compile(r"^([A-Za-z0-9_-]+)\s*:\s*(.+)$")
SECTION_PATTERN = re.compile(r"^===\s*Section\s*:\s*(.+?)\s*===$", re.IGNORECASE)
TURN_PATTERN = re.compile(
    r"^\[(\d{2}:\d{2}(?::\d{2})?)\]\s+([^:(]+?)(?:\s*\(([^)]+)\))?\s*:\s*(.*)$"
)


def parse_transcript_text(raw_text: str, *, source_name: str = "inline") -> TranscriptDocument:
    """Parse raw meeting transcript text into metadata, raw hash, and structured turns."""
    normalized_raw = raw_text.replace("\r\n", "\n")
    raw_sha256 = hashlib.sha256(normalized_raw.encode("utf-8")).hexdigest()

    headers: dict[str, str] = {}
    turns: list[TranscriptTurn] = []
    current_section: str | None = None
    in_body = False

    for line in normalized_raw.splitlines():
        stripped = line.strip()
        if not in_body:
            if not stripped:
                if headers:
                    in_body = True
                continue
            sec_match = SECTION_PATTERN.match(stripped)
            if sec_match:
                in_body = True
                current_section = sec_match.group(1).strip()
                continue
            turn_match = TURN_PATTERN.match(stripped)
            if turn_match:
                in_body = True
            else:
                hdr_match = HEADER_LINE_PATTERN.match(stripped)
                if hdr_match:
                    headers[hdr_match.group(1).strip().lower()] = hdr_match.group(2).strip()
                    continue
                in_body = True

        if not stripped:
            continue

        sec_match = SECTION_PATTERN.match(stripped)
        if sec_match:
            current_section = sec_match.group(1).strip()
            continue

        turn_match = TURN_PATTERN.match(stripped)
        if turn_match:
            ts, speaker, role, utterance = turn_match.groups()
            turns.append(
                TranscriptTurn(
                    turn_index=len(turns),
                    timestamp=ts.strip(),
                    speaker=speaker.strip(),
                    role=role.strip() if role else None,
                    section=current_section,
                    text=utterance.strip(),
                )
            )
        elif turns:
            # Continuation line belonging to the previous speaker turn
            turns[-1].text = f"{turns[-1].text} {stripped}".strip()

    if not turns:
        raise ValueError(f"No timestamped speaker turns found in transcript {source_name!r}.")

    meeting_id = headers.get("meeting-id") or source_name
    project_id = headers.get("project-id") or f"proj-{meeting_id}"
    parent_raw = headers.get("parent-meeting-id")
    parent_meeting_id = (
        None if not parent_raw or parent_raw.lower() in {"none", "null", "n/a"} else parent_raw
    )
    title = headers.get("title") or meeting_id
    meeting_date = headers.get("date") or "unknown"
    raw_participants = headers.get("participants", "")
    participants = [p.strip() for p in raw_participants.split(",") if p.strip()]
    if not participants:
        participants = sorted({t.speaker for t in turns})

    return TranscriptDocument(
        meeting_id=meeting_id,
        project_id=project_id,
        parent_meeting_id=parent_meeting_id,
        title=title,
        meeting_date=meeting_date,
        participants=participants,
        raw_text=normalized_raw,
        raw_sha256=raw_sha256,
        turns=turns,
        metadata=headers,
    )


def load_transcript_file(path: str | Path) -> TranscriptDocument:
    """Load and parse a transcript file from disk."""
    file_path = Path(path)
    raw = file_path.read_text(encoding="utf-8")
    return parse_transcript_text(raw, source_name=file_path.stem)


def list_sample_transcript_paths() -> list[Path]:
    """Return sorted sample transcript paths in `transcripts/`."""
    return sorted(TRANSCRIPTS_DIR.glob("meeting_*.txt"))


def load_all_sample_transcripts() -> list[TranscriptDocument]:
    """Load all sample role-played meeting transcripts."""
    return [load_transcript_file(p) for p in list_sample_transcript_paths()]
