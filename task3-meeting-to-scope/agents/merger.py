"""Cross-chunk deduplication and multi-meeting project scope merging."""

from __future__ import annotations

from collections.abc import Sequence

from app.schemas import (
    ChunkExtractionResult,
    ContradictionFlag,
    EstimateStatus,
    ExtractedCommitment,
    ExtractedConstraint,
    ExtractedDecision,
    ExtractedOpenQuestion,
    ExtractedRequirement,
    MeetingExtractionResult,
    ProjectScopeView,
    RequirementStatus,
    ScopeChangeNotice,
    ScopeChangeType,
    TranscriptChunk,
    TranscriptDocument,
)


def _dedup_key(text: str, turn_start: int) -> tuple[str, int]:
    return (" ".join(text.lower().split()), turn_start)


class ProjectScopeMerger:
    """Merges chunk results into meetings and linked meetings into a unified project view."""

    def merge_meeting(
        self,
        doc: TranscriptDocument,
        chunks: Sequence[TranscriptChunk],
        chunk_results: Sequence[ChunkExtractionResult],
        *,
        model_used: str | None = None,
    ) -> MeetingExtractionResult:
        """Merge overlapping chunk extractions into one deduplicated meeting extraction."""
        req_map: dict[tuple[str, int], ExtractedRequirement] = {}
        dec_map: dict[tuple[str, int], ExtractedDecision] = {}
        con_map: dict[tuple[str, int], ExtractedConstraint] = {}
        q_map: dict[tuple[str, int], ExtractedOpenQuestion] = {}
        cmt_map: dict[tuple[str, int], ExtractedCommitment] = {}
        ctr_map: dict[str, ContradictionFlag] = {}
        chg_map: dict[tuple[str, int], ScopeChangeNotice] = {}

        for res in chunk_results:
            for req in res.requirements:
                key = _dedup_key(req.description, req.source_ref.turn_start)
                if key not in req_map:
                    req_map[key] = req
                else:
                    existing = req_map[key]
                    if req.source_ref not in existing.additional_source_refs and req.source_ref != existing.source_ref:
                        existing.additional_source_refs.append(req.source_ref)

            for dec in res.decisions:
                dec_map.setdefault(_dedup_key(dec.summary, dec.source_ref.turn_start), dec)
            for con in res.constraints:
                con_map.setdefault(_dedup_key(con.description, con.source_ref.turn_start), con)
            for q in res.open_questions:
                q_map.setdefault(_dedup_key(q.question, q.source_ref.turn_start), q)
            for cmt in res.commitments:
                cmt_map.setdefault(_dedup_key(cmt.description, cmt.source_ref.turn_start), cmt)
            for ctr in res.contradictions:
                ctr_map.setdefault(ctr.topic, ctr)
            for chg in res.scope_changes:
                chg_map.setdefault(_dedup_key(chg.description, chg.source_ref.turn_start), chg)

        return MeetingExtractionResult(
            meeting_id=doc.meeting_id,
            project_id=doc.project_id,
            parent_meeting_id=doc.parent_meeting_id,
            title=doc.title,
            meeting_date=doc.meeting_date,
            raw_sha256=doc.raw_sha256,
            chunks=list(chunks),
            requirements=list(req_map.values()),
            decisions=list(dec_map.values()),
            constraints=list(con_map.values()),
            open_questions=list(q_map.values()),
            commitments=list(cmt_map.values()),
            contradictions=list(ctr_map.values()),
            scope_changes=list(chg_map.values()),
            model_used=model_used,
        )

    def merge_project(
        self,
        meetings: Sequence[MeetingExtractionResult],
    ) -> ProjectScopeView:
        """Merge linked meetings (e.g., Meeting A + follow-up Meeting C) into one ProjectScopeView."""
        if not meetings:
            raise ValueError("At least one MeetingExtractionResult is required to build ProjectScopeView.")

        project_ids = {m.project_id for m in meetings}
        if len(project_ids) != 1:
            raise ValueError(
                f"Cannot merge meetings from different projects: {sorted(project_ids)}"
            )
        project_id = meetings[0].project_id

        known_meeting_ids = {m.meeting_id for m in meetings}
        for m in meetings:
            if m.parent_meeting_id and m.parent_meeting_id not in known_meeting_ids:
                raise ValueError(
                    f"Meeting '{m.meeting_id}' links to missing parent_meeting_id "
                    f"'{m.parent_meeting_id}'."
                )

        ordered_meetings = sorted(
            meetings,
            key=lambda m: (m.meeting_date, 0 if m.parent_meeting_id is None else 1, m.meeting_id),
        )

        requirements: list[ExtractedRequirement] = []
        decisions: list[ExtractedDecision] = []
        constraints: list[ExtractedConstraint] = []
        open_questions: list[ExtractedOpenQuestion] = []
        commitments: list[ExtractedCommitment] = []
        contradictions: list[ContradictionFlag] = []
        scope_changes: list[ScopeChangeNotice] = []
        delivery_targets: list[str] = []
        current_target_date: str | None = None
        source_transcripts: list[dict[str, str]] = []

        for mtg in ordered_meetings:
            source_transcripts.append(
                {
                    "meeting_id": mtg.meeting_id,
                    "project_id": mtg.project_id,
                    "parent_meeting_id": mtg.parent_meeting_id or "",
                    "meeting_date": mtg.meeting_date,
                    "title": mtg.title,
                    "raw_sha256": mtg.raw_sha256,
                }
            )
            requirements.extend(mtg.requirements)
            decisions.extend(mtg.decisions)
            constraints.extend(mtg.constraints)
            open_questions.extend(mtg.open_questions)
            commitments.extend(mtg.commitments)
            contradictions.extend(mtg.contradictions)
            scope_changes.extend(mtg.scope_changes)

            for cmt in mtg.commitments:
                if cmt.target_date:
                    delivery_targets.append(cmt.target_date)
                    current_target_date = cmt.target_date

            # Apply explicit follow-up scope changes onto prior meeting requirements
            for chg in mtg.scope_changes:
                if chg.change_type == ScopeChangeType.DROPPED and chg.target_requirement_hint:
                    hint_tokens = set(chg.target_requirement_hint.lower().split())
                    for req in requirements:
                        if req.source_ref.meeting_id == mtg.meeting_id:
                            continue
                        desc_tokens = set(req.description.lower().split())
                        if len(hint_tokens & desc_tokens) >= 3:
                            req.status = RequirementStatus.DROPPED
                            req.additional_source_refs.append(chg.source_ref)

                elif chg.change_type == ScopeChangeType.CLARIFIED and chg.target_requirement_hint:
                    hint_tokens = set(chg.target_requirement_hint.lower().split())
                    for req in requirements:
                        if req.source_ref.meeting_id == mtg.meeting_id:
                            continue
                        desc_tokens = set(req.description.lower().split())
                        if len(hint_tokens & desc_tokens) >= 2:
                            req.status = RequirementStatus.CONFIRMED
                            req.estimate_status = EstimateStatus.PENDING_ESTIMATION
                            if chg.description not in req.acceptance_criteria:
                                req.acceptance_criteria.append(chg.description)
                            if chg.source_ref not in req.additional_source_refs:
                                req.additional_source_refs.append(chg.source_ref)

                elif chg.change_type == ScopeChangeType.MODIFIED_DATE and chg.new_value:
                    current_target_date = chg.new_value
                    if chg.new_value not in delivery_targets:
                        delivery_targets.append(chg.new_value)

        explicit_count = sum(1 for r in requirements if not r.is_inferred)
        inferred_count = sum(1 for r in requirements if r.is_inferred)

        return ProjectScopeView(
            project_id=project_id,
            meeting_ids=[m.meeting_id for m in ordered_meetings],
            delivery_targets=list(dict.fromkeys(delivery_targets)),
            current_target_date=current_target_date,
            requirements=requirements,
            explicit_requirements_count=explicit_count,
            inferred_requirements_count=inferred_count,
            decisions=decisions,
            constraints=constraints,
            open_questions=open_questions,
            commitments=commitments,
            contradictions=contradictions,
            scope_changes=scope_changes,
            source_transcripts=source_transcripts,
        )
