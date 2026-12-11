"""Async staged pipeline: transcript -> chunks -> merge -> Task 1 feasibility -> SOW -> estimates -> proposal."""

from __future__ import annotations

import asyncio
from collections.abc import Sequence

import httpx

from agents.estimator import (
    ClaudeTaskEstimator,
    DeterministicTaskEstimator,
    TaskEstimatorProtocol,
)
from agents.extractor import (
    ChunkExtractorProtocol,
    ClaudeChunkExtractor,
    ClaudeScopeClient,
    DeterministicChunkExtractor,
)
from agents.feasibility import (
    AsyncTask1FeasibilityClient,
    ClaudeFeasibilityClassifier,
    DeterministicFeasibilityClassifier,
    FeasibilityChecker,
    FeasibilityClassifierProtocol,
)
from agents.merger import ProjectScopeMerger
from agents.proposal import (
    ClaudeProposalGenerator,
    DeterministicProposalGenerator,
    ProposalGeneratorProtocol,
)
from agents.scope_builder import (
    ClaudeScopeBuilder,
    DeterministicScopeBuilder,
    ScopeBuilderProtocol,
)
from app.chunker import TranscriptChunkConfig, TranscriptChunker
from app.config import MeetingScopeSettings, get_settings
from app.schemas import (
    ClientProposalDocument,
    EstimationBreakdown,
    FeasibilityReport,
    MeetingExtractionResult,
    MeetingToScopePackage,
    PricingConfig,
    ProjectScopeView,
    ScopeOfWorkDocument,
    TranscriptDocument,
)


class TranscriptToScopePipeline:
    """Orchestrates staged transcript extraction, Task 1 feasibility checks, SOW, estimates, and proposal."""

    def __init__(
        self,
        *,
        chunker: TranscriptChunker,
        extractor: ChunkExtractorProtocol,
        merger: ProjectScopeMerger | None = None,
        feasibility_checker: FeasibilityChecker | None = None,
        scope_builder: ScopeBuilderProtocol | None = None,
        estimator: TaskEstimatorProtocol | None = None,
        proposal_generator: ProposalGeneratorProtocol | None = None,
        default_pricing: PricingConfig | None = None,
    ) -> None:
        self.chunker = chunker
        self.extractor = extractor
        self.merger = merger or ProjectScopeMerger()
        self.feasibility_checker = feasibility_checker
        self.scope_builder = scope_builder or DeterministicScopeBuilder()
        self.estimator = estimator or DeterministicTaskEstimator()
        self.proposal_generator = proposal_generator or DeterministicProposalGenerator()
        self.default_pricing = default_pricing or PricingConfig()

    @classmethod
    def from_settings(
        cls,
        settings: MeetingScopeSettings | None = None,
        *,
        model_name: str | None = None,
        anthropic_transport: httpx.AsyncBaseTransport | None = None,
        task1_transport: httpx.AsyncBaseTransport | None = None,
        use_claude: bool = True,
    ) -> TranscriptToScopePipeline:
        cfg = settings or get_settings()
        chunker = TranscriptChunker(TranscriptChunkConfig.from_settings(cfg))
        task1_client = AsyncTask1FeasibilityClient.from_settings(
            cfg,
            transport=task1_transport,
        )
        default_pricing = PricingConfig(
            hourly_rate=cfg.proposal_hourly_rate,
            currency=cfg.proposal_currency,
            tax_rate_percent=cfg.proposal_tax_rate_percent,
        )

        if use_claude:
            client = ClaudeScopeClient.from_settings(
                cfg,
                model_name=model_name,
                transport=anthropic_transport,
            )
            extractor: ChunkExtractorProtocol = ClaudeChunkExtractor(client)
            feas_classifier: FeasibilityClassifierProtocol = ClaudeFeasibilityClassifier(client)
            scope_builder: ScopeBuilderProtocol = ClaudeScopeBuilder(client)
            estimator: TaskEstimatorProtocol = ClaudeTaskEstimator(client)
            proposal_generator: ProposalGeneratorProtocol = ClaudeProposalGenerator(client)
        else:
            extractor = DeterministicChunkExtractor()
            feas_classifier = DeterministicFeasibilityClassifier()
            scope_builder = DeterministicScopeBuilder()
            estimator = DeterministicTaskEstimator()
            proposal_generator = DeterministicProposalGenerator()

        return cls(
            chunker=chunker,
            extractor=extractor,
            feasibility_checker=FeasibilityChecker(
                task1_client=task1_client,
                classifier=feas_classifier,
            ),
            scope_builder=scope_builder,
            estimator=estimator,
            proposal_generator=proposal_generator,
            default_pricing=default_pricing,
        )

    async def aclose(self) -> None:
        if self.feasibility_checker is not None:
            await self.feasibility_checker.task1_client.aclose()

    async def process_meeting(self, doc: TranscriptDocument) -> MeetingExtractionResult:
        """Chunk a transcript, extract each chunk concurrently, and merge into a meeting view."""
        chunks = self.chunker.chunk_document(doc)
        chunk_results = await asyncio.gather(
            *(self.extractor.extract_chunk(chunk, doc) for chunk in chunks)
        )
        return self.merger.merge_meeting(
            doc,
            chunks,
            list(chunk_results),
            model_used=self.extractor.model_name,
        )

    async def process_project(
        self,
        docs: Sequence[TranscriptDocument],
    ) -> ProjectScopeView:
        """Process all meetings for a project and merge linked follow-ups."""
        meeting_results = await asyncio.gather(*(self.process_meeting(doc) for doc in docs))
        return self.merger.merge_project(list(meeting_results))

    async def check_feasibility(self, project_view: ProjectScopeView) -> FeasibilityReport:
        """Verify each active requirement against Task 1 Knowledge Brain over HTTP."""
        if self.feasibility_checker is None:
            raise RuntimeError("FeasibilityChecker is not configured on this pipeline.")
        return await self.feasibility_checker.check_project(project_view)

    async def build_scope_estimates_and_proposal(
        self,
        project_view: ProjectScopeView,
        feasibility_report: FeasibilityReport,
        *,
        pricing_config: PricingConfig | None = None,
    ) -> tuple[ScopeOfWorkDocument, EstimationBreakdown, ClientProposalDocument]:
        """Generate SOW, granular hour estimates, and client proposal from verified feasibility."""
        pricing = pricing_config or self.default_pricing
        sow = await self.scope_builder.build(project_view, feasibility_report)
        estimates = await self.estimator.estimate(sow, feasibility_report)
        proposal = await self.proposal_generator.generate(
            project_view=project_view,
            feasibility=feasibility_report,
            sow=sow,
            estimates=estimates,
            pricing=pricing,
        )
        return sow, estimates, proposal

    async def build_full_package(
        self,
        docs: Sequence[TranscriptDocument],
        *,
        pricing_config: PricingConfig | None = None,
    ) -> MeetingToScopePackage:
        """Run end-to-end: transcripts -> merge -> Task 1 feasibility -> SOW -> estimates -> proposal."""
        project_view = await self.process_project(docs)
        feasibility = await self.check_feasibility(project_view)
        sow, estimates, proposal = await self.build_scope_estimates_and_proposal(
            project_view,
            feasibility,
            pricing_config=pricing_config,
        )
        return MeetingToScopePackage(
            project_view=project_view,
            feasibility_report=feasibility,
            scope_of_work=sow,
            estimates=estimates,
            proposal=proposal,
        )
