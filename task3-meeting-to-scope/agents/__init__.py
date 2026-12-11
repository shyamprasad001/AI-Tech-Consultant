"""Task 3 agents package exports."""

from agents.estimator import (
    ClaudeTaskEstimator,
    DeterministicTaskEstimator,
    EstimationTasksJSON,
    TaskEstimatorProtocol,
)
from agents.extractor import (
    ChunkExtractorProtocol,
    ClaudeChunkExtractor,
    ClaudeScopeClient,
    DeterministicChunkExtractor,
    ScopeModelConfigurationError,
    ScopeModelError,
    ScopeModelTimeoutError,
    sanitize_transcript_text,
)
from agents.feasibility import (
    AsyncTask1FeasibilityClient,
    ClaudeFeasibilityClassifier,
    DeterministicFeasibilityClassifier,
    FeasibilityChecker,
    FeasibilityClassifierProtocol,
    Task1QueryOutcome,
)
from agents.merger import ProjectScopeMerger
from agents.pipeline import TranscriptToScopePipeline
from agents.proposal import (
    ClaudeProposalGenerator,
    DeterministicProposalGenerator,
    ProposalGeneratorProtocol,
    compute_pricing_summary,
)
from agents.scope_builder import (
    ClaudeScopeBuilder,
    DeterministicScopeBuilder,
    ScopeBuilderProtocol,
    is_verifiable_criterion,
    make_verifiable_criteria,
)

__all__ = [
    "AsyncTask1FeasibilityClient",
    "ChunkExtractorProtocol",
    "ClaudeChunkExtractor",
    "ClaudeFeasibilityClassifier",
    "ClaudeProposalGenerator",
    "ClaudeScopeBuilder",
    "ClaudeScopeClient",
    "ClaudeTaskEstimator",
    "DeterministicChunkExtractor",
    "DeterministicFeasibilityClassifier",
    "DeterministicProposalGenerator",
    "DeterministicScopeBuilder",
    "DeterministicTaskEstimator",
    "EstimationTasksJSON",
    "FeasibilityChecker",
    "FeasibilityClassifierProtocol",
    "ProjectScopeMerger",
    "ProposalGeneratorProtocol",
    "ScopeBuilderProtocol",
    "ScopeModelConfigurationError",
    "ScopeModelError",
    "ScopeModelTimeoutError",
    "Task1QueryOutcome",
    "TaskEstimatorProtocol",
    "TranscriptToScopePipeline",
    "compute_pricing_summary",
    "is_verifiable_criterion",
    "make_verifiable_criteria",
    "sanitize_transcript_text",
]
