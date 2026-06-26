from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class WorkflowStep(int, Enum):
    """Simplified 5-step workflow for axon detection."""
    ENHANCE = 1
    DETECT = 2
    CONNECT = 3
    DOTS = 4
    FINAL = 5


WORKFLOW_STEP_NAMES: dict[WorkflowStep, str] = {
    WorkflowStep.ENHANCE: "Enhance Axons",
    WorkflowStep.DETECT: "Detect Fragments",
    WorkflowStep.CONNECT: "Connect Broken Axons",
    WorkflowStep.DOTS: "Detect Axon Dots",
    WorkflowStep.FINAL: "Review Final Result",
}

WORKFLOW_STEP_SHORT: dict[WorkflowStep, str] = {
    WorkflowStep.ENHANCE: "Enhance",
    WorkflowStep.DETECT: "Detect",
    WorkflowStep.CONNECT: "Connect",
    WorkflowStep.DOTS: "Dots",
    WorkflowStep.FINAL: "Final",
}


class StepStatus(str, Enum):
    NOT_READY = "not_ready"
    READY = "ready"
    PREVIEWED = "previewed"
    NEEDS_UPDATE = "needs_update"
    ERROR = "error"


class DetectionStage(str, Enum):
    INPUT = "input"
    DENOISING = "denoising"
    RIDGE = "ridge"
    ORIENTATION = "orientation"
    OBSERVED_SCORE = "observed_score"
    COMPONENT_FILTERING = "component_filtering"
    SKELETON_ENDPOINTS = "skeleton_endpoints"
    CONTINUITY = "continuity"
    PATH_REFINEMENT = "path_refinement"
    PUNCTA = "puncta"
    COMBINED = "combined"
    CLEANUP = "cleanup"


class StageStatus(str, Enum):
    NOT_PREVIEWED = "not_previewed"
    CURRENT = "current"
    STALE = "stale"
    PROCESSING = "processing"
    ERROR = "error"


@dataclass
class StagePreviewState:
    status: StageStatus = StageStatus.NOT_PREVIEWED
    error: Optional[str] = None
    qc_metrics: dict[str, float] = field(default_factory=dict)


class StageDependencyGraph:
    """Defines which stages invalidate which downstream stages.

    Usage:
        graph = StageDependencyGraph()
        stale = graph.invalidated_stages(DetectionStage.RIDGE)
        # returns {ORIENTATION, OBSERVED_SCORE, COMPONENT_FILTERING,
        #          SKELETON_ENDPOINTS, CONTINUITY, PATH_REFINEMENT,
        #          COMBINED, CLEANUP}
    """

    def __init__(self) -> None:
        self._depends_on: dict[DetectionStage, set[DetectionStage]] = {}
        self._invalidates: dict[DetectionStage, set[DetectionStage]] = {}

        self._add_invalidation(DetectionStage.DENOISING, {
            DetectionStage.RIDGE,
            DetectionStage.ORIENTATION,
            DetectionStage.OBSERVED_SCORE,
            DetectionStage.COMPONENT_FILTERING,
            DetectionStage.SKELETON_ENDPOINTS,
            DetectionStage.CONTINUITY,
            DetectionStage.PATH_REFINEMENT,
            DetectionStage.COMBINED,
            DetectionStage.CLEANUP,
        })
        self._add_invalidation(DetectionStage.RIDGE, {
            DetectionStage.ORIENTATION,
            DetectionStage.OBSERVED_SCORE,
            DetectionStage.COMPONENT_FILTERING,
            DetectionStage.SKELETON_ENDPOINTS,
            DetectionStage.CONTINUITY,
            DetectionStage.PATH_REFINEMENT,
            DetectionStage.COMBINED,
            DetectionStage.CLEANUP,
        })
        self._add_invalidation(DetectionStage.ORIENTATION, {
            DetectionStage.OBSERVED_SCORE,
            DetectionStage.COMPONENT_FILTERING,
            DetectionStage.SKELETON_ENDPOINTS,
            DetectionStage.CONTINUITY,
            DetectionStage.PATH_REFINEMENT,
            DetectionStage.COMBINED,
            DetectionStage.CLEANUP,
        })
        self._add_invalidation(DetectionStage.OBSERVED_SCORE, {
            DetectionStage.COMPONENT_FILTERING,
            DetectionStage.SKELETON_ENDPOINTS,
            DetectionStage.CONTINUITY,
            DetectionStage.PATH_REFINEMENT,
            DetectionStage.COMBINED,
            DetectionStage.CLEANUP,
        })
        self._add_invalidation(DetectionStage.COMPONENT_FILTERING, {
            DetectionStage.SKELETON_ENDPOINTS,
            DetectionStage.CONTINUITY,
            DetectionStage.PATH_REFINEMENT,
            DetectionStage.COMBINED,
            DetectionStage.CLEANUP,
        })
        self._add_invalidation(DetectionStage.SKELETON_ENDPOINTS, {
            DetectionStage.CONTINUITY,
            DetectionStage.PATH_REFINEMENT,
            DetectionStage.COMBINED,
            DetectionStage.CLEANUP,
        })
        self._add_invalidation(DetectionStage.CONTINUITY, {
            DetectionStage.PATH_REFINEMENT,
            DetectionStage.COMBINED,
            DetectionStage.CLEANUP,
        })
        self._add_invalidation(DetectionStage.PATH_REFINEMENT, {
            DetectionStage.COMBINED,
            DetectionStage.CLEANUP,
        })
        self._add_invalidation(DetectionStage.PUNCTA, {
            DetectionStage.COMBINED,
            DetectionStage.CLEANUP,
        })
        self._add_invalidation(DetectionStage.COMBINED, {
            DetectionStage.CLEANUP,
        })
        self._add_invalidation(DetectionStage.CLEANUP, set())

        # Build reverse mapping
        for stage, deps in self._invalidates.items():
            for dep in deps:
                self._depends_on.setdefault(dep, set()).add(stage)

    def _add_invalidation(self, stage: DetectionStage,
                          downstream: set[DetectionStage]) -> None:
        self._invalidates[stage] = downstream

    def invalidated_stages(self, changed: DetectionStage) -> set[DetectionStage]:
        """Return all downstream stages made stale when *changed* is modified."""
        seen: set[DetectionStage] = set()
        self._collect(changed, seen)
        seen.discard(changed)
        return seen

    def _collect(self, stage: DetectionStage, seen: set[DetectionStage]) -> None:
        if stage in seen:
            return
        seen.add(stage)
        for d in self._invalidates.get(stage, set()):
            self._collect(d, seen)

    def upstream_required(self, stage: DetectionStage) -> list[DetectionStage]:
        """Return the ordered list of stages that must be valid before *stage*."""
        order = [
            DetectionStage.INPUT,
            DetectionStage.DENOISING,
            DetectionStage.RIDGE,
            DetectionStage.ORIENTATION,
            DetectionStage.OBSERVED_SCORE,
            DetectionStage.COMPONENT_FILTERING,
            DetectionStage.SKELETON_ENDPOINTS,
            DetectionStage.CONTINUITY,
            DetectionStage.PATH_REFINEMENT,
        ]
        idx = order.index(stage) if stage in order else -1
        if idx <= 0:
            return []
        return order[:idx]

    def independent_branch_of(self, stage: DetectionStage) -> Optional[DetectionStage]:
        """If *stage* is in the puncta branch, return PUNCTA, else None."""
        if stage in (DetectionStage.PUNCTA,):
            return DetectionStage.PUNCTA
        return None

    def all_stages_ordered(self) -> list[DetectionStage]:
        return [
            DetectionStage.INPUT,
            DetectionStage.DENOISING,
            DetectionStage.RIDGE,
            DetectionStage.ORIENTATION,
            DetectionStage.OBSERVED_SCORE,
            DetectionStage.COMPONENT_FILTERING,
            DetectionStage.SKELETON_ENDPOINTS,
            DetectionStage.CONTINUITY,
            DetectionStage.PATH_REFINEMENT,
            DetectionStage.PUNCTA,
            DetectionStage.COMBINED,
            DetectionStage.CLEANUP,
        ]


# Shared instance
DEPENDENCY_GRAPH = StageDependencyGraph()


# Stage display metadata
STAGE_DISPLAY: dict[DetectionStage, dict] = {
    DetectionStage.INPUT: {
        "title": "Input",
        "requires": [],
        "produces": ["Normalized image", "Anatomical mask"],
        "affects": "All downstream stages",
        "independent_of": [],
    },
    DetectionStage.DENOISING: {
        "title": "Denoising",
        "requires": ["Normalized image"],
        "produces": ["Denoised image (optional)"],
        "affects": "Ridge, orientation, observed score, and everything downstream",
        "independent_of": ["Puncta shape filters"],
    },
    DetectionStage.RIDGE: {
        "title": "Ridge Enhancement",
        "requires": ["Normalized image", "Optional denoised image"],
        "produces": ["Ridge response", "Best-scale map"],
        "affects": "Orientation estimation, observed-score detection, gap evidence",
        "independent_of": ["Puncta shape filters", "Cleanup parameters"],
    },
    DetectionStage.ORIENTATION: {
        "title": "Orientation & Coherence",
        "requires": ["Ridge response"],
        "produces": ["Orientation map", "Coherence map"],
        "affects": "Observed-score detection, component acceptance",
        "independent_of": ["Skeleton length", "Continuity prediction"],
    },
    DetectionStage.OBSERVED_SCORE: {
        "title": "Observed Score",
        "requires": ["Ridge response", "Orientation map", "Coherence map"],
        "produces": ["Observed-score map", "Initial fragments"],
        "affects": "Component filtering, accepted axons",
        "independent_of": ["Predicted bridges", "Puncta detection"],
    },
    DetectionStage.COMPONENT_FILTERING: {
        "title": "Component Filtering",
        "requires": ["Observed fragments", "Observed-score map"],
        "produces": ["Accepted components", "Rejected components"],
        "affects": "Skeleton extraction, endpoint detection, continuity prediction",
        "independent_of": ["Puncta circularity/solidity", "Bridge confidence"],
    },
    DetectionStage.SKELETON_ENDPOINTS: {
        "title": "Skeleton & Endpoints",
        "requires": ["Accepted components"],
        "produces": ["Skeleton map", "Endpoint map", "Junction map"],
        "affects": "Continuity prediction (endpoint direction, gap bridging)",
        "independent_of": ["Puncta detection", "Cleanup radius"],
    },
    DetectionStage.CONTINUITY: {
        "title": "Continuity Prediction",
        "requires": ["Accepted components", "Skeleton", "Endpoint directions"],
        "produces": ["Bridge candidates", "Accepted bridges", "Rejected bridges"],
        "affects": "Combined mask",
        "independent_of": ["Puncta area filters", "Morphological cleanup"],
    },
    DetectionStage.PATH_REFINEMENT: {
        "title": "Local Path Refinement",
        "requires": ["Bridge candidates", "Ridge response", "Intensity image"],
        "produces": ["Refined bridge paths"],
        "affects": "Combined mask",
        "independent_of": ["Puncta detection", "Object cleanup"],
    },
    DetectionStage.PUNCTA: {
        "title": "Puncta Detection",
        "requires": ["Normalized image", "Anatomical mask"],
        "produces": ["Puncta candidates", "Accepted puncta"],
        "affects": "Combined mask",
        "independent_of": [
            "Skeleton length", "Endpoint direction",
            "Continuity prediction", "Component elongation",
        ],
    },
    DetectionStage.COMBINED: {
        "title": "Combined Mask",
        "requires": [
            "Accepted axons", "Accepted bridges",
            "Accepted puncta", "Refined paths",
        ],
        "produces": ["Combined raw mask", "Final overlay"],
        "affects": "Cleanup",
        "independent_of": [],
    },
    DetectionStage.CLEANUP: {
        "title": "Cleanup",
        "requires": ["Combined raw mask"],
        "produces": ["Cleaned final mask"],
        "affects": "Nothing (final stage)",
        "independent_of": ["Ridge filter choice", "Orientation scales",
                           "Continuity gap", "Puncta threshold"],
    },
}


STAGE_PRESETS: dict[str, dict[str, dict]] = {
    "ridge_sensitivity": {
        "Conservative": {"ridge_alpha": 0.7, "observed_score_threshold": 0.2},
        "Balanced": {"ridge_alpha": 0.5, "observed_score_threshold": 0.1},
        "Sensitive": {"ridge_alpha": 0.3, "observed_score_threshold": 0.05},
    },
    "continuity_linking": {
        "Strict": {"max_predicted_gap": 15, "min_connection_confidence": 0.9,
                   "max_angle_difference": 15.0},
        "Balanced": {"max_predicted_gap": 30, "min_connection_confidence": 0.7,
                     "max_angle_difference": 30.0},
        "Permissive": {"max_predicted_gap": 50, "min_connection_confidence": 0.5,
                       "max_angle_difference": 45.0},
    },
    "puncta_detection": {
        "Strict": {"puncta_threshold": 4.5, "puncta_min_area": 3,
                   "puncta_min_contrast": 0.1},
        "Balanced": {"puncta_threshold": 3.0, "puncta_min_area": 2,
                     "puncta_min_contrast": 0.05},
        "Sensitive": {"puncta_threshold": 2.0, "puncta_min_area": 1,
                      "puncta_min_contrast": 0.02},
    },
}
