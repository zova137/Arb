from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

import numpy as np
from scipy import ndimage as ndi


class BackgroundMethod(str, Enum):
    NONE = "none"
    MORPHOLOGICAL_OPENING = "morphological_opening"
    GAUSSIAN = "gaussian"
    PERCENTILE = "percentile"


class ChannelSelection(str, Enum):
    GRAYSCALE = "grayscale"
    RED = "red"
    GREEN = "green"
    BLUE = "blue"
    MAX_PROJECTION = "max_projection"
    MEAN = "mean"


@dataclass
class ProcessingConfig:
    method: BackgroundMethod = BackgroundMethod.NONE
    channel: ChannelSelection = ChannelSelection.GRAYSCALE
    morph_radius: int = 30
    gaussian_sigma: float = 30.0
    percentile: float = 10.0
    clip_negative: bool = True


@dataclass
class CorrectionResult:
    record_id: str
    method: BackgroundMethod
    channel: ChannelSelection
    parameters: dict
    original_dtype: str
    estimated_background: Optional[np.ndarray] = None
    background_value: Optional[float] = None
    corrected_array: Optional[np.ndarray] = None
    status: str = "pending"
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


class NormalizationMethod(str, Enum):
    NONE = "none"
    ROBUST_PERCENTILE = "robust_percentile"
    REFERENCE_MEDIAN = "reference_median"
    REFERENCE_PERCENTILES = "reference_percentiles"
    HISTOGRAM_MATCHING = "histogram_matching"
    Z_SCORE = "z_score"


class NormalizationScope(str, Enum):
    ALL_INCLUDED = "all_included"
    PER_FOLDER = "per_folder"
    PER_RAT = "per_rat"
    PER_SEGMENT = "per_segment"
    PER_GROUP = "per_group"
    SELECTED_ONLY = "selected_only"
    USER_DEFINED = "user_defined"


@dataclass
class NormalizationConfig:
    method: NormalizationMethod = NormalizationMethod.ROBUST_PERCENTILE
    channel: ChannelSelection = ChannelSelection.GRAYSCALE
    scope: NormalizationScope = NormalizationScope.ALL_INCLUDED
    lower_percentile: float = 1.0
    upper_percentile: float = 99.5
    output_min: float = 0.0
    output_max: float = 1.0
    reference_record_id: Optional[str] = None
    z_score_center: str = "median"
    z_score_scale: str = "mad"


@dataclass
class NormalizationResult:
    record_id: str
    method: NormalizationMethod
    channel: ChannelSelection
    parameters: dict
    normalized_array: Optional[np.ndarray] = None
    center: Optional[float] = None
    scale: Optional[float] = None
    robust_scale: Optional[float] = None
    lower_reference: Optional[float] = None
    upper_reference: Optional[float] = None
    median_before: Optional[float] = None
    median_after: Optional[float] = None
    min_before: Optional[float] = None
    max_before: Optional[float] = None
    min_after: Optional[float] = None
    max_after: Optional[float] = None
    pct_clipped_low: Optional[float] = None
    pct_clipped_high: Optional[float] = None
    valid_pixel_count: int = 0
    status: str = "pending"
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


class ThresholdMethod(str, Enum):
    MANUAL = "manual"
    OTSU = "otsu"
    TRIANGLE = "triangle"
    YEN = "yen"
    LI = "li"
    LOCAL_ADAPTIVE = "local_adaptive"
    BACKGROUND_MEDIAN = "background_median"
    HYSTERESIS = "hysteresis"
    AXON_PUNCTA_HYBRID = "axon_puncta_hybrid"


@dataclass
class ThresholdConfig:
    method: ThresholdMethod = ThresholdMethod.HYSTERESIS
    manual_threshold: float = 0.5
    low_threshold: float = 0.3
    high_threshold: float = 0.6
    local_window_size: int = 51
    local_offset: float = 0.0
    local_gaussian_weight: bool = False
    bg_noise_multiplier: float = 3.0
    min_object_area: int = 10
    fill_holes: bool = False
    remove_isolated_pixels: bool = True
    morph_opening: int = 0
    morph_closing: int = 0
    exclude_border_objects: bool = False
    # Axon + Puncta Hybrid
    low_noise_multiplier: float = 2.0
    high_noise_multiplier: float = 4.0
    puncta_noise_multiplier: float = 3.5
    puncta_min_area: int = 2
    puncta_max_area: int = 100
    puncta_min_contrast: float = 0.05
    use_circularity_filter: bool = False
    puncta_circularity_min: float = 0.7
    use_solidity_filter: bool = False
    puncta_solidity_min: float = 0.8


@dataclass
class NoiseEstimate:
    background_median: float
    mad: float
    robust_noise: float


class RidgeMethod(str, Enum):
    MEIJERING = "meijering"
    FRANGI = "frangi"
    SATO = "sato"


@dataclass
class StructureAwareConfig:
    denoise_sigma: float = 1.0
    ridge_method: RidgeMethod = RidgeMethod.MEIJERING
    ridge_scales: list[float] = field(default_factory=lambda: [1.0, 2.0, 3.0, 4.0])
    ridge_alpha: float = 0.5
    tensor_sigma: float = 1.0
    coherence_sigma: float = 3.0
    observed_score_threshold: float = 0.1
    observed_min_area: int = 5
    # Component filtering
    min_skeleton_length: int = 10
    min_elongation: float = 0.3
    max_orientation_variation: float = 60.0
    min_mean_ridge_response: float = 0.05
    min_mean_coherence: float = 0.1
    endpoint_direction_window: int = 5
    # Continuity prediction
    max_predicted_gap: int = 30
    max_angle_difference: float = 30.0
    max_lateral_offset: float = 10.0
    max_path_curvature: float = 45.0
    min_width_similarity: float = 0.5
    min_ridge_evidence_in_gap: float = 0.05
    min_connection_confidence: float = 0.7
    competing_candidate_ratio: float = 1.5
    one_to_one_matching: bool = True
    crossing_bridge_rejection: bool = True
    predicted_loops: bool = False
    local_shortest_path_refinement: bool = True
    # Puncta detection
    puncta_threshold: float = 3.0
    puncta_min_area: int = 2
    puncta_max_area: int = 100
    puncta_min_contrast: float = 0.05
    puncta_circularity_min: float = 0.7
    puncta_solidity_min: float = 0.8
    use_circularity_filter: bool = False
    use_solidity_filter: bool = False
    # Cleanup
    min_object_area: int = 10
    fill_holes: bool = False
    remove_isolated_pixels: bool = True
    morph_opening: int = 0
    morph_closing: int = 0
    exclude_border_objects: bool = False


@dataclass
class BrightnessContinuityConfig:
    """Simplified brightness-and-continuity axon detection config.

    Pipeline:
      normalized image → optional light smoothing → local background estimation
      → dual-threshold detection → hysteresis connection → cleanup
    """
    background_method: BackgroundMethod = BackgroundMethod.GAUSSIAN
    gaussian_sigma: float = 30.0
    morph_radius: int = 30
    denoise_sigma: float = 0.0
    faint_multiplier: float = 1.5
    strong_multiplier: float = 3.0
    min_object_area: int = 3
    remove_isolated_pixels: bool = True
    fill_holes: bool = False


@dataclass
class BrightnessContinuityResult:
    record_id: str
    config: BrightnessContinuityConfig
    local_background: Optional[np.ndarray] = None
    corrected_signal: Optional[np.ndarray] = None
    noise_estimate: Optional[float] = None
    strong_mask: Optional[np.ndarray] = None
    faint_mask: Optional[np.ndarray] = None
    observed_axon_mask: Optional[np.ndarray] = None
    faint_connected_mask: Optional[np.ndarray] = None
    combined_raw_mask: Optional[np.ndarray] = None
    cleaned_mask: Optional[np.ndarray] = None
    final_overlay: Optional[np.ndarray] = None
    status: str = "pending"
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)

    @property
    def strong_pixel_count(self) -> int:
        if self.strong_mask is None:
            return 0
        return int(np.sum(self.strong_mask > 0))

    @property
    def faint_connected_pixel_count(self) -> int:
        if self.faint_connected_mask is None:
            return 0
        return int(np.sum(self.faint_connected_mask > 0))

    @property
    def observed_component_count(self) -> int:
        m = self.observed_axon_mask
        if m is None:
            return 0
        labeled, n = ndi.label(m > 0)
        return int(n)

    @property
    def final_coverage_percent(self) -> float:
        m = self.cleaned_mask if self.cleaned_mask is not None else self.observed_axon_mask
        if m is None or m.size == 0:
            return 0.0
        return float(100.0 * np.sum(m > 0) / m.size)


@dataclass
class StructureAwareResult:
    record_id: str
    config: StructureAwareConfig
    denoised: Optional[np.ndarray] = None
    ridge_response: Optional[np.ndarray] = None
    best_scale_map: Optional[np.ndarray] = None
    orientation_map: Optional[np.ndarray] = None
    coherence_map: Optional[np.ndarray] = None
    observed_score_map: Optional[np.ndarray] = None
    observed_fragment_mask: Optional[np.ndarray] = None
    accepted_axon_mask: Optional[np.ndarray] = None
    rejected_component_mask: Optional[np.ndarray] = None
    skeleton_map: Optional[np.ndarray] = None
    endpoint_map: Optional[np.ndarray] = None
    bridge_candidate_map: Optional[np.ndarray] = None
    accepted_bridge_mask: Optional[np.ndarray] = None
    rejected_bridge_mask: Optional[np.ndarray] = None
    accepted_puncta_mask: Optional[np.ndarray] = None
    rejected_puncta_mask: Optional[np.ndarray] = None
    combined_raw_mask: Optional[np.ndarray] = None
    cleaned_mask: Optional[np.ndarray] = None
    final_overlay: Optional[np.ndarray] = None
    status: str = "pending"
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class ThresholdResult:
    record_id: str
    method: ThresholdMethod
    parameters: dict
    raw_mask: Optional[np.ndarray] = None
    cleaned_mask: Optional[np.ndarray] = None
    noise_estimate: Optional[NoiseEstimate] = None
    low_threshold_used: Optional[float] = None
    high_threshold_used: Optional[float] = None
    signal_pixel_count: int = 0
    mask_coverage_percent: float = 0.0
    connected_component_count: int = 0
    median_object_area: float = 0.0
    removed_object_count: int = 0
    status: str = "pending"
    error: Optional[str] = None
    warnings: list[str] = field(default_factory=list)
    # Axon + Puncta Hybrid
    puncta_threshold_used: Optional[float] = None
    hysteresis_axon_mask: Optional[np.ndarray] = None
    puncta_candidate_mask: Optional[np.ndarray] = None
    accepted_puncta_mask: Optional[np.ndarray] = None
    rejected_puncta_mask: Optional[np.ndarray] = None
    combined_raw_mask: Optional[np.ndarray] = None
    hysteresis_signal_pixels: int = 0
    puncta_candidate_count: int = 0
    accepted_puncta_count: int = 0
    rejected_puncta_count: int = 0
