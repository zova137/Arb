# Models

All models live in `src/arb/models/`. They are `dataclasses` and `Enum` definitions — no business logic.

## File List

| File | Key Types | Purpose |
|---|---|---|
| `image_data.py` | `ImageMetadata` (frozen), `LoadedImage` | Core image metadata and loaded image container |
| `atlas_data.py` | `AtlasImage` (extends `ImageMetadata`), `AtlasCollection` | Atlas image data and collection |
| `alignment.py` | `AlignmentTransform` (frozen) | Atlas-to-image transform parameters |
| `segment.py` | `ManualSegment`, `SegmentDrawingState` | Manual polygon segments |
| `boundary.py` | `BoundaryExtractionSettings` | Boundary extraction configuration |
| `export.py` | `ExportSettings`, `ExportResult`, `OutsideMode`, `ExportMetadata` | Export configuration and results |
| `session.py` | `Phase1Session`, `Phase1SegmentData` | Full Phase 1 session state |
| `workflow.py` | `Phase1Stage` | Phase 1 workflow stage enum |
| `processing.py` | `ProcessingConfig`, `CorrectionResult`, `NormalizationConfig`, `NormalizationResult`, `ThresholdConfig`, `ThresholdResult`, `StructureAwareConfig`, `StructureAwareResult`, `BrightnessContinuityConfig`, `BrightnessContinuityResult`, `NoiseEstimate`, 8+ enums | All Phase 2 processing models (largest model file, ~334 lines) |
| `processed_segment.py` | `ProcessedSegmentRecord`, `ProcessedDataset`, `FileRole` | Saved processing results per segment |
| `stages.py` | `WorkflowStep`, `StepStatus`, `DetectionStage`, `StageStatus`, `StagePreviewState`, `StageDependencyGraph`, `STAGE_DISPLAY`, `STAGE_PRESETS` | Workflow pipeline stages, dependency graph, presets |

## Key Patterns

### Frozen dataclasses for value objects
```python
@dataclass(frozen=True)
class AlignmentTransform:
    translate_atlas_centroid: tuple[float, float]
    scale_xy: float
    rotation_deg: float
    translate_image_center: tuple[float, float]
    translate_user_xy: tuple[float, float]
```

### Mutable dataclasses with default factories
```python
@dataclass
class ThresholdResult:
    record_id: str
    method: ThresholdMethod
    warnings: list[str] = field(default_factory=list)
```

### Enum-based method selection
Processing methods are `str` Enums for serialization:
```python
class ThresholdMethod(str, Enum):
    MANUAL = "manual"
    OTSU = "otsu"
    # ...
```

### Stage dependency graph
`StageDependencyGraph` (`stages.py`) defines which processing stages invalidate downstream stages — used for incremental preview updates.

### Transform order (documented in code)
1. Translate atlas centroid to origin
2. Scale X/Y
3. Rotate
4. Translate to TIFF center
5. Apply user translation X/Y
