from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from arb.models.alignment import AlignmentTransform
from arb.models.export import ExportMetadata
from arb.models.segment import ManualSegment
from arb.models.workflow import Phase1Stage
from arb.services.segment_service import SegmentService


@dataclass
class Phase1SegmentData:
    segment_id: str
    name: str
    polygon_points: list[tuple[float, float]]
    closed: bool
    visible: bool = True
    stale: bool = False

    @staticmethod
    def from_manual(s: ManualSegment) -> Phase1SegmentData:
        return Phase1SegmentData(
            segment_id=s.segment_id,
            name=s.name,
            polygon_points=list(s.polygon_points),
            closed=s.closed,
            visible=s.visible,
            stale=s.stale,
        )

    def to_manual(
        self, tiff_shape: tuple[int, int]
    ) -> ManualSegment:
        points = list(self.polygon_points)
        mask = SegmentService.rasterize_polygon(points, tiff_shape)
        bbox, centroid, area = SegmentService.compute_stats(mask)
        return ManualSegment(
            segment_id=self.segment_id,
            name=self.name,
            polygon_points=tuple(points),
            closed=self.closed,
            mask_bytes=SegmentService.serialize_mask(mask),
            bounding_box=bbox,
            centroid=centroid,
            area_pixels=area,
            visible=self.visible,
            stale=self.stale,
        )


@dataclass
class Phase1Session:
    version: int = 1
    source_tiff_path: str = ""
    tiff_page: int = 0
    atlas_folder_path: str = ""
    atlas_selected_index: int = -1
    transform: AlignmentTransform = field(default_factory=AlignmentTransform)
    segments: list[Phase1SegmentData] = field(default_factory=list)
    export_enabled_ids: list[str] = field(default_factory=list)
    metadata: ExportMetadata = field(default_factory=ExportMetadata)
    output_dir: str = ""
    outside_mode: str = "keep"
    save_binary_mask: bool = True
    save_png_preview: bool = False
    current_stage: Phase1Stage = Phase1Stage.ALIGNMENT
    next_segment_number: int = 1
    segment_color_index: int = 0
    selected_segment_id: Optional[str] = None

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": self.version,
            "source_tiff_path": self.source_tiff_path,
            "tiff_page": self.tiff_page,
            "atlas_folder_path": self.atlas_folder_path,
            "atlas_selected_index": self.atlas_selected_index,
            "transform": {
                "translate_x": self.transform.translate_x,
                "translate_y": self.transform.translate_y,
                "rotation_deg": self.transform.rotation_deg,
                "scale_x": self.transform.scale_x,
                "scale_y": self.transform.scale_y,
                "opacity": self.transform.opacity,
            },
            "segments": [
                {
                    "segment_id": s.segment_id,
                    "name": s.name,
                    "polygon_points": [
                        [float(x), float(y)] for x, y in s.polygon_points
                    ],
                    "closed": s.closed,
                    "visible": s.visible,
                    "stale": s.stale,
                }
                for s in self.segments
            ],
            "export_enabled_ids": self.export_enabled_ids,
            "metadata": {
                "rat_id": self.metadata.rat_id,
                "atlas_coordinate": self.metadata.atlas_coordinate,
                "slice_id": self.metadata.slice_id,
                "hemisphere": self.metadata.hemisphere,
                "experimental_group": self.metadata.experimental_group,
                "sex": self.metadata.sex,
            },
            "output_dir": self.output_dir,
            "outside_mode": self.outside_mode,
            "save_binary_mask": self.save_binary_mask,
            "save_png_preview": self.save_png_preview,
            "current_stage": self.current_stage.value,
            "next_segment_number": self.next_segment_number,
            "segment_color_index": self.segment_color_index,
            "selected_segment_id": self.selected_segment_id,
        }

    @staticmethod
    def from_dict(data: dict) -> Phase1Session:
        version = data.get("version", 1)
        t = data.get("transform", {})
        transform = AlignmentTransform(
            translate_x=t.get("translate_x", 0.0),
            translate_y=t.get("translate_y", 0.0),
            rotation_deg=t.get("rotation_deg", 0.0),
            scale_x=t.get("scale_x", 1.0),
            scale_y=t.get("scale_y", 1.0),
            opacity=t.get("opacity", 0.5),
        )
        segments = []
        for sd in data.get("segments", []):
            pts = [tuple(p) for p in sd.get("polygon_points", [])]
            segments.append(
                Phase1SegmentData(
                    segment_id=sd["segment_id"],
                    name=sd["name"],
                    polygon_points=pts,
                    closed=sd.get("closed", True),
                    visible=sd.get("visible", True),
                    stale=sd.get("stale", False),
                )
            )
        md = data.get("metadata", {})
        metadata = ExportMetadata(
            rat_id=md.get("rat_id", ""),
            atlas_coordinate=md.get("atlas_coordinate", ""),
            slice_id=md.get("slice_id", ""),
            hemisphere=md.get("hemisphere", ""),
            experimental_group=md.get("experimental_group", ""),
            sex=md.get("sex", ""),
        )
        stage_str = data.get("current_stage", "ALIGNMENT")
        try:
            stage = Phase1Stage(stage_str)
        except ValueError:
            stage = Phase1Stage.ALIGNMENT
        return Phase1Session(
            version=version,
            source_tiff_path=data.get("source_tiff_path", ""),
            tiff_page=data.get("tiff_page", 0),
            atlas_folder_path=data.get("atlas_folder_path", ""),
            atlas_selected_index=data.get("atlas_selected_index", -1),
            transform=transform,
            segments=segments,
            export_enabled_ids=data.get("export_enabled_ids", []),
            metadata=metadata,
            output_dir=data.get("output_dir", ""),
            outside_mode=data.get("outside_mode", "keep"),
            save_binary_mask=data.get("save_binary_mask", True),
            save_png_preview=data.get("save_png_preview", False),
            current_stage=stage,
            next_segment_number=data.get("next_segment_number", 1),
            segment_color_index=data.get("segment_color_index", 0),
            selected_segment_id=data.get("selected_segment_id"),
        )
