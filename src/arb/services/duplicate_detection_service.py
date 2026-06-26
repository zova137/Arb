from __future__ import annotations

from arb.models.processed_segment import ProcessedSegmentRecord


class DuplicateDetectionService:

    @staticmethod
    def find_duplicate_record_ids(
        records: list[ProcessedSegmentRecord],
    ) -> set[str]:
        seen: set[str] = set()
        duplicates: set[str] = set()
        for r in records:
            if r.image_path in seen:
                duplicates.add(r.record_id)
            seen.add(r.image_path)
        return duplicates
