from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional


class BatchConfigService:

    APPLICATION_VERSION = "0.1.0"

    @staticmethod
    def _new_batch_run_id() -> str:
        return str(uuid.uuid4())

    @staticmethod
    def _timestamp() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def build_batch_config(
        included_record_ids: list[str],
        bc_config: Optional[dict],
        norm_config: Optional[dict],
        output_root: str,
        successful: list[str],
        failed: list[tuple[str, str]],
        skipped: list[str],
    ) -> dict:
        return {
            "batch_run_id": BatchConfigService._new_batch_run_id(),
            "included_record_ids": included_record_ids,
            "background_correction_configuration": bc_config or {},
            "normalization_configuration": norm_config or {},
            "output_root": output_root,
            "results": {
                "successful_records": successful,
                "failed_records": [
                    {"record_id": rid, "error": err} for rid, err in failed
                ],
                "skipped_records": skipped,
            },
            "timestamp": BatchConfigService._timestamp(),
            "application_version": BatchConfigService.APPLICATION_VERSION,
        }

    @staticmethod
    def write_batch_config(path: str, config: dict) -> str:
        from arb.services.metadata_serialization_service import (
            MetadataSerializationService,
        )

        return MetadataSerializationService.write_json(path, config)
