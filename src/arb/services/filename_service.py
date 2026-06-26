from __future__ import annotations

import re
import unicodedata

_WINDOWS_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


class FilenameService:

    @staticmethod
    def sanitize(name: str) -> str:
        sanitized = unicodedata.normalize("NFKD", name)
        sanitized = re.sub(r'[<>:"/\\|?*]', "_", sanitized)
        sanitized = sanitized.strip(". ")
        if not sanitized:
            sanitized = "unnamed"
        stem, dot, ext = sanitized.partition(".")
        base = stem.strip(". ")
        if not base:
            base = "unnamed"
        if dot:
            sanitized = base + dot + ext
        else:
            sanitized = base
        if FilenameService._is_reserved(sanitized):
            sanitized = f"_{sanitized}"
        if not sanitized:
            sanitized = "unnamed"
        return sanitized

    @staticmethod
    def validate_segment_name(name: str) -> tuple[bool, str]:
        if not name or not name.strip():
            return False, "Segment name must not be empty"
        sanitized = FilenameService.sanitize(name)
        if not sanitized:
            return False, "Segment name is empty after sanitization"
        if sanitized != name:
            return (
                False,
                f"Name contains invalid characters. "
                f"Suggestion: '{sanitized}'",
            )
        return True, ""

    @staticmethod
    def _is_reserved(name: str) -> bool:
        stem = name.rsplit(".", 1)[0].upper()
        return stem in _WINDOWS_RESERVED
