from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Callable


class AtomicWriteService:

    @staticmethod
    def write(path: str, writer: Callable[[str], None]) -> str:
        path = str(Path(path).resolve())
        parent = os.path.dirname(path)
        os.makedirs(parent, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(
            dir=parent, prefix=".tmp_", suffix=os.path.splitext(path)[1]
        )
        os.close(fd)
        try:
            writer(tmp_path)
            os.replace(tmp_path, path)
        except BaseException:
            if os.path.isfile(tmp_path):
                os.remove(tmp_path)
            raise
        return path
