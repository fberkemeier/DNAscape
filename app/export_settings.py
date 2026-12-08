"""Workflow settings API with client resolution installed by the app layer."""

from __future__ import annotations

import sys

from app.preferences import client_settings
from dnascape._resources import MemoryPolicy, set_local_memory_provider
from dnascape.workflows import export_settings as _workflow
from dnascape.workflows.export_settings import (
    CACHE_FILE_FORMAT_OPTIONS as CACHE_FILE_FORMAT_OPTIONS,
)
from dnascape.workflows.export_settings import (
    COMPRESSION_OPTIONS as COMPRESSION_OPTIONS,
)
from dnascape.workflows.export_settings import (
    DATA_FILE_FORMAT_OPTIONS as DATA_FILE_FORMAT_OPTIONS,
)
from dnascape.workflows.export_settings import (
    DEFAULT_CONTROL_FONT_SIZE_PX as DEFAULT_CONTROL_FONT_SIZE_PX,
)
from dnascape.workflows.export_settings import (
    DEFAULT_CONVERSION_MEMORY_LIMIT_MB as DEFAULT_CONVERSION_MEMORY_LIMIT_MB,
)
from dnascape.workflows.export_settings import (
    MAX_CONTROL_FONT_SIZE_PX as MAX_CONTROL_FONT_SIZE_PX,
)
from dnascape.workflows.export_settings import (
    MAX_CONVERSION_MEMORY_LIMIT_MB as MAX_CONVERSION_MEMORY_LIMIT_MB,
)
from dnascape.workflows.export_settings import (
    MIN_CONTROL_FONT_SIZE_PX as MIN_CONTROL_FONT_SIZE_PX,
)
from dnascape.workflows.export_settings import (
    ExportSettings as ExportSettings,
)
from dnascape.workflows.export_settings import (
    get_export_settings as get_export_settings,
)
from dnascape.workflows.export_settings import (
    normalize_compression as normalize_compression,
)
from dnascape.workflows.export_settings import (
    reset_export_settings as reset_export_settings,
)

_workflow.set_settings_provider(client_settings)


def _client_memory_policy():
    settings = client_settings()
    if settings is None:
        return None
    return MemoryPolicy(settings.automatic_memory_budget, settings.memory_limit_gib)


set_local_memory_provider(_client_memory_policy)
sys.modules[__name__] = _workflow
