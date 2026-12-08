"""Compatibility imports for :mod:`dnascape.workflows.simulation`.

The app and headless scripts share the same module instance, including
process-local locks, export preferences, and private helper overrides.
"""

from __future__ import annotations

import sys

from dnascape.workflows import simulation as _workflow
from dnascape.workflows.simulation import (
    CORE_OUTPUT_KEYS as CORE_OUTPUT_KEYS,
)
from dnascape.workflows.simulation import (
    DETAILED_XT_ARRAY_COUNT as DETAILED_XT_ARRAY_COUNT,
)
from dnascape.workflows.simulation import (
    DETAILED_XT_ITEM_BYTES as DETAILED_XT_ITEM_BYTES,
)
from dnascape.workflows.simulation import (
    DISTRIBUTION_OUTPUT_KEYS as DISTRIBUTION_OUTPUT_KEYS,
)
from dnascape.workflows.simulation import (
    MAX_DETAILED_XT_BYTES as MAX_DETAILED_XT_BYTES,
)
from dnascape.workflows.simulation import (
    MAX_DETAILED_XT_CELLS as MAX_DETAILED_XT_CELLS,
)
from dnascape.workflows.simulation import (
    MAX_INTER_ORIGIN_SAMPLES as MAX_INTER_ORIGIN_SAMPLES,
)
from dnascape.workflows.simulation import (
    MAX_REPLICATES as MAX_REPLICATES,
)
from dnascape.workflows.simulation import (
    MAX_REPLICON_SAMPLES as MAX_REPLICON_SAMPLES,
)
from dnascape.workflows.simulation import (
    MAX_RETAINED_REPLICATION_PROFILE_BYTES as MAX_RETAINED_REPLICATION_PROFILE_BYTES,
)
from dnascape.workflows.simulation import (
    MAX_RETAINED_REPLICATION_PROFILES as MAX_RETAINED_REPLICATION_PROFILES,
)
from dnascape.workflows.simulation import (
    MAX_SPATIAL_BINS as MAX_SPATIAL_BINS,
)
from dnascape.workflows.simulation import (
    MAX_TIME_POINTS as MAX_TIME_POINTS,
)
from dnascape.workflows.simulation import (
    POOLED_DISTRIBUTION_OUTPUT_KEYS as POOLED_DISTRIBUTION_OUTPUT_KEYS,
)
from dnascape.workflows.simulation import (
    REPLICATE_OUTPUT_KEYS as REPLICATE_OUTPUT_KEYS,
)
from dnascape.workflows.simulation import (
    TIME_DISTRIBUTION_OUTPUT_KEYS as TIME_DISTRIBUTION_OUTPUT_KEYS,
)
from dnascape.workflows.simulation import (
    TIME_OUTPUT_KEYS as TIME_OUTPUT_KEYS,
)
from dnascape.workflows.simulation import (
    XT_OUTPUT_KEYS as XT_OUTPUT_KEYS,
)
from dnascape.workflows.simulation import (
    CancelChecker as CancelChecker,
)
from dnascape.workflows.simulation import (
    ConstantSimulationRequest as ConstantSimulationRequest,
)
from dnascape.workflows.simulation import (
    ConstantSimulationResult as ConstantSimulationResult,
)
from dnascape.workflows.simulation import (
    ProgressReporter as ProgressReporter,
)
from dnascape.workflows.simulation import (
    reset_simulations as reset_simulations,
)
from dnascape.workflows.simulation import (
    run_constant_simulation as run_constant_simulation,
)
from dnascape.workflows.simulation import (
    simulation_generation as simulation_generation,
)
from dnascape.workflows.simulation import (
    simulation_was_reset as simulation_was_reset,
)
from dnascape.workflows.simulation import (
    validate_constant_simulation as validate_constant_simulation,
)

sys.modules[__name__] = _workflow
