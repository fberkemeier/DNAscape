"""Mapping defaults, applied to the active scientific branch only.

Keep these values explicit: a global iteration cap silently changes unrelated
solvers and makes the displayed settings disagree with their accuracy budget.
Benchmark scripts and tuning reports are kept locally outside version control.
"""

from dataclasses import replace


# Explicit opt-in for preprocessed K562 chr1 timing and RFD on a 1 kb grid.
# Also usable from Python with rmap(..., bidirectional_fit=True, **K562_CHR1_SPEED_PRESET).
K562_CHR1_SPEED_PRESET = {
    "bidirectional_iterations": 36,
    "reference_speed": 1.49,
    "speed_bounds": (0.55, 2.35),
    "bidirectional_gap_timing": 550.0,
    "bidirectional_weight": 390.0,
    "bidirectional_prior": 50.0,
    "bidirectional_length": 20.0,
}


def mapping_defaults(route, settings, shape=None):
    if getattr(route, "unified_kinetics", False):
        return tuple(settings)
    overrides: dict[str, float | int] = {
        item.key: 100 for item in settings
        if item.key.endswith("sim_number") and item.has_default
    }
    if route.method == "timing_and_directionality_to_spatial_fork_speed":
        # The K562 profiles use this timing together with RFD = 0 for gaps.
        # Clearing the field restores rmap's default of keeping every bin.
        overrides["bidirectional_gap_timing"] = 550.0
    elif route.target == "initiation_rate" and shape == "weibull":
        overrides.update(
            maxiter=20 if route.output_dependence == "spacetime" else 10,
            alpha_smooth=0.1,
        )
    elif route.method in {
        "timing_and_speed_to_initiation_rate", "timing_to_firing_constant_fork_speed",
    }:
        # code_fit.py used the homogeneous timing law's squared-ratio update.
        # Keep ten steps; the page restores 0.6 when stalling is enabled.
        overrides.update(maxiter=10, fit_step=2.0)
    elif route.target == "initiation_rate" and shape == "free":
        if route.output_dependence in {"time", "spacetime"}:
            overrides.update(temporal_maxiter=30)
        if route.output_dependence == "spacetime":
            overrides.update(space_maxiter=30)
    return tuple(
        replace(item, default=overrides[item.key], has_default=True)
        if item.key in overrides else item
        for item in settings
    )
