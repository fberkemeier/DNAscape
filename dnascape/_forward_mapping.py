"""Deterministic forward fields with an automatically completed time axis."""

import numpy as np

from .mapping import (
    _compact_space_time_field, _field_time_length, _resolve_n_bins_from_fields,
    map_replicated_fraction_xt,
)
from .utils import check_cancelled


def _sample_rows(raw, source_clock, clock):
    """Extend sampled profiles by holding their endpoints, in bounded blocks."""
    from ._forward_fraction import DENSE_FRACTION_VALUES, WORK_VALUES
    from ._resources import hosted

    if np.array_equal(clock, source_clock):
        return raw
    shape = (len(raw), len(clock))
    if not hosted() and raw.shape[0] * len(clock) > DENSE_FRACTION_VALUES:
        from ._kinetic_tiled import disk_array
        result = disk_array(shape)
    else:
        result = np.empty(shape)
    # The completed integration grid normally only adds a tail and possibly t=0.
    offset = int(clock[0] < source_clock[0])
    common = min(len(clock) - offset, len(source_clock))
    aligned = np.array_equal(clock[offset:offset + common], source_clock[:common])
    block = max(1, WORK_VALUES // len(clock))
    for start in range(0, len(raw), block):
        check_cancelled()
        rows = raw[start:start + block]
        out = result[start:start + block]
        if aligned:
            out[:, :offset] = rows[:, :1]
            out[:, offset:offset + common] = rows[:, :common]
            out[:, offset + common:] = rows[:, -1:]
        else:
            for row, target in zip(rows, out):
                target[:] = np.interp(clock, source_clock, row)
    return result


def fraction_field(firing, speed, **options):
    """Return f(x,t) and its actual clock, extending automatic clocks to completion.

    Supplied clocks retain their meaning. Beyond an uploaded temporal profile,
    the last kinetic value is held, as in the other deterministic forward maps.
    """
    options = dict(options)
    complete = bool(options.pop("_complete", False))
    dx = float(options.get("resolution", 1.))
    dt = float(options.get("resolution_time", 5.))
    n = _resolve_n_bins_from_fields(
        firing, speed, n_bins=options.get("n_bins"), resolution_x=dx,
        genome_length=options.get("genome_length"), interval_kb=options.get("interval_kb"),
    )
    if n is None:
        raise ValueError("Provide a spatial profile or a region length.")
    from ._resources import hosted
    # Large local fractions use bounded working arrays and mapped output.
    # Keep admission limits for the hosted and legacy dense calculations.
    time_limit = min(100_000, 64_000_000 // int(n)) if hosted() or options.get("backend") == "legacy" else 100_000
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("Time step must be finite and positive.")
    if complete:
        from ._kinetic_tail import eventual_sources

        supplied_rates = np.asarray(firing, dtype=float)
        if np.any(~np.isfinite(supplied_rates)) or np.any(supplied_rates < 0):
            raise ValueError("Initiation rate must contain finite non-negative values.")
        terminal_rates = (supplied_rates[:, -1] if supplied_rates.ndim == 2
                          and supplied_rates.shape[1] > 1 else supplied_rates.reshape(-1))
        terminal_rates = np.broadcast_to(terminal_rates, (int(n),))
        if not np.all(eventual_sources(terminal_rates, dx,
                      options.get("neighbourhood_range", 2000.), bool(options.get("perQ", False)))):
            raise ValueError("The initiation profile leaves a non-zero probability of unreplicated DNA; its unconditional mean replication time is infinite.")
    explicit = options.get("time_grid")
    maximum = options.get("max_time", options.get("max_rep_time"))
    if maximum is None:
        maximum = options.get("max_rep_time")
    automatic = complete or (explicit is None and maximum is None)
    if explicit is not None:
        clock = np.asarray(explicit, dtype=float)
    elif maximum is not None:
        maximum = float(maximum)
        if not np.isfinite(maximum) or maximum <= 0:
            raise ValueError("Maximum time must be finite and positive.")
        count = maximum / dt
        if not np.isfinite(count) or count > time_limit - 1:
            raise ValueError("The computed time domain is too large. Increase the spatial or temporal resolution.")
        clock = np.append(np.arange(0., maximum, dt), maximum)
    else:
        rates = np.asarray(firing, dtype=float)
        speeds = np.asarray(speed, dtype=float)
        if np.any(~np.isfinite(rates)) or np.any(rates < 0):
            raise ValueError("Initiation rate must contain finite values >= 0.")
        if np.any(~np.isfinite(speeds)) or np.any(speeds <= 0):
            raise ValueError("Fork speed must contain finite positive values.")
        support = max((_field_time_length(a, n) or 1) for a in (firing, speed))
        average = float(np.mean(rates))
        velocity = float(np.median(speeds))
        characteristic = np.sqrt(np.pi / (4. * average * velocity)) if average > 0 else dt
        waiting = 1. / (average * max((n - 1) * dx, dx)) if average > 0 else dt
        maximum = max(2. * dt, (support - 1) * dt, 6. * characteristic, 12. * waiting)
        count = maximum / dt
        if not np.isfinite(count) or count > time_limit - 1:
            raise ValueError("The computed time domain is too large. Increase the spatial or temporal resolution.")
        clock = np.arange(int(np.ceil(count)) + 1, dtype=float) * dt
    if (clock.ndim != 1 or not clock.size or np.any(~np.isfinite(clock))
            or clock[0] < 0 or np.any(np.diff(clock) <= 0)):
        raise ValueError("Time grid must be a non-empty finite increasing vector starting at or after zero.")
    if clock.size > time_limit:
        raise ValueError("The computed time domain is too large. Increase the spatial or temporal resolution.")
    native_clock = None if explicit is None else np.asarray(explicit, dtype=float).copy()
    if complete and clock.size and clock[0] > 0:
        clock = np.insert(clock, 0, 0.0)

    def on_clock(values):
        # Uploaded temporal samples retain their original (possibly irregular)
        # clock while a mean-timing calculation extends the integration tail.
        raw = np.asarray(values, dtype=float)
        if raw.ndim != 2 or raw.shape[1] <= 1:
            return values
        source_clock = (native_clock if native_clock is not None and raw.shape[1] == native_clock.size else
                        (0.0 if native_clock is None else native_clock[0])
                        + np.arange(raw.shape[1], dtype=float) * dt)
        return _sample_rows(raw, source_clock, clock)

    while True:
        check_cancelled()
        # Check before allocating any space-time fields or expanding profiles.
        if clock.size > time_limit:
            raise ValueError("The computed time domain is too large. Increase the spatial or temporal resolution.")
        selected = {key: value for key, value in options.items()
                    if key not in {"time_grid", "max_time", "max_rep_time"}}
        field = map_replicated_fraction_xt(on_clock(firing), on_clock(speed), time_grid=clock, **selected)
        if not automatic or np.max(1. - field[:, -1]) <= 1e-9 or not np.any(firing):
            return clock, field
        # A finite initiation pulse can leave an unreplicated population. Once
        # its cones cover the domain, extra time cannot remove that population.
        terminal = np.asarray(firing)
        if terminal.ndim == 2 and terminal.shape[1] > 1:
            last_rate = terminal[:, -1]
            support_end = (terminal.shape[1] - 1) * dt
            crossing = max(n * dx / float(np.min(speed)), dt)
            if not np.any(last_rate) and clock[-1] >= support_end + crossing:
                return clock, field
        del field
        end = max(2. * float(clock[-1]), float(clock[-1]) + dt)
        extension_count = (end + .01 * dt - (float(clock[-1]) + dt)) / dt
        available = time_limit - clock.size
        if not np.isfinite(extension_count) or extension_count > available:
            raise ValueError("The computed time domain is too large. Increase the spatial or temporal resolution.")
        extension = np.arange(float(clock[-1]) + dt, end + .01 * dt, dt)
        clock = np.concatenate((clock, extension))


def timing_from_fraction(clock, fraction, *, require_complete=True):
    from ._forward_fraction import WORK_VALUES

    fraction = np.asarray(fraction)
    if require_complete:
        _check_complete(fraction)
    weights = _trapezoid_weights(clock)
    timing = np.empty(len(fraction))
    block = max(1, WORK_VALUES // len(clock))
    for start in range(0, len(fraction), block):
        check_cancelled()
        survival = 1. - fraction[start:start + block]
        timing[start:start + block] = np.einsum("xt,t->x", survival, weights)
    return timing


def _check_complete(fraction):
    if np.max(1. - fraction[:, -1]) > 1e-7:
        raise ValueError("The firing profile leaves an unreplicated fraction; finite mean timing cannot be determined.")


def _trapezoid_weights(clock):
    # Reuse the same quadrature weights across all positions, including on
    # irregular time grids. Integrate survival directly to retain small tails.
    half = .5 * np.diff(clock)
    weights = np.zeros(len(clock))
    weights[:-1] = half
    weights[1:] += half
    return weights


def temporal_directionality(clock, fraction, speed, dx, dt, native_time, periodic):
    """Integrate the velocity-weighted survival gradient with one halo row."""
    from ._forward_fraction import WORK_VALUES

    _check_complete(fraction)
    weights = _trapezoid_weights(clock)
    n, nt = fraction.shape
    speed = np.asarray(speed, dtype=float)

    def velocity(rows):
        if native_time is not None and rows.shape[1] == len(native_time):
            return _sample_rows(rows, native_time, clock)
        return _compact_space_time_field(rows, nt, len(rows), clock, dt, "fork_speed", positive=True).T

    if len(speed) == 1:
        weights *= velocity(speed)[0]
    result = np.empty(n)
    block = max(1, WORK_VALUES // nt)
    for start in range(0, n, block):
        check_cancelled()
        stop = min(start + block, n)
        # The first edge joins the last and first sites on a circle.
        region = slice(start - 1, stop) if start else np.arange(-1, stop)
        survival = 1. - fraction[region]
        gradient = np.diff(survival, axis=0)
        if len(speed) > 1:
            v = velocity(speed[region])
            gradient *= .5 * (v[1:] + v[:-1])
        result[start:stop] = np.einsum("xt,t->x", gradient, weights)
    if not periodic:
        result[0] = 0.
    return result / dx
