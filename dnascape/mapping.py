"""Deterministic mapping functions between replication observables."""

import numpy as np

from .utils import check_cancelled, fast_shift_add, initial_prediction, interp_nans, logistic, report_measured_work, smoothf


def _normalise_resolution_x(resolution=1.0, resolution_x=None):
    if resolution_x is not None:
        resolution = resolution_x
    resolution = float(resolution)
    if not np.isfinite(resolution) or resolution <= 0:
        raise ValueError("resolution_x must be a finite positive value.")
    return resolution


def _n_bins_from_interval(resolution_x, genome_length=None, interval_kb=None):
    if interval_kb is not None:
        if len(interval_kb) != 2:
            raise ValueError("interval_kb must be a (start_kb, end_kb) pair.")
        start_kb, end_kb = map(float, interval_kb)
        genome_length = end_kb - start_kb
    if genome_length is None:
        return None
    genome_length = float(genome_length)
    if not np.isfinite(genome_length) or genome_length <= 0:
        raise ValueError("genome_length must be a finite positive value in kb.")
    n = int(np.ceil(genome_length / resolution_x))
    if n <= 0:
        raise ValueError("genome_length/resolution_x must define at least one bin.")
    return n


def _spatial_length(field):
    arr = np.asarray(field)
    if arr.size == 1:
        return None
    if arr.ndim == 1:
        return int(arr.size)
    if arr.ndim == 2:
        if arr.shape[0] == 1 and arr.shape[1] > 1:
            return None
        if arr.shape[1] == 1 and arr.shape[0] > 1:
            return int(arr.shape[0])
        return int(arr.shape[0])
    return None


def _resolve_n_bins_from_fields(*fields, n_bins=None, resolution_x=1.0, genome_length=None, interval_kb=None):
    candidates = [length for length in (_spatial_length(field) for field in fields) if length is not None]
    interval_n = _n_bins_from_interval(
        resolution_x,
        genome_length=genome_length,
        interval_kb=interval_kb,
    )
    if interval_n is not None:
        candidates.append(interval_n)

    if n_bins is not None:
        n = int(n_bins)
        if n <= 0:
            raise ValueError("n_bins must be a positive integer.")
        if any(candidate != n for candidate in candidates):
            raise ValueError("n_bins is inconsistent with supplied spatial fields or interval.")
        return n

    unique = set(candidates)
    if len(unique) == 1:
        return unique.pop()
    if len(unique) > 1:
        raise ValueError("Spatial fields or interval imply inconsistent numbers of bins.")
    return None


def _edge_fork_speed(fork_speed, n, perQ=False):
    """Return scalar or edge-local speeds for timing-gradient maps."""
    v = np.asarray(fork_speed, dtype=float)
    if v.size == 1:
        scalar = float(v.reshape(-1)[0])
        if not np.isfinite(scalar) or scalar <= 0:
            raise ValueError("fork_speed must be finite and positive.")
        return scalar

    v = np.squeeze(v)
    if v.ndim != 1 or v.size != n:
        raise ValueError("fork_speed must be scalar or an x-dependent array matching timing.")
    if np.any(~np.isfinite(v)) or np.any(v <= 0):
        raise ValueError("fork_speed entries must be finite and positive.")

    if perQ:
        return 0.5 * (v + np.roll(v, 1))

    edge_speed = np.empty_like(v, dtype=float)
    edge_speed[0] = v[0]
    edge_speed[1:] = 0.5 * (v[1:] + v[:-1])
    return edge_speed


def _cumtrapz_rows(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    dx = np.diff(x)
    out = np.zeros_like(y, dtype=float)
    out[:, 1:] = np.cumsum(0.5 * (y[:, :-1] + y[:, 1:]) * dx[None, :], axis=1)
    return out


def _cumtrapz_1d(y, x):
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    out = np.zeros_like(y, dtype=float)
    out[1:] = np.cumsum(0.5 * (y[:-1] + y[1:]) * np.diff(x))
    return out


def _field_time_length(field, n_positions):
    arr = np.asarray(field)
    if arr.size == 1 or arr.ndim <= 1:
        return None
    if arr.ndim == 2:
        if arr.shape[0] == 1 and arr.shape[1] > 1:
            return int(arr.shape[1])
        if arr.shape[1] == 1:
            return None
        if arr.shape[0] == n_positions:
            return int(arr.shape[1])
    return None


def _fraction_time_axis(fields, n_positions, resolution_time=5.0, time_grid=None, max_time=None):
    resolution_time = float(resolution_time)
    if not np.isfinite(resolution_time) or resolution_time <= 0:
        raise ValueError("resolution_t must be a finite positive value.")

    if time_grid is not None:
        t = np.asarray(time_grid, dtype=float)
        if t.ndim != 1 or t.size == 0:
            raise ValueError("time_grid must be a non-empty one-dimensional array.")
        if np.any(~np.isfinite(t)) or (t.size > 1 and np.any(np.diff(t) <= 0)):
            raise ValueError("time_grid must contain finite, strictly increasing values.")
        return t

    lengths = [
        length for length in (_field_time_length(field, n_positions) for field in fields)
        if length is not None
    ]
    if lengths:
        return np.arange(max(lengths), dtype=float) * resolution_time

    if max_time is None:
        raise ValueError("replicated_fraction_xt requires time_grid or max_time for time-independent inputs.")
    max_time = float(max_time)
    if not np.isfinite(max_time) or max_time <= 0:
        raise ValueError("max_time must be finite and positive.")
    return np.arange(0.0, max_time + resolution_time, resolution_time)


def _sample_time_grid(rows, source, clock, minimum_step):
    """Interpolate time rows, holding endpoint values beyond the supplied clock."""
    # Extending the integration horizon just appends copies of the last row.
    # Avoid gathering the entire space-time input twice for that common case.
    shared = min(len(clock), len(source))
    if (rows.shape[1] > 1 and shared and np.array_equal(source[:shared], clock[:shared])
            and np.isfinite(rows).all()):
        out = np.empty((len(clock), rows.shape[1]))
        out[:shared] = rows[:shared]
        out[shared:] = rows[-1]
        return out
    lower = np.clip(np.searchsorted(source, clock, side="right") - 1, 0, len(rows) - 1)
    upper = np.minimum(lower + 1, len(rows) - 1)
    denominator = np.maximum(source[upper] - source[lower], minimum_step)
    weight = np.clip((clock - source[lower]) / denominator, 0.0, 1.0)
    if len(clock) * rows.shape[1] < 65536:
        return (1. - weight[:, None]) * rows[lower] + weight[:, None] * rows[upper]
    out = np.empty((len(clock), rows.shape[1]))
    block = max(1, 65536 // rows.shape[1])
    for start in range(0, len(clock), block):
        check_cancelled()
        s = slice(start, start + block)
        w = weight[s, None]
        np.multiply(1. - w, rows[lower[s]], out=out[s])
        out[s] += w * rows[upper[s]]
    return out


def _interp_time_rows(arr, time_grid, resolution_time):
    arr = np.asarray(arr, dtype=float)
    if arr.shape[0] == time_grid.size:
        return arr.copy()

    source_time = time_grid[0] + np.arange(arr.shape[0], dtype=float) * float(resolution_time)
    return _sample_time_grid(arr, source_time, time_grid, 1e-12)


def _field_samples(field, n, t, resolution_time, name, positive):
    """Validate only the varying dimensions before broadcasting."""
    values = np.asarray(field, dtype=float)
    if values.size == 1:
        base = values.reshape(1, 1).copy()
    elif values.ndim == 1 and values.size == n:
        base = values.reshape(1, n).copy()
    elif values.ndim == 2 and values.shape[0] == 1 and values.shape[1] > 1:
        base = _interp_time_rows(values.reshape(-1, 1), t, resolution_time)
    elif values.ndim == 2 and values.shape[1] == 1:
        if values.shape[0] != n:
            raise ValueError(f"{name} column profiles must match the number of positions.")
        base = values.reshape(1, n).copy()
    elif values.ndim == 2 and values.shape[0] == n:
        base = _interp_time_rows(values.T, t, resolution_time)
    else:
        raise ValueError(
            f"{name} must be scalar, x-dependent, time-dependent, or space-time dependent."
        )
    if np.any(~np.isfinite(base)) or np.any(base < 0):
        raise ValueError(f"{name} must contain finite values >= 0.")
    if positive and np.any(base <= 0):
        raise ValueError(f"{name} must contain finite positive values.")
    return base


def _compact_space_time_field(field, n_time, n, t, resolution_time, name, positive=False):
    """Use a read-only view for dimensions that do not vary."""
    base = _field_samples(field, n, t, resolution_time, name, positive)
    return np.broadcast_to(base, (n_time, n))


def _expand_space_time_field(field, n_time, n_positions, time_grid, resolution_time, name, positive=False):
    """Return independent writable samples for callers that need a dense field."""
    base = _field_samples(field, n_positions, time_grid, resolution_time, name, positive)
    shape = n_time, n_positions
    return base if base.shape == shape else np.broadcast_to(base, shape).copy()


def _integrate_cdf_between(cdf_row, x, left, right):
    a = np.clip(np.minimum(left, right), x[0], x[-1])
    b = np.clip(np.maximum(left, right), x[0], x[-1])
    return np.maximum(np.interp(b, x, cdf_row) - np.interp(a, x, cdf_row), 0.0)


def _replicated_fraction_constant_speed_static_I(x, time_grid, initiation_rate_x, fork_speed):
    return _replicated_fraction_static_kinetics(x, time_grid, initiation_rate_x,
                                               np.full(x.size, fork_speed))


def _replicated_fraction_static_kinetics(x, time_grid, initiation_rate_x, fork_speed_x):
    """Integrate partial source intervals exactly in fork travel-time coordinates."""
    if x.size < 2:
        return np.outer(time_grid, initiation_rate_x)
    travel = _cumtrapz_1d(1. / fork_speed_x, x)
    cdf = _cumtrapz_1d(initiation_rate_x, x)
    primitive = _cumtrapz_1d(cdf, travel)
    slope = np.diff(cdf) / np.diff(travel)

    def integrated_cdf(points):
        index = np.clip(np.searchsorted(travel, points, side="right") - 1, 0, x.size - 2)
        distance = np.clip(points, travel[0], travel[-1]) - travel[index]
        result = primitive[index] + cdf[index] * distance + .5 * slope[index] * distance**2
        result = np.where(points < travel[0], 0., result)
        return np.where(points > travel[-1], primitive[-1] + cdf[-1] * (points - travel[-1]), result)

    center = integrated_cdf(travel)
    rows = []
    for index, time in enumerate(time_grid):
        check_cancelled()
        report_measured_work(index / time_grid.size)
        rows.append(integrated_cdf(travel + time) - 2. * center + integrated_cdf(travel - time))
    return np.maximum(rows, 0.)


def _replicated_fraction_constant_speed(x, time_grid, initiation_rate_xt, fork_speed):
    I_mid = 0.5 * (initiation_rate_xt[:-1] + initiation_rate_xt[1:])
    cdf = _cumtrapz_rows(I_mid, x)
    A = np.zeros_like(initiation_rate_xt, dtype=float)

    for n in range(1, time_grid.size):
        check_cancelled()
        total = np.zeros(x.size, dtype=float)
        for k in range(n):
            if k % 32 == 0:
                check_cancelled()
                report_measured_work((n * (n - 1) + 2 * k) / (time_grid.size * (time_grid.size - 1)))
            dt = time_grid[k + 1] - time_grid[k]
            tau_mid = 0.5 * (time_grid[k + 1] + time_grid[k])
            radius = fork_speed * (time_grid[n] - tau_mid)
            total += dt * _integrate_cdf_between(cdf[k], x, x - radius, x + radius)
        A[n] = total
    return A


def _replicated_fraction_time_speed(x, time_grid, initiation_rate_xt, fork_speed_t):
    I_mid = 0.5 * (initiation_rate_xt[:-1] + initiation_rate_xt[1:])
    cdf = _cumtrapz_rows(I_mid, x)
    v = np.asarray(fork_speed_t, dtype=float).reshape(-1)
    if v.size != time_grid.size:
        source_time = time_grid[0] + np.arange(v.size, dtype=float) * float(
            time_grid[1] - time_grid[0] if time_grid.size > 1 else 1.0
        )
        v = np.interp(time_grid, source_time, v)
    C = np.zeros(time_grid.size, dtype=float)
    if time_grid.size > 1:
        dt = np.diff(time_grid)
        C[1:] = np.cumsum(0.5 * (v[:-1] + v[1:]) * dt)

    A = np.zeros_like(initiation_rate_xt, dtype=float)
    for n in range(1, time_grid.size):
        check_cancelled()
        total = np.zeros(x.size, dtype=float)
        for k in range(n):
            if k % 32 == 0:
                check_cancelled()
                report_measured_work((n * (n - 1) + 2 * k) / (time_grid.size * (time_grid.size - 1)))
            dt = time_grid[k + 1] - time_grid[k]
            midpoint = .5 * (C[k] + C[k + 1])
            radius = max(C[n] - midpoint, 0.0)
            total += dt * _integrate_cdf_between(cdf[k], x, x - radius, x + radius)
        A[n] = total
    return A


@initial_prediction
def _static_firing_timing_time_speed(source_x, source_cdf, target_x, time_grid, speed):
    """Integrate survival at observation sites while retaining every source origin.

    This is the same closed time-speed cone integral as
    ``_replicated_fraction_time_speed`` for static initiation. Only the
    observation sites may be sampled; the initiation integral stays native.
    Memory is linear in the source and observation counts, without X-by-T
    copies of an unchanged firing field.
    """
    dt = np.diff(time_grid)
    timing = np.zeros(len(target_x))
    previous_survival = np.ones(len(target_x))
    travel = np.r_[0., np.cumsum(.5 * (speed[:-1] + speed[1:]) * dt)]
    midpoint = .5 * (travel[:-1] + travel[1:])
    for index in range(1, len(time_grid)):
        check_cancelled()
        volume = np.zeros(len(target_x))
        for interval in range(index):
            if interval % 32 == 0:
                check_cancelled()
                report_measured_work((index * (index - 1) + 2 * interval) / (len(time_grid) * (len(time_grid) - 1)))
            radius = travel[index] - midpoint[interval]
            volume += dt[interval] * _integrate_cdf_between(
                source_cdf, source_x, target_x - radius, target_x + radius)
        survival = np.clip(1. + np.expm1(-volume), 0., 1.)
        timing += .5 * dt[index - 1] * (previous_survival + survival)
        previous_survival = survival
    return timing, previous_survival


def _replicated_fraction_general_speed(x, time_grid, initiation_rate_xt, fork_speed_xt):
    I_mid = 0.5 * (initiation_rate_xt[:-1] + initiation_rate_xt[1:])
    cdf = _cumtrapz_rows(I_mid, x)
    A = np.zeros_like(initiation_rate_xt, dtype=float)

    def velocity_at(pos, tau):
        if tau <= time_grid[0]:
            row = fork_speed_xt[0]
        elif tau >= time_grid[-1]:
            row = fork_speed_xt[-1]
        else:
            k = np.searchsorted(time_grid, tau) - 1
            w = (tau - time_grid[k]) / (time_grid[k + 1] - time_grid[k])
            row = (1.0 - w) * fork_speed_xt[k] + w * fork_speed_xt[k + 1]
        return np.interp(pos, x, row, left=0.0, right=0.0)

    def step(pos, tau, h, sign):
        k1 = sign * velocity_at(pos, tau)
        mid = np.clip(pos + 0.5 * h * k1, x[0], x[-1])
        k2 = sign * velocity_at(mid, tau + 0.5 * h)
        return np.clip(pos + h * k2, x[0], x[-1])

    for n in range(1, time_grid.size):
        check_cancelled()
        left = x.copy()
        right = x.copy()
        total = np.zeros(x.size, dtype=float)
        for k in range(n - 1, -1, -1):
            if k % 32 == 0:
                check_cancelled()
                report_measured_work((n * (n - 1) + 2 * (n - 1 - k)) / (time_grid.size * (time_grid.size - 1)))
            dt = time_grid[k + 1] - time_grid[k]
            tau_hi = time_grid[k + 1]
            left_mid = step(left, tau_hi, -0.5 * dt, sign=1.0)
            right_mid = step(right, tau_hi, -0.5 * dt, sign=-1.0)
            total += dt * _integrate_cdf_between(cdf[k], x, left_mid, right_mid)
            left = step(left, tau_hi, -dt, sign=1.0)
            right = step(right, tau_hi, -dt, sign=-1.0)
        A[n] = total
    return A


@initial_prediction
def map_replicated_fraction_xt(
    initiation_rate,
    fork_speed=1.4,
    resolution=1.0,
    resolution_x=None,
    resolution_time=5.0,
    resolution_t=None,
    time_grid=None,
    max_time=None,
    max_rep_time=None,
    n_bins=None,
    genome_length=None,
    interval_kb=None,
    perQ=False,
    neighbourhood_range=2000.0,
    backend="auto",
):
    resolution = _normalise_resolution_x(resolution, resolution_x=resolution_x)
    if resolution_t is not None:
        resolution_time = resolution_t
    if max_rep_time is not None and max_time is None:
        max_time = max_rep_time
    radius = float(neighbourhood_range)
    if np.isnan(radius) or radius <= 0:
        raise ValueError("Neighbourhood range must be positive.")

    n_bins = _resolve_n_bins_from_fields(
        initiation_rate,
        fork_speed,
        n_bins=n_bins,
        resolution_x=resolution,
        genome_length=genome_length,
        interval_kb=interval_kb,
    )
    if n_bins is None:
        raise ValueError("Cannot infer genomic length. Provide an x-dependent field, n_bins, genome_length, or interval_kb.")

    start = float(interval_kb[0]) if interval_kb is not None else 0.0
    x = start + np.arange(int(n_bins), dtype=float) * resolution
    t = _fraction_time_axis(
        (initiation_rate, fork_speed),
        int(n_bins),
        resolution_time=resolution_time,
        time_grid=time_grid,
        max_time=max_time,
    )

    from ._forward_fraction import (
        DENSE_FRACTION_VALUES, _fraction_inplace, _forward_transport, mapped_fraction,
    )
    from ._resources import hosted
    if not hosted() and backend != "legacy" and int(n_bins) * t.size > DENSE_FRACTION_VALUES:
        if t[0] < 0:
            raise ValueError("Replication time grids cannot start before zero.")
        return mapped_fraction(initiation_rate, fork_speed, int(n_bins), t,
                               resolution, resolution_time, bool(perQ), radius, backend)

    if (perQ or int(n_bins) == 1) and _spatial_length(initiation_rate) is None and _spatial_length(fork_speed) is None:
        # Homogeneous circles have one survival curve. Avoid repeating the
        # same cone computation (and kinetic-field allocations) at every bin.
        if t[0] < 0:
            raise ValueError("Replication time grids cannot start before zero.")
        rates = _expand_space_time_field(initiation_rate, t.size, 1, t, resolution_time, "initiation_rate")[:, 0]
        speeds = _expand_space_time_field(fork_speed, t.size, 1, t, resolution_time, "fork_speed", positive=True)[:, 0]
        length = min(int(n_bins) * resolution, 2.0 * radius)
        if np.asarray(initiation_rate).size == 1 and np.asarray(fork_speed).size == 1:
            volume = rates[0] * np.where(
                2 * speeds[0] * t <= length, speeds[0] * t**2,
                length * t - length**2 / (4 * speeds[0]),
            )
        else:
            leading = t[0] > 0
            integration_t = np.insert(t, 0, 0.0) if leading else t
            rates = np.insert(rates, 0, rates[0]) if leading else rates
            speeds = np.insert(speeds, 0, speeds[0]) if leading else speeds
            from ._hazard_uniform import UniformKineticsHazard
            operator = UniformKineticsHazard(speeds[:, None], integration_t, resolution,
                                             True, radius, length=int(n_bins)*resolution)
            volume = operator.forward(rates[:, None])[:, 0]
            if leading:
                volume = volume[1:]
        fraction = -np.expm1(-np.maximum(volume, 0.0))
        return np.broadcast_to(fraction, (int(n_bins), t.size)).copy()

    if (backend == "auto" and _field_time_length(fork_speed, int(n_bins)) is None
            and _field_time_length(initiation_rate, int(n_bins)) is None):
        from ._kinetic_static_fit import FixedSpatialHazard

        if t[0] < 0:
            raise ValueError("Replication time grids cannot start before zero.")
        leading = t[0] > 0
        clock = np.insert(t, 0, 0.0) if leading else t
        stationary = np.broadcast_to(np.asarray(initiation_rate, dtype=float).reshape(-1), (int(n_bins),))
        stationary_speed = np.broadcast_to(np.asarray(fork_speed, dtype=float).reshape(-1), (int(n_bins),))
        operator = FixedSpatialHazard(stationary_speed, clock, resolution, bool(perQ), radius)
        volume = operator.forward(stationary)
        return _fraction_inplace(volume[int(leading):]).T

    I = _compact_space_time_field(initiation_rate, t.size, int(n_bins), t, resolution_time, "initiation_rate")
    v = _compact_space_time_field(fork_speed, t.size, int(n_bins), t, resolution_time, "fork_speed", positive=True)

    if t[0] < 0:
        raise ValueError("Replication time grids cannot start before zero.")
    leading = t[0] > 0
    if leading:
        t = np.insert(t, 0, 0.)
        I = np.vstack((I[:1], I))
        v = np.vstack((v[:1], v))

    if backend != "legacy":
        from ._hazard import HazardOperator
        from ._hazard_fft import ConstantSpeedConvolution
        from ._hazard_uniform import UniformKineticsHazard
        from ._kinetic_ir_t import TemporalStationary

        args = (v, t, resolution, bool(perQ), radius)
        if backend == "auto" and t.size > 1 and np.all(I == I[:, :1]) and np.all(v == v[:, :1]):
            operator = UniformKineticsHazard(*args, compress=True)
            volumes = operator.forward(I)[int(leading):]
            return _fraction_inplace(volumes)[:, operator.groups].T
        elif (backend == "auto" and TemporalStationary.applicable(v, t)
              and np.all(I == I[:1]) and np.all(v == v[:, :1])):
            operator = TemporalStationary(*args, differentiate_speed=False)
        elif backend == "auto" and ConstantSpeedConvolution.applicable(v, t):
            operator = ConstantSpeedConvolution(*args)
        elif backend == "auto":
            operator = _forward_transport(args)
        else:
            operator = HazardOperator(v, t, resolution=resolution, periodic=bool(perQ), radius=radius, backend=backend)
        return _fraction_inplace(operator.forward(I)[int(leading):]).T

    v_raw = np.asarray(fork_speed, dtype=float)
    if perQ:
        from .lightcone import ReplicationCone
        cone = ReplicationCone(v, t, resolution, periodic=True)
        interval_rates = 0.5 * (I[:-1] + I[1:]) * np.diff(t)[:, None]
        A = cone.apply(interval_rates)
    elif (_field_time_length(initiation_rate, int(n_bins)) is None
          and _field_time_length(fork_speed, int(n_bins)) is None):
        A = _replicated_fraction_static_kinetics(x, t, I[0], v[0])
    elif (t.size > 1 and np.allclose(np.diff(t), t[1] - t[0], rtol=1e-12, atol=1e-12)
          and np.all(v == v[0, 0])
          and np.array_equal(I, np.broadcast_to(I[:1], I.shape))):
        # A stationary field on a uniform clock has the same midpoint cones
        # at successive ages. Accumulate each age once instead of O(T^2).
        cdf = _cumtrapz_1d(I[0], x)
        A = np.zeros_like(I)
        for index in range(1, t.size):
            check_cancelled()
            report_measured_work(index / t.size)
            radius = v[0, 0] * (index - .5) * (t[1] - t[0])
            A[index] = A[index - 1] + (t[1] - t[0]) * _integrate_cdf_between(cdf, x, x - radius, x + radius)
    elif v_raw.size == 1:
        speed = float(v_raw.reshape(-1)[0])
        if _field_time_length(initiation_rate, int(n_bins)) is None:
            A = _replicated_fraction_constant_speed_static_I(x, t, I[0], speed)
        else:
            A = _replicated_fraction_constant_speed(x, t, I, speed)
    elif v_raw.ndim == 2 and v_raw.shape[0] == 1 and v_raw.shape[1] > 1:
        A = _replicated_fraction_time_speed(x, t, I, v[:, 0])
    else:
        A = _replicated_fraction_general_speed(x, t, I, v)

    if leading:
        A = A[1:]
    return -np.expm1(-np.maximum(A, 0.0)).T


def map_replicated_fraction(*args, **kwargs):
    """Return the replicated-fraction field f(position, time)."""
    return map_replicated_fraction_xt(*args, **kwargs)


def map_mean_replicated_fraction(*args, **kwargs):
    """Return the explicitly spatially averaged fraction over time."""
    return np.nanmean(map_replicated_fraction_xt(*args, **kwargs), axis=0)


@initial_prediction
def map_fork_densities_xt(
    initiation_rate,
    fork_speed=1.4,
    resolution=1.0,
    resolution_x=None,
    resolution_time=5.0,
    resolution_t=None,
    time_grid=None,
    max_time=None,
    max_rep_time=None,
    n_bins=None,
    genome_length=None,
    interval_kb=None,
    perQ=False,
    cfl=0.8,
):
    """Map initiation and fork speed to mean-field directional fork densities.

    ``initiation_rate`` and ``fork_speed`` may each be scalar, x-dependent,
    t-dependent, or space-time dependent. Fork speed is currently interpreted
    symmetrically, so the same field is used for right- and left-moving forks.
    """
    resolution = _normalise_resolution_x(resolution, resolution_x=resolution_x)
    if resolution_t is not None:
        resolution_time = resolution_t
    if max_rep_time is not None and max_time is None:
        max_time = max_rep_time

    cfl = float(cfl)
    if not np.isfinite(cfl) or not 0 < cfl <= 1:
        raise ValueError("cfl must be finite and satisfy 0 < cfl <= 1.")

    n_bins = _resolve_n_bins_from_fields(
        initiation_rate,
        fork_speed,
        n_bins=n_bins,
        resolution_x=resolution,
        genome_length=genome_length,
        interval_kb=interval_kb,
    )
    if n_bins is None:
        raise ValueError(
            "Cannot infer genomic length. Provide an x-dependent field, "
            "n_bins, genome_length, or interval_kb."
        )

    n_bins = int(n_bins)
    t = _fraction_time_axis(
        (initiation_rate, fork_speed),
        n_bins,
        resolution_time=resolution_time,
        time_grid=time_grid,
        max_time=max_time,
    )
    I = _expand_space_time_field(
        initiation_rate,
        t.size,
        n_bins,
        t,
        resolution_time,
        "initiation_rate",
    )
    v = _expand_space_time_field(
        fork_speed,
        t.size,
        n_bins,
        t,
        resolution_time,
        "fork_speed",
        positive=True,
    )

    replicated = np.zeros(n_bins, dtype=float)
    right = np.zeros(n_bins, dtype=float)
    left = np.zeros(n_bins, dtype=float)
    replicated_xt = np.zeros((t.size, n_bins), dtype=float)
    right_xt = np.zeros_like(replicated_xt)
    left_xt = np.zeros_like(replicated_xt)

    for time_index in range(1, t.size):
        interval = float(t[time_index] - t[time_index - 1])
        max_speed = float(np.max(v[time_index - 1:time_index + 1]))
        n_substeps = max(1, int(np.ceil(max_speed * interval / (cfl * resolution))))
        dt = interval / n_substeps

        for substep in range(n_substeps):
            if substep % 32 == 0:
                check_cancelled()
                report_measured_work((time_index - 1 + substep / n_substeps) / (t.size - 1))
            weight = (substep + 0.5) / n_substeps
            initiation = (
                (1.0 - weight) * I[time_index - 1]
                + weight * I[time_index]
            )
            speed = (
                (1.0 - weight) * v[time_index - 1]
                + weight * v[time_index]
            )

            right_flux = speed * right
            left_flux = -speed * left
            if perQ:
                right_in = np.roll(right_flux, 1)
                left_out = np.roll(left_flux, -1)
            else:
                right_in = np.empty_like(right_flux)
                right_in[0] = 0.0
                right_in[1:] = right_flux[:-1]
                left_out = np.empty_like(left_flux)
                left_out[:-1] = left_flux[1:]
                left_out[-1] = 0.0

            right_transport = right - dt * (right_flux - right_in) / resolution
            left_transport = left - dt * (left_out - left_flux) / resolution
            right_transport = np.maximum(right_transport, 0.0)
            left_transport = np.maximum(left_transport, 0.0)

            unreplicated = np.maximum(1.0 - replicated, 0.0)
            source = initiation * unreplicated
            denominator = np.maximum(unreplicated, 1e-12)
            sink = 2.0 * speed * right_transport * left_transport / denominator
            max_sink = source + np.minimum(right_transport, left_transport) / dt
            sink = np.minimum(sink, max_sink)

            right_new = np.maximum(right_transport + dt * (source - sink), 0.0)
            left_new = np.maximum(left_transport + dt * (source - sink), 0.0)
            replication_rate = speed * (
                0.5 * (right_transport + right_new)
                + 0.5 * (left_transport + left_new)
            )
            replicated += np.minimum(dt * replication_rate, unreplicated)
            replicated = np.clip(replicated, 0.0, 1.0)
            right = right_new
            left = left_new

            completed = replicated >= 1.0 - 1e-12
            right[completed] = 0.0
            left[completed] = 0.0

        replicated_xt[time_index] = replicated
        right_xt[time_index] = right
        left_xt[time_index] = left

    return {
        "replicated_fraction_xt": replicated_xt.T,
        "right_fork_density_xt": right_xt.T,
        "left_fork_density_xt": left_xt.T,
        "fork_density_xt": (right_xt + left_xt).T,
    }


def map_fork_densities_directionality(
    right_fork_density,
    left_fork_density,
    resolution_time=5.0,
    time_grid=None,
):
    right = np.asarray(right_fork_density, dtype=float)
    left = np.asarray(left_fork_density, dtype=float)
    if right.shape != left.shape:
        raise ValueError(
            "right_fork_density and left_fork_density must have the same shape."
        )

    if right.ndim == 1:
        right_integral = right
        left_integral = left
    elif right.ndim == 2:
        if right.shape[1] == 1:
            right_integral = right[:, 0]
            left_integral = left[:, 0]
        elif time_grid is None:
            integrator = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
            right_integral = integrator(right, dx=float(resolution_time), axis=1)
            left_integral = integrator(left, dx=float(resolution_time), axis=1)
        else:
            t = np.asarray(time_grid, dtype=float)
            if t.ndim != 1 or t.size != right.shape[1]:
                raise ValueError(
                    "time_grid must be one-dimensional and match the fork-density time axis."
                )
            integrator = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
            right_integral = integrator(right, x=t, axis=1)
            left_integral = integrator(left, x=t, axis=1)
    else:
        raise ValueError(
            "fork-density fields must be 1D spatial profiles or 2D space-time fields."
        )

    denominator = right_integral + left_integral
    return np.divide(
        right_integral - left_integral,
        denominator,
        out=np.zeros_like(denominator, dtype=float),
        where=denominator > 0,
    )


def _integrate_time_field(field_xt, resolution_time=5.0, time_grid=None, name="field"):
    field = np.asarray(field_xt, dtype=float)
    if field.ndim != 2:
        raise ValueError(f"{name} must be a position-by-time matrix.")

    if field.shape[1] == 1:
        return field[:, 0]

    integrator = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    if time_grid is None:
        return integrator(field, dx=float(resolution_time), axis=1)

    t = np.asarray(time_grid, dtype=float)
    if t.ndim != 1 or t.size != field.shape[1]:
        raise ValueError(f"time_grid must match the time axis of {name}.")
    return integrator(field, x=t, axis=1)


def map_initiation_events_xt(
    initiation_rate,
    replicated_fraction_xt,
    resolution_time=5.0,
    time_grid=None,
):
    """Realised initiation rate density I(x,t)[1-f(x,t)], in events/(kb min)."""
    replicated = np.asarray(replicated_fraction_xt, dtype=float)
    if replicated.ndim != 2:
        raise ValueError("replicated_fraction_xt must be a position-by-time matrix.")

    if time_grid is None:
        time_grid = np.arange(replicated.shape[1], dtype=float) * float(resolution_time)
    else:
        time_grid = np.asarray(time_grid, dtype=float)
        if time_grid.ndim != 1 or time_grid.size != replicated.shape[1]:
            raise ValueError("time_grid must match the time axis of replicated_fraction_xt.")

    initiation = _expand_space_time_field(
        initiation_rate,
        replicated.shape[1],
        replicated.shape[0],
        time_grid,
        resolution_time,
        "initiation_rate",
        positive=False,
    )
    unreplicated = np.clip(1.0 - replicated, 0.0, 1.0)
    return initiation.T * unreplicated


def map_initiation_events(
    initiation_rate,
    replicated_fraction_xt,
    resolution_time=5.0,
    time_grid=None,
):
    events_xt = map_initiation_events_xt(
        initiation_rate,
        replicated_fraction_xt,
        resolution_time=resolution_time,
        time_grid=time_grid,
    )
    return map_initiation_events_profile(
        events_xt,
        resolution_time=resolution_time,
        time_grid=time_grid,
    )


def map_initiation_events_profile(
    initiation_events_xt,
    resolution_time=5.0,
    time_grid=None,
):
    return _integrate_time_field(
        initiation_events_xt,
        resolution_time=resolution_time,
        time_grid=time_grid,
        name="initiation_events_xt",
    )


def _spatial_axis(n_positions, resolution=1.0, x_array=None):
    if x_array is None:
        return np.arange(int(n_positions), dtype=float) * float(resolution)
    x = np.asarray(x_array, dtype=float)
    if x.ndim != 1 or x.size != int(n_positions):
        raise ValueError("x_array must be one-dimensional and match the spatial axis.")
    if np.any(~np.isfinite(x)) or (x.size > 1 and np.any(np.diff(x) <= 0)):
        raise ValueError("x_array must contain finite, strictly increasing positions.")
    return x


def _integrate_spatial_profile(profile, resolution=1.0, x_array=None):
    profile = np.asarray(profile, dtype=float)
    if profile.ndim != 1:
        raise ValueError("profile must be one-dimensional.")
    if profile.size == 1:
        return float(profile[0]) * float(resolution)
    if x_array is None:
        x = np.arange(profile.size, dtype=float) * float(resolution)
    else:
        x = np.asarray(x_array, dtype=float)
        if x.ndim != 1 or x.size != profile.size:
            raise ValueError("x_array must be one-dimensional and match the spatial axis.")
        if np.any(~np.isfinite(x)) or np.any(np.diff(x) <= 0):
            raise ValueError("x_array must contain finite, strictly increasing positions.")
    integrator = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(integrator(profile, x=x))


def _integrate_space_time_density(
    density_xt,
    resolution=1.0,
    x_array=None,
    resolution_time=5.0,
    time_grid=None,
    name="density_xt",
):
    profile = _integrate_time_field(
        density_xt,
        resolution_time=resolution_time,
        time_grid=time_grid,
        name=name,
    )
    return _integrate_spatial_profile(
        profile,
        resolution=resolution,
        x_array=x_array,
    )


def map_probability_density_xt(
    event_density_xt,
    resolution=1.0,
    x_array=None,
    resolution_time=5.0,
    time_grid=None,
    name="event_density_xt",
):
    density = np.asarray(event_density_xt, dtype=float)
    if density.ndim != 2:
        raise ValueError(f"{name} must be a position-by-time matrix.")
    if np.any(~np.isfinite(density)) or np.any(density < 0):
        raise ValueError(f"{name} must contain finite values >= 0.")

    total = _integrate_space_time_density(
        density,
        resolution=resolution,
        x_array=x_array,
        resolution_time=resolution_time,
        time_grid=time_grid,
        name=name,
    )
    if not np.isfinite(total) or total <= 0:
        raise ValueError(f"{name} must have a positive space-time integral.")
    return density / total


def map_probability_density_profile(
    probability_density_xt,
    resolution_time=5.0,
    time_grid=None,
):
    return _integrate_time_field(
        probability_density_xt,
        resolution_time=resolution_time,
        time_grid=time_grid,
        name="probability_density_xt",
    )


def _normalise_regions(regions, region_names=None):
    if regions is None:
        raise ValueError("regions must be supplied as a pair, list of pairs, or dict.")

    names = region_names
    if isinstance(regions, dict):
        names = list(regions.keys())
        values = list(regions.values())
    else:
        values = regions

    arr = np.asarray(values, dtype=float)
    if arr.ndim == 1:
        if arr.size != 2:
            raise ValueError("A single region must be a (start, end) pair.")
        arr = arr.reshape(1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("regions must contain (start, end) pairs.")
    if np.any(~np.isfinite(arr)):
        raise ValueError("regions must contain finite coordinates.")

    arr = np.sort(arr, axis=1)
    if np.any(arr[:, 1] <= arr[:, 0]):
        raise ValueError("Each region must have positive width.")

    if names is None:
        names = [f"region_{i + 1}" for i in range(arr.shape[0])]
    if len(names) != arr.shape[0]:
        raise ValueError("region_names must match the number of regions.")
    return arr, np.asarray(names, dtype=object)


def _integrate_profile_regions(profile, x, regions):
    values = np.zeros(regions.shape[0], dtype=float)
    for i, (left, right) in enumerate(regions):
        left = max(float(left), float(x[0]))
        right = min(float(right), float(x[-1]))
        if right <= left:
            continue
        internal = x[(x > left) & (x < right)]
        xi = np.concatenate(([left], internal, [right]))
        yi = np.interp(xi, x, profile)
        values[i] = np.trapezoid(yi, x=xi) if hasattr(np, "trapezoid") else np.trapz(yi, x=xi)
    return values


def map_origin_efficiency(
    initiation_events,
    regions,
    resolution=1.0,
    x_array=None,
    region_names=None,
    resolution_time=5.0,
    time_grid=None,
):
    events = np.asarray(initiation_events, dtype=float)
    if events.ndim == 2:
        profile = map_initiation_events_profile(
            events,
            resolution_time=resolution_time,
            time_grid=time_grid,
        )
    elif events.ndim == 1:
        profile = events
    else:
        raise ValueError("initiation_events must be a spatial profile or space-time field.")

    x = _spatial_axis(profile.size, resolution=resolution, x_array=x_array)
    regions, names = _normalise_regions(regions, region_names=region_names)
    expected_events = _integrate_profile_regions(profile, x, regions)
    return {
        "names": names,
        "regions": regions,
        "expected_events": expected_events,
        "efficiency": expected_events,
    }


def map_coalescence_events_xt(
    fork_speed,
    replicated_fraction_xt,
    right_fork_density_xt,
    left_fork_density_xt,
    resolution_time=5.0,
    time_grid=None,
    unreplicated_floor=1e-12,
):
    """Coalescence rate density 2 v rho_+ rho_- / (1-f), in events/(kb min)."""
    replicated = np.asarray(replicated_fraction_xt, dtype=float)
    right = np.asarray(right_fork_density_xt, dtype=float)
    left = np.asarray(left_fork_density_xt, dtype=float)
    if replicated.ndim != 2:
        raise ValueError("replicated_fraction_xt must be a position-by-time matrix.")
    if right.shape != replicated.shape or left.shape != replicated.shape:
        raise ValueError("fork-density fields must match replicated_fraction_xt.")
    if (not np.isfinite(unreplicated_floor) or not 0 <= unreplicated_floor < 1):
        raise ValueError("Unreplicated floor must be finite and between zero and one.")

    if time_grid is None:
        time_grid = np.arange(replicated.shape[1], dtype=float) * float(resolution_time)
    else:
        time_grid = np.asarray(time_grid, dtype=float)
        if time_grid.ndim != 1 or time_grid.size != replicated.shape[1]:
            raise ValueError("time_grid must match the time axis of replicated_fraction_xt.")

    speed = _expand_space_time_field(
        fork_speed,
        replicated.shape[1],
        replicated.shape[0],
        time_grid,
        resolution_time,
        "fork_speed",
        positive=True,
    )
    unreplicated = np.clip(1.0 - replicated, 0.0, 1.0)
    numerator = 2.0 * speed.T * np.maximum(right, 0.0) * np.maximum(left, 0.0)
    return np.divide(
        numerator,
        unreplicated,
        out=np.zeros_like(numerator, dtype=float),
        where=unreplicated > float(unreplicated_floor),
    )


def map_coalescence_events_profile(
    coalescence_events_xt,
    resolution_time=5.0,
    time_grid=None,
):
    return _integrate_time_field(
        coalescence_events_xt,
        resolution_time=resolution_time,
        time_grid=time_grid,
        name="coalescence_events_xt",
    )


def bwmap(chrom, cell_line='Rat', bin_size=10_000,
          bins=("S1", "S2", "S3", "S4"),
          min_total=1e-9, fill_nans=True):

    from scipy.optimize import curve_fit
    try:
        import pybigtools
    except ImportError as exc:
        raise ImportError("bwmap requires optional dependency 'pybigtools'.") from exc

    x = np.arange(1, len(bins) + 1, dtype=float)
    bws = [pybigtools.open(f"data/repli-seq/RepliSeq_{cell_line}_{b}.bw", "r") for b in bins]

    chroms = bws[0].chroms()
    c = str(chrom)
    if c not in chroms:
        c = f"chr{c}" if (not c.startswith("chr") and f"chr{c}" in chroms) else (c[3:] if c.startswith("chr") and c[3:] in chroms else None)
    if c is None:
        raise KeyError(f"Chromosome {chrom!r} not in bigWig.")

    L = int(chroms[c])
    n = (L + bin_size - 1) // bin_size

    frac = np.vstack([
        np.asarray(bw.values(c, 0, L, bins=n, summary="mean", missing=np.nan), float)
        for bw in bws
    ])
    for bw in bws: bw.close()

    rt = np.full(n, np.nan, float)
    for j in range(n):
        s = frac[:, j]
        if np.any(~np.isfinite(s)): 
            continue
        tot = s.sum()
        if tot < min_total:
            continue
        cum = np.cumsum(s / tot)
        try:
            (k, x0), _ = curve_fit(logistic, x, cum,
                                   p0=(1.0, (len(bins)+1)/2),
                                   maxfev=500)
            rt[j] = x0
        except Exception:
            pass

    return interp_nans(rt) if fill_nans else rt

def _map_firing_timing_legacy_linear(
    initiation_rate, *, fork_speed, resolution, neighbourhood_range,
):
    """Original constant-speed linear timing kernel (published 187e89d).

    Spatial firing inversion uses this historical calculation. Its caller
    supplies validated, non-negative per-bin rates and a positive scalar speed.
    The public forward mapper keeps its zero-rate and circular corrections.
    """
    rates = np.asarray(initiation_rate, dtype=float)
    speed_per_bin = float(fork_speed) / float(resolution)
    radius = max(1, int(neighbourhood_range / resolution))
    timing = np.zeros_like(rates)
    last_raw = np.zeros_like(rates)
    last_exp = np.ones_like(rates)
    neighbourhood_rates = rates.copy()
    for distance in range(radius + 1):
        if distance % 32 == 0:
            check_cancelled()
            report_measured_work(distance / (radius + 1))
        if distance:
            fast_shift_add(neighbourhood_rates, rates, distance, perQ=False)
            fast_shift_add(neighbourhood_rates, rates, -distance, perQ=False)
        exponent = last_raw + neighbourhood_rates / speed_per_bin
        survival = np.exp(-exponent)
        increment = (last_exp - survival) / np.clip(neighbourhood_rates, 1e-80, None)
        increment[neighbourhood_rates == 0] = last_exp[neighbourhood_rates == 0] / speed_per_bin
        timing += increment
        last_raw, last_exp = exponent, survival
    report_measured_work(1.)
    return timing


def _constant_firing_timing(rate, speed_per_bin, n, radius, perQ):
    """Evaluate homogeneous timing once per distinct boundary distance.

    Interior bins and mirrored endpoints have identical origin-arrival sums.
    This keeps the original discrete survival integral and its finite horizon,
    while avoiding a chromosome-sized calculation at every integration step.
    """
    last_distance = min(radius, n // 2 if perQ else n - 1)
    positions = np.arange(1 if perQ else min(last_distance, n // 2) + 1)
    timing = np.zeros(positions.size)
    exponent = np.zeros_like(timing)
    survival = np.ones_like(timing)
    active_rates = np.full_like(timing, rate)

    def expand():
        if perQ:
            return np.full(n, timing[0])
        result = np.full(n, timing[-1])
        edges = min(timing.size, n // 2)
        if edges:
            result[:edges] = timing[:edges]
            result[-edges:] = timing[:edges][::-1]
        return result

    for distance in range(last_distance + 1):
        if distance % 32 == 0:
            check_cancelled()
            report_measured_work(distance / (last_distance + 1))
        if distance:
            if perQ:
                active_rates += rate
                if 2 * distance != n:
                    active_rates += rate
            else:
                active_rates[positions >= distance] += rate
                active_rates[positions < n - distance] += rate
        if perQ and distance == n // 2:
            timing += survival / active_rates if rate > 0 else np.inf
            return expand()
        increment = survival * (-np.expm1(-active_rates / speed_per_bin))
        np.divide(increment, active_rates, out=increment, where=active_rates > 0)
        increment[active_rates <= 0] = survival[active_rates <= 0] / speed_per_bin
        timing += increment
        exponent += active_rates / speed_per_bin
        survival = np.exp(-exponent)
        if not np.any(survival):
            return expand()
    if not perQ and radius > last_distance:
        duration = (radius - last_distance) / speed_per_bin
        increment = survival * (-np.expm1(-active_rates * duration))
        np.divide(increment, active_rates, out=increment, where=active_rates > 0)
        increment[active_rates <= 0] = survival[active_rates <= 0] * duration
        timing += increment
    return expand()


@initial_prediction
def map_firing_timing(
    initiation_rate,
    fork_speed=1.4,
    resolution=1,
    resolution_x=None,
    neighbourhood_range=2000,
    perQ=False,
    n_bins=None,
    genome_length=None,
    interval_kb=None,
):
    """Map initiation rate to replication timing.

    ``initiation_rate`` may be a spatial profile ``I(x)`` or a scalar ``I0``.
    Scalar inputs are expanded using the length inferred from any spatial input,
    or from ``n_bins``, ``genome_length`` or ``interval_kb``. ``fork_speed`` may
    be a scalar ``v0`` or a spatial effective speed profile ``v(x)`` with the
    same length as the firing profile.
    """
    resolution = _normalise_resolution_x(resolution, resolution_x=resolution_x)
    n_bins = _resolve_n_bins_from_fields(
        initiation_rate,
        fork_speed,
        n_bins=n_bins,
        resolution_x=resolution,
        genome_length=genome_length,
        interval_kb=interval_kb,
    )

    x = np.asarray(initiation_rate, dtype=float)
    constant_firing = x.size == 1
    if x.size == 1:
        if n_bins is None:
            raise ValueError(
                "Cannot infer the number of genomic bins from scalar inputs. "
                "Provide a spatial initiation_rate/fork_speed profile, or pass "
                "n_bins, genome_length, or interval_kb."
            )
        value = float(x.reshape(-1)[0])
        x = np.full(n_bins, value, dtype=float)
    elif x.ndim == 1:
        x = x.astype(float, copy=False)
        if n_bins is not None and int(n_bins) != x.size:
            raise ValueError("n_bins must match the length of initiation_rate.")
    elif x.ndim == 2 and x.shape[1] == 1:
        x = x.reshape(-1).astype(float, copy=False)
        if n_bins is not None and int(n_bins) != x.size:
            raise ValueError("n_bins must match the length of initiation_rate.")
    else:
        raise ValueError("initiation_rate must be scalar, (n,), or (n,1) for this deterministic map.")

    if np.any(~np.isfinite(x)) or np.any(x < 0):
        raise ValueError("initiation_rate must contain finite values >= 0.")

    n = x.size
    fork_speed_arr = np.asarray(fork_speed, dtype=float)
    if fork_speed_arr.size == 1:
        fork_speed = float(fork_speed_arr.reshape(-1)[0])
        if not np.isfinite(fork_speed) or fork_speed <= 0:
            raise ValueError("fork_speed must be a finite positive scalar.")
        fork_speed_per_bin = fork_speed / resolution
    elif fork_speed_arr.ndim == 1:
        if fork_speed_arr.size != n:
            raise ValueError("fork_speed must match the length of initiation_rate.")
        if np.any(~np.isfinite(fork_speed_arr)) or np.any(fork_speed_arr <= 0):
            raise ValueError("fork_speed must contain finite positive values.")
        fork_speed_per_bin = fork_speed_arr.astype(float, copy=False) / resolution
    elif fork_speed_arr.ndim == 2 and fork_speed_arr.shape[1] == 1:
        fork_speed_arr = fork_speed_arr.reshape(-1).astype(float, copy=False)
        if fork_speed_arr.size != n:
            raise ValueError("fork_speed must match the length of initiation_rate.")
        if np.any(~np.isfinite(fork_speed_arr)) or np.any(fork_speed_arr <= 0):
            raise ValueError("fork_speed must contain finite positive values.")
        fork_speed_per_bin = fork_speed_arr / resolution
    else:
        raise ValueError("fork_speed must be scalar, (n,), or (n,1) for this deterministic map.")

    # Requested neighbourhood radius in bins
    L_req = max(1, int(neighbourhood_range / resolution))
    if constant_firing and np.ndim(fork_speed_per_bin) == 0:
        return _constant_firing_timing(float(x[0]), fork_speed_per_bin, n, L_req, perQ)

    # Each origin enters a periodic neighbourhood once. Even circles have
    # one antipodal bin, not two. Once the whole circle is reachable the
    # remaining waiting-time survival has an exact exponential tail.
    if perQ:
        R = n // 2
        L = min(L_req, R)
    else:
        L = min(L_req, max(0, n - 1))

    y = np.zeros_like(x)
    last_raw = np.zeros_like(x)
    last_exp = np.ones_like(x)
    unitary = x.copy()

    for k in range(L + 1):
        if k % 32 == 0:
            check_cancelled()
            report_measured_work(k / (L + 1))
        if k:
            fast_shift_add(unitary, x,  k, perQ=perQ)
            if not perQ or 2 * k != n:
                fast_shift_add(unitary, x, -k, perQ=perQ)

        if perQ and k == R:
            np.divide(last_exp, unitary, out=last_exp, where=unitary > 0)
            last_exp[unitary <= 0] = np.inf
            return y + last_exp

        exp2_raw = last_raw + unitary / fork_speed_per_bin
        exp2 = np.exp(-exp2_raw)
        increment = last_exp * (-np.expm1(-unitary / fork_speed_per_bin))
        np.divide(increment, unitary, out=increment, where=unitary > 0)
        increment[unitary <= 0] = (last_exp / fork_speed_per_bin)[unitary <= 0]
        y += increment
        last_raw, last_exp = exp2_raw, exp2
        if not np.any(last_exp):
            # Every later contribution is exactly zero in floating point;
            # no tolerance or approximation is introduced by stopping here.
            return y

    if not perQ and L_req > L:
        # No more origins enter after n - 1. Collapse all remaining identical
        # intervals while preserving the requested finite integration horizon.
        duration = (L_req - L) / fork_speed_per_bin
        increment = last_exp * (-np.expm1(-unitary * duration))
        np.divide(increment, unitary, out=increment, where=unitary > 0)
        increment[unitary <= 0] = np.broadcast_to(last_exp * duration, x.shape)[unitary <= 0]
        y += increment

    return y

@initial_prediction
def map_timing_directionality(
    timing,
    fork_speed=1.4,
    resolution=1.0,
    resolution_x=None,
    T0=None,
    smoothw=None,
    perQ=False,
):
    resolution = _normalise_resolution_x(resolution, resolution_x=resolution_x)
    T = np.asarray(timing, dtype=float)
    if T0 is None:
        T0 = T[0] if T.size else 0.0
    edge_speed = _edge_fork_speed(fork_speed, T.size, perQ=perQ)

    dT_per_bin = np.empty_like(T)

    if perQ:
        # Periodic finite difference: wrap last to first.
        dT_per_bin[:] = T - np.roll(T, 1)
    else:
        # Non-periodic behaviour, anchored by T0 at the first bin.
        dT_per_bin[0] = T[0] - T0
        dT_per_bin[1:] = np.diff(T)

    # RFD = v_edge * dT/dx with dx = resolution.
    rfd = (edge_speed / resolution) * dT_per_bin

    # optional smoothing of RFD
    rfd = smoothf(rfd, smoothw, perQ=perQ)

    # enforce biological bounds
    rfd = np.clip(rfd, -1.0, 1.0)

    return rfd


@initial_prediction
def map_timing_directionality_fork_speed(
    timing,
    fork_directionality,
    resolution=1.0,
    resolution_x=None,
    T0=None,
    smoothw=None,
    perQ=False,
    target_form="space",
    speed_bounds=None,
    speed_regularization=4.0,
    maxiter=30,
    adaptive_fitting=True,
    reference_speed=None,
    paired_fit=False,
    paired_iterations=150,
    paired_gap_timing=None,
    bidirectional_fit=False,
    bidirectional_iterations=28,
    bidirectional_gap_timing=None,
    bidirectional_weight=280.,
    bidirectional_prior=62.,
    bidirectional_length=70.,
):
    """Infer positive constant or spatial speed by fitting integrated timing.

    The forward identity is ``RFD = edge_speed * dT / resolution``. Fitting
    its integral avoids amplifying timing noise through finite differences.
    An omitted ``T0`` fits a shared timing offset; periodic timing always has
    a free offset. Spatial fits use a robust timing loss and regularize both
    neighbouring speeds and log speed relative to ``reference_speed`` (kb/min,
    inferred from the tracks if omitted). ``speed_regularization`` scales both
    penalties. The reported MSE still includes all supplied timing values.
    For spatial fits, ``maxiter`` limits the total number of solver steps.
    Adaptive fitting spends part of that budget on a coarse initial estimate
    for long profiles. The final objective always uses the original grid.

    With ``paired_fit=True``, jointly fit spatial speed and timing on an
    open chromosome, with automatic T0 per covered stretch. The mean of
    unfrozen, covered speeds is fixed at ``reference_speed`` (default 1.49
    kb/min). The default bounds are 0.55 and 2.35 kb/min. To exclude padding
    where RFD is zero, specify its exact timing value as ``paired_gap_timing``.
    Any Gaussian smoothing of the inputs must be done before fitting.
    Obtain both fitted profiles with ``rmap(..., return_info=True)``.

    With ``bidirectional_fit=True``, fit only speed. Reconstruct timing
    from the supplied RFD and independently predict RFD from the supplied
    timing. The mean and bounds default to the same values as the paired
    fit. Set ``bidirectional_gap_timing`` to the exact padding time of
    bins with zero RFD to fit a separate intercept per covered stretch.
    The RFD weight is in minutes, the prior sets the speed penalty, and
    the length in kb controls the penalty on neighbouring speeds.
    """

    resolution = _normalise_resolution_x(resolution, resolution_x=resolution_x)
    timing_values = np.squeeze(np.asarray(timing, dtype=float))
    directionality_values = np.squeeze(np.asarray(fork_directionality, dtype=float))
    if timing_values.ndim != 1 or directionality_values.ndim != 1:
        raise ValueError(
            "replication_timing and fork_directionality must be one-dimensional arrays."
        )
    if timing_values.size < 2 or directionality_values.size != timing_values.size:
        raise ValueError(
            "replication_timing and fork_directionality must have the same length of at least two."
        )
    if np.any(~np.isfinite(timing_values)) or np.any(~np.isfinite(directionality_values)):
        raise ValueError(
            "replication_timing and fork_directionality must contain finite values."
        )
    if np.any(np.abs(directionality_values) > 1.0 + 1e-9):
        raise ValueError("fork_directionality values must lie between -1 and 1.")

    form = str(target_form).strip().casefold().replace("-", "_")
    form = {"scalar": "constant", "x": "space", "spatial": "space"}.get(form, form)
    if form not in {"constant", "space"}:
        raise ValueError("target_form must be 'constant' or 'space'.")
    if not isinstance(paired_fit, (bool, np.bool_)):
        raise ValueError("Paired fit must be a boolean.")
    if not isinstance(bidirectional_fit, (bool, np.bool_)):
        raise ValueError("Bidirectional fit must be a boolean.")
    if paired_fit and bidirectional_fit:
        raise ValueError("Choose either Paired fit or Bidirectional fit.")
    if paired_gap_timing is not None and not paired_fit:
        raise ValueError("Gap timing requires Paired fit.")
    if bidirectional_gap_timing is not None and not bidirectional_fit:
        raise ValueError("Bidirectional gap timing requires Bidirectional fit.")
    if paired_fit or bidirectional_fit:
        method = "Paired fit" if paired_fit else "Bidirectional fit"
        if form != "space" or perQ or T0 is not None or smoothw is not None:
            raise ValueError(
                f"{method} requires spatial fork speed, Periodic off, automatic T0 "
                "and no directionality smoothing."
            )
        if reference_speed is None:
            reference_speed = 1.49
    speed_regularization = float(speed_regularization)
    if not np.isfinite(speed_regularization) or speed_regularization <= 0:
        raise ValueError("speed_regularization must be finite and > 0.")

    observed_directionality = np.clip(directionality_values, -1.0, 1.0)
    from ._fit_bounds import fit_bounds

    if paired_fit or bidirectional_fit:
        from .directionality_inverse import fit_paired_directionality_speed

        return fit_paired_directionality_speed(
            timing_values, observed_directionality, resolution=resolution,
            bounds=fit_bounds(speed_bounds, (.55, 2.35), label="speed_bounds"),
            reference_speed=reference_speed,
            iterations=paired_iterations if paired_fit else bidirectional_iterations,
            gap_timing=paired_gap_timing if paired_fit else bidirectional_gap_timing,
            reverse_weights=None if paired_fit else (
                bidirectional_weight, bidirectional_prior, bidirectional_length,
            ),
        )
    fitted_directionality = (
        observed_directionality
        if smoothw is None
        else np.asarray(smoothf(observed_directionality, smoothw, perQ=perQ), dtype=float)
    )
    from .directionality_inverse import (
        fit_spatial_directionality_speed,
        integrated_directionality,
        spatial_reference_speed,
    )

    reference_time = None if T0 is None else float(T0)
    if reference_time is not None and not np.isfinite(reference_time):
        raise ValueError("T0 must be finite when supplied.")
    centered = perQ or reference_time is None
    observed = timing_values - (np.mean(timing_values) if centered else reference_time)
    integral = integrated_directionality(
        resolution * fitted_directionality, periodic=perQ, centered=centered,
    )
    timing_scale = max(1.0, float(np.ptp(timing_values)))
    if np.ptp(timing_values) <= np.sqrt(np.finfo(float).eps) * timing_scale:
        raise ValueError(
            "Replication timing is too flat to identify a finite fork speed from "
            "fork directionality."
        )
    denominator = float(np.dot(integral, observed))
    if reference_speed is not None:
        if form != "space":
            raise ValueError("reference_speed applies only to spatial fork speed.")
        if (isinstance(reference_speed, (bool, np.bool_)) or np.ndim(reference_speed)
                or not np.isfinite(float(reference_speed)) or float(reference_speed) <= 0):
            raise ValueError("reference_speed must be finite and > 0.")
        reference_speed = float(reference_speed)
        if not np.any(integral):
            raise ValueError("Directionality is too flat to identify a positive fork speed.")
    else:
        reference_speed = (float(np.dot(integral, integral) / denominator)
                           if denominator > 0 else np.nan)
        if form == "space":
            reference_speed = spatial_reference_speed(
                integral, observed, reference_speed, centered=centered,
            )
    if not np.isfinite(reference_speed) or reference_speed <= 0:
        raise ValueError(
            "Timing gradients and fork directionality do not identify a positive "
            "fork speed."
        )
    low = max(reference_speed * 0.05, 0.01)
    high = min(max(reference_speed * 5.0, low * 10.0), 10.0)
    if high <= low:
        high = low * 10.0
    low, high = fit_bounds(speed_bounds, (low, high), label="speed_bounds")

    if form == "constant":
        return float(np.clip(reference_speed, low, high))

    return fit_spatial_directionality_speed(
        timing_values, fitted_directionality, resolution=resolution,
        periodic=bool(perQ), reference_time=reference_time,
        reference_speed=reference_speed, bounds=(low, high),
        regularization=speed_regularization,
        maxiter=maxiter, adaptive_fitting=adaptive_fitting,
    )


@initial_prediction
def map_directionality_timing(
    rfd,
    fork_speed=1.4,
    resolution=1.0,
    resolution_x=None,
    T0=0.0,
    smoothw=None,
    perQ=False,
):
    resolution = _normalise_resolution_x(resolution, resolution_x=resolution_x)
    rfd = np.asarray(rfd, dtype=float)
    edge_speed = _edge_fork_speed(fork_speed, rfd.size, perQ=perQ)

    # optional smoothing of RFD before integration
    rfd = smoothf(rfd, smoothw, perQ=perQ)

    # Each bin contributes dT = (resolution / v_edge) * RFD.
    dT_per_bin = (resolution / edge_speed) * rfd

    if perQ:
        # periodic integration over circle
        T = np.cumsum(dT_per_bin)
        # Remove only the accumulated closure error.  Exact periodic
        # gradients sum to zero and must not acquire an artificial slope.
        closure_error = float(T[-1])
        if closure_error:
            shift = closure_error / len(T)
            T = T - shift * np.arange(len(T), dtype=float)
    else:
        # standard linear integration
        T = T0 + np.cumsum(dT_per_bin)

    return T


def __getattr__(name):
    if name in {"rmap", "DataTypeMapper", "MappingSpec"}:
        from . import routing
        return getattr(routing, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
