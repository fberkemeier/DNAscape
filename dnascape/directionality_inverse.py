"""Bounded timing-domain inversion of the directionality transport identity."""

from __future__ import annotations

import time

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import least_squares
from scipy.sparse.linalg import LinearOperator

from .utils import _progress_update, check_cancelled, measured_work


def integrated_directionality(increments, *, periodic=False, centered=False):
    """Apply the same discrete integral as ``map_directionality_timing``."""
    values = np.cumsum(increments, axis=0)
    if periodic:
        values -= np.arange(len(values)) * np.sum(increments) / len(values)
    if centered:
        values -= np.mean(values)
    return values


def spatial_reference_speed(integral, timing, reference, *, centered=True):
    """Estimate the speed scale without relying on a chromosome-wide drift.

    Prefer global regression when the tracks agree. Otherwise compare timing
    and integrated RFD changes across windows, ignoring isolated large jumps.
    Differencing the *windows* cancels any constant offset, including a poor
    initial anchor. This only sets the prior; the fit uses the full tracks.
    """
    def regression(a, b):
        aa = np.sum(a * a)
        bb = np.sum(b * b)
        ab = np.sum(a * b)
        if ab <= 0 or aa <= 0 or bb <= 0:
            return 0., np.nan
        return ab / np.sqrt(aa * bb), aa / ab

    global_alignment, _ = regression(integral, timing)
    if global_alignment >= .95:
        return reference
    # Gross errors can also dominate the starting speed on short profiles.
    # The final loss still uses every observation.
    typical = np.median(timing)
    spread = np.median(np.abs(timing - typical))
    if spread > 0:
        keep = np.abs(timing - typical) <= 8. * spread
        if not keep.all():
            a, b = integral[keep], timing[keep]
            if centered:
                a, b = a - a.mean(), b - b.mean()
            alignment, value = regression(a, b)
            if alignment > global_alignment:
                reference, global_alignment = value, alignment
    if global_alignment >= .95 or timing.size < 64:
        return reference
    best_alignment = global_alignment
    candidate = reference
    lag = timing.size // 4
    while lag >= 8:
        check_cancelled()
        a = integral[lag:] - integral[:-lag]
        b = timing[lag:] - timing[:-lag]
        # A few extreme timing jumps can swamp the regression at every lag.
        cutoff = 6. * np.median(np.abs(b))
        if cutoff > 0:
            keep = np.abs(b) <= cutoff
            a, b = a[keep], b[keep]
        alignment, speed = regression(a, b)
        if alignment > best_alignment:
            best_alignment, candidate = alignment, speed
        lag //= 4
    return candidate if best_alignment >= global_alignment + .05 else reference


def _fit_scales(timing, reference_steps, regularization, reference_speed):
    """Use typical timing differences to set a fixed loss for the whole fit.

    Timing noise alone misses inconsistencies between *smooth* tracks. Check
    for opposite changes over intervals spanning about a quarter of a typical
    timing excursion. Only their shared magnitude counts, after allowing for
    endpoint noise. This leaves the prior weak on consistent data even when
    the true speed varies substantially. All time scales are in minutes.
    """
    differences = np.diff(timing, n=2)
    noise = (np.median(np.abs(differences - np.median(differences))) /
             (0.6744897501960817 * np.sqrt(6.))) if differences.size else 0.
    step = np.sqrt(np.mean(reference_steps**2))
    lower, upper = np.percentile(timing, [10, 90])
    spread = (upper - lower) / 2.
    if not np.isfinite(step) or step <= 0:
        raise ValueError("Directionality and reference speed must give finite, nonzero timing variation.")
    signal = max(min(np.std(timing), spread), step, np.finfo(float).eps)
    lag = max(1, round(min(len(timing) // 8, .25 * signal / step)))
    predicted = np.cumsum(reference_steps)
    delta = predicted[lag:] - predicted[:-lag]
    observed = timing[lag:] - timing[:-lag]
    disagreement = np.minimum(np.abs(delta), np.abs(observed))
    disagreement = np.clip(disagreement - 2. * noise, 0., .25 * signal)
    disagreement[observed * delta >= 0.] = 0.
    conflict = np.sqrt(np.mean(disagreement**2))
    base = max(step, np.sqrt(noise * signal))
    prior = regularization * (base / 32. + 3. * conflict)
    penalty = np.hypot(regularization * base, prior * np.sqrt(lag)) / reference_speed
    threshold = max(4. * noise, 2. * step, 3. * np.median(np.abs(observed - delta)))
    # When a single jump spans several typical excursions, cap its
    # influence using local noise. Keep the same threshold at every step.
    if np.max(np.abs(differences), initial=0.) <= 6. * signal:
        threshold = max(threshold, .5 * signal / (1. + conflict / base))
    return penalty, prior, threshold, signal


def _huber_residual(residual, threshold, centered):
    """Profile out the free intercept by solving sum(clip(r)) = 0."""
    offset = 0.
    if centered:
        offset = float(np.mean(residual))
        # The clipped sum is monotone and piecewise linear. Safeguard Newton
        # steps when even the starting mean lies outside the inlier cluster.
        low, high = -np.inf, np.inf
        for iteration in range(50):
            diff = residual - offset
            inliers = np.count_nonzero(np.abs(diff) < threshold)
            if inliers == residual.size and iteration == 0:
                break
            error = np.mean(np.clip(diff, -threshold, threshold))
            if abs(error) < threshold * 1.e-11:
                break
            if error > 0:
                low = offset
            else:
                high = offset
            proposal = offset + error * residual.size / max(1, inliers)
            if not low < proposal < high or not inliers:
                if not np.isfinite(low):
                    low = np.min(residual)
                if not np.isfinite(high):
                    high = np.max(residual)
                proposal = .5 * (low + high)
            offset = proposal
        residual = residual - offset
    return residual, offset


def _loss(residual, threshold):
    """Twice the Huber loss, equal to the squared error for inliers."""
    magnitude = np.abs(residual)
    limited = np.minimum(magnitude, threshold)
    return limited * (2. * magnitude - limited)


def fit_spatial_directionality_speed(
    timing,
    directionality,
    *,
    resolution,
    periodic,
    reference_time,
    reference_speed,
    bounds,
    regularization,
    maxiter=30,
    adaptive_fitting=True,
    progress=_progress_update,
):
    """Estimate a positive spatial speed from integrated timing and RFD."""
    from ._fit_constraints import fit_free_mask, project_fit
    from .fitting import _RmapInfoArray

    if (isinstance(maxiter, (bool, np.bool_)) or not np.isfinite(maxiter)
            or int(maxiter) != maxiter or maxiter < 1):
        raise ValueError("Fit iterations must be a positive integer.")
    if not isinstance(adaptive_fitting, (bool, np.bool_)):
        raise ValueError("Adaptive fitting must be a boolean.")
    check_cancelled()
    count = timing.size
    centered = periodic or reference_time is None
    origin = float(np.mean(timing) if centered else reference_time)
    observed = timing - origin
    forcing = resolution * directionality
    penalty, prior, threshold, signal_scale = _fit_scales(
        timing, forcing / reference_speed, regularization, reference_speed,
    )
    initial = np.full(count, np.clip(reference_speed, *bounds))
    initial = project_fit(initial, "fork_speed", "x")
    free = fit_free_mask(initial, "fork_speed", "x")
    # Retain the trust-region implementation for tiny unconstrained tracks.
    if count > 32 or free is not None:
        return _fit_banded(
            initial, forcing, observed, penalty, prior, threshold, origin, bounds, periodic, centered,
            reference_speed, int(maxiter), adaptive_fitting, None if free is None else ~free, progress,
        )
    smooth_count = count if periodic else count - 1
    ramp = np.arange(count) / count
    max_evaluations = int(maxiter)
    evaluations = 0
    started = time.perf_counter()

    def integrate(values):
        return integrated_directionality(values, periodic=periodic)

    def integrate_transpose(values):
        result = np.cumsum(values[::-1])[::-1]
        if periodic:
            result -= np.dot(ramp, values)
        return result

    def edges(speed):
        result = 0.5 * (speed + np.roll(speed, 1))
        if not periodic:
            result[0] = speed[0]
        return result

    def edge_transpose(values):
        result = 0.5 * (values + np.roll(values, -1))
        if not periodic:
            result[0] += 0.5 * values[0]
            result[-1] -= 0.5 * values[0]
        return result

    def smooth(values):
        return values - np.roll(values, 1) if periodic else np.diff(values)

    def smooth_transpose(values):
        if periodic:
            return values - np.roll(values, -1)
        result = np.zeros(count)
        result[:-1] -= values
        result[1:] += values
        return result

    def timing_error(speed):
        return _huber_residual(integrate(forcing / edges(speed)) - observed, threshold, centered)

    def residual(speed):
        nonlocal evaluations
        check_cancelled()
        with measured_work(max_evaluations if evaluations == 0 else None):
            error, _ = timing_error(speed)
        evaluations += 1
        elapsed = time.perf_counter() - started
        progress(
            evaluations, max_evaluations,
            elapsed * max(0, max_evaluations - evaluations) / evaluations,
            label="Fitting fork speed", err=float(np.mean(error ** 2)),
        )
        robust = np.sign(error) * np.sqrt(_loss(error, threshold))
        return np.concatenate((robust, penalty * smooth(speed),
                               prior * np.log(speed / reference_speed))) / signal_scale

    def jacobian(speed):
        weights = -forcing / edges(speed) ** 2
        error, _ = timing_error(speed)
        inliers = (np.abs(error) < threshold).astype(float)
        if not inliers.any():
            inliers.fill(1.)
        inliers /= inliers.sum()
        slope = threshold / np.maximum(threshold, np.sqrt(_loss(error, threshold)))

        def matvec(vector):
            vector = np.asarray(vector).reshape(-1)
            projected = integrate(weights * edges(vector))
            if centered:
                projected -= inliers @ projected
            return np.concatenate((slope * projected, penalty * smooth(vector),
                                   prior * vector / speed)) / signal_scale

        def rmatvec(vector):
            vector = np.asarray(vector).reshape(-1)
            adjoint = slope * vector[:count]
            if centered:
                adjoint -= inliers * np.sum(adjoint)
            return (
                edge_transpose(weights * integrate_transpose(adjoint))
                + penalty * smooth_transpose(vector[count:-count])
                + prior * vector[-count:] / speed
            ) / signal_scale

        return LinearOperator(
            (2 * count + smooth_count, count), matvec=matvec, rmatvec=rmatvec, dtype=float
        )

    solution = least_squares(
        residual,
        initial,
        jac=jacobian,
        bounds=bounds,
        method="trf",
        tr_solver="lsmr",
        max_nfev=max_evaluations,
        ftol=1e-6,
        xtol=1e-6,
        gtol=1e-6,
        tr_options={"atol": 1e-6, "btol": 1e-6},
    )
    if solution.status < 0 or np.any(~np.isfinite(solution.x)):
        raise RuntimeError("Fork-speed reconstruction did not converge to a finite profile.")
    final_residual, offset = timing_error(solution.x)
    progress(
        evaluations, evaluations, 0., label="Fitting fork speed",
        err=float(np.mean(final_residual ** 2)),
    )
    return _RmapInfoArray(solution.x, info={
        "iterations": int(solution.nfev), "iteration_budget": max_evaluations,
        "adaptive_fitting": False, "converged": bool(solution.success),
        "speed_anchor": float(reference_speed), "timing_offset": origin - offset,
        "speed_prior_scale": float(prior), "timing_huber_threshold": float(threshold),
    })


def _band_step(diagonal, off, right, left, gradient, target, *, periodic, anchored, variance=None):
    """Solve the integrated Gauss–Newton subproblem in linear time and space.

    B differences a timing residual, G maps inverse-speed steps to increments.
    Eliminating the residual, rather than forming a dense integral Jacobian,
    with inverse Huber weights Q gives [ -B Q B.T, G ; G.T, H ] [p, step] = [target, -gradient].
    H includes the speed-difference penalty and diagonal bound terms.
    Interleaving each multiplier with its site leaves only five diagonals.
    """
    n = len(right)
    band = np.zeros((5, 2 * n))
    if variance is None:
        variance = np.ones(n)
    band[2, ::2] = -(variance + np.roll(variance, 1))
    band[2, 1::2] = diagonal
    band[3, ::2] = right
    band[3, 1:-1:2] = left[1:]
    band[4, ::2] = variance
    band[4, 1:-1:2] = off[1:]
    if not periodic:
        band[2, 0] = -variance[0]
        if not anchored:
            # The first timing increment is absorbed by the fitted offset.
            band[4, 0] = 0.
    band[0, 2:] = band[4, :-2]
    band[1, 1:] = band[3, :-1]
    rhs = np.empty(2 * n)
    rhs[::2] = target
    rhs[1::2] = -gradient
    if not periodic:
        return solve_banded(
            (2, 2), band, rhs, overwrite_b=True, check_finite=False
        )[1::2]

    # Periodic closure subtracts a constant drift per edge. Eliminate the
    # first multiplier, speed step and drift with a three-row Schur complement.
    cross = np.zeros((2 * n - 2, 3))
    cross[0, 0] = variance[0]
    cross[-2, 0] += variance[-1]
    cross[-1, 0] = left[0]
    cross[0, 1] = left[1]
    cross[1, 1] = off[1]
    cross[-1, 1] += off[0]
    cross[::2, 2] = 1.
    corner = np.array([[band[2, 0], right[0], 1.], [right[0], diagonal[0], 0.], [1., 0., 0.]])
    z = solve_banded(
        (2, 2), band[:, 2:], np.column_stack((rhs[2:], cross)),
        overwrite_b=True, check_finite=False,
    )
    head = np.linalg.solve(
        corner - np.einsum("ki,kj->ij", cross, z[:, 1:]),
        np.r_[rhs[:2], 0.] - np.einsum("ki,k->i", cross, z[:, 0]),
    )
    rhs[1] = head[1]
    rhs[3::2] = z[1::2, 0] - np.einsum("ki,i->k", z[1::2, 1:], head)
    return rhs[1::2]


def _increments(speed, forcing, periodic):
    edges = (speed + np.roll(speed, 1)) * .5
    if not periodic:
        edges[0] = speed[0]
    return forcing / edges


def _bounded_steps(start, forcing, observed, penalty, bounds, periodic, anchored,
                   barrier, steps, reference_speed, prior, threshold, fixed=None):
    """Bounded primal-dual updates in travel time per kb.

    Inverse speed keeps the integrated prediction nearly linear even across
    large changes in speed. Both the edge mean and the spatial penalty are
    still differentiated in physical speed units. Trial steps can overshoot,
    so the caller retains the best *feasible* native-grid objective.
    """
    def evaluate(speed):
        increments = _increments(speed, forcing, periodic)
        residual, offset = _huber_residual(
            integrated_directionality(increments, periodic=periodic) - observed, threshold, not anchored,
        )
        return increments, residual, offset

    lower, upper = 1. / bounds[1], 1. / bounds[0]
    margin = max((upper - lower) * 1.e-10, np.spacing(upper))
    if upper - lower <= 2 * margin:
        _, residual, offset = evaluate(start)
        yield start, residual, offset
        return
    # Starting exactly on a bound would give an enormous dual weight.
    # Keep the original profile as a candidate but start the search inside.
    interior = max(margin, (upper - lower) * 1.e-5)
    x = np.clip(1. / start, lower + interior, upper - interior)
    zl, zu = barrier / (x - lower), barrier / (upper - x)
    target = observed - np.roll(observed, 1)
    if not periodic:
        target[0] = observed[0] if anchored else 0.
    speed = 1. / x
    if fixed is not None:
        speed[fixed] = start[fixed]
    change, residual, offset = evaluate(speed)
    for iteration in range(steps):
        check_cancelled()
        mu = barrier * max(1.e-12, .42 ** iteration)
        below, above = x - lower, upper - x
        previous = np.roll(speed, 1)
        edge = .5 * (speed + previous)
        if not periodic:
            edge[0] = speed[0]
        variance = np.maximum(1., np.abs(residual) / threshold)
        half = .5 * change / edge
        # Derivatives of dx * RFD / mean(v) with respect to the two
        # neighbouring inverse speeds. No numerical derivative of timing.
        right = half * speed**2
        left = half * previous**2
        if not periodic:
            left[0] = 0.
            right[0] = forcing[0] if anchored else 0.
            if not anchored:
                change[0] = 0.
        dv = speed - previous
        off = -(penalty * speed * previous) ** 2
        diagonal = 2. * (penalty * speed**2) ** 2
        if not periodic:
            off[0] = dv[0] = 0.
            diagonal[0] *= .5
            diagonal[-1] *= .5
        gradient = -(penalty * speed) ** 2 * (dv - np.roll(dv, -1))
        # d log(v / reference_speed) / d(1/v) = -v.
        gradient -= prior**2 * speed * np.log(speed / reference_speed)
        diagonal += (prior * speed)**2
        gradient += mu * (1. / above - 1. / below)
        diagonal += zl / below + zu / above
        if fixed is not None:
            # Frozen bins participate in the model but their step is zero.
            diagonal[fixed] = 1.
            gradient[fixed] = right[fixed] = off[fixed] = 0.
            neighbours = np.roll(fixed, 1)
            left[neighbours] = off[neighbours] = 0.
        delta = _band_step(
            diagonal, off, right, left, gradient, target - change,
            periodic=periodic, anchored=anchored, variance=variance,
        )
        if not np.all(np.isfinite(delta)):
            raise RuntimeError("Could not fit finite fork speeds. Check timing units and bounds.")
        # A single near-bound bin must not throttle the whole chromosome.
        # Limit each primal and dual update to 90% of its available slack.
        zl = np.maximum(.1 * zl, (mu - zl * delta) / below)
        zu = np.maximum(.1 * zu, (mu + zu * delta) / above)
        trial = np.clip(x + delta, lower + np.maximum(margin, .1 * below),
                        upper - np.maximum(margin, .1 * above))
        # A linearization in inverse speed is unreliable near a large
        # discontinuity. Limit relative updates and damp late oscillations.
        np.clip(trial, .5 * x, 2. * x, out=trial)
        x = .5 * (trial + x) if mu <= barrier * .01 else trial
        proposal = np.clip(1. / x, *bounds)
        if fixed is not None:
            proposal[fixed] = start[fixed]
        speed = proposal
        change, residual, offset = evaluate(speed)
        yield speed, residual, offset


def _fit_banded(initial, forcing, observed, penalty, prior, threshold, origin, bounds, periodic, centered,
                reference_speed, budget, adaptive, fixed, progress=_progress_update):
    from .fitting import _RmapInfoArray

    def score(speed, error, offset, smoothing=penalty):
        roughness = np.sum(np.diff(speed)**2)
        if periodic:
            roughness += (speed[0] - speed[-1])**2
        cost = (np.mean(_loss(error, threshold)) + smoothing**2 * roughness / speed.size
                + prior**2 * np.mean(np.log(speed / reference_speed)**2))
        return cost, np.mean(error**2), origin - offset

    def full_score(speed):
        pred = integrated_directionality(_increments(speed, forcing, periodic), periodic=periodic)
        return score(speed, *_huber_residual(pred - observed, threshold, centered))

    best = initial
    best_cost, best_mse, best_anchor = full_score(best)
    count = len(initial)
    started = time.perf_counter()
    block = 1
    if adaptive and fixed is None and count >= 4096 and budget >= 6:
        block = min(8, max(2, count // 4096))
    coarse_steps = min(12, budget // 2) if block > 1 else 0
    # Choose the barrier in squared timing units, so changing the unit of
    # time scales the objective and the bound terms together.
    scale = min((penalty * reference_speed)**2, threshold**2,
                16. * np.mean((forcing / reference_speed)**2))
    if coarse_steps:
        starts = np.arange(0, count, block)
        ends = np.r_[starts[1:], count] - 1
        coarse_force = np.add.reduceat(forcing, starts)
        coarse_obs = observed[ends]
        if centered:
            coarse_obs = coarse_obs - coarse_obs.mean()
        centres = .5 * (starts + ends)
        positions = np.arange(count, dtype=float)
        coarse_cost = np.inf
        for iteration, (candidate, residual, offset) in enumerate(_bounded_steps(
            initial[ends], coarse_force, coarse_obs, penalty / block, bounds, periodic,
            not centered, 150. * scale, coarse_steps, reference_speed, prior, threshold,
        ), 1):
            cost, _, _ = score(candidate, residual, offset, penalty / block)
            if cost < coarse_cost:
                coarse_cost = cost
                warm = 1. / np.interp(
                    positions, centres, 1. / candidate, period=count if periodic else None,
                )
                np.clip(warm, *bounds, out=warm)
                cost, mse, anchor = full_score(warm)
                if cost < best_cost:
                    best, best_cost, best_mse, best_anchor = warm, cost, mse, anchor
            elapsed = time.perf_counter() - started
            remaining = coarse_steps - iteration + block * (budget - coarse_steps)
            progress(iteration, budget, elapsed * remaining / iteration,
                             label="Fitting fork speed", err=best_mse)

    started = time.perf_counter()
    converged = False
    iteration = coarse_steps
    # Integrated increments grow with block width. Cap the barrier at the
    # prior scale so it cannot dominate in regions with zero directionality.
    barrier = min(prior**2, block**2 * scale)
    warm = best
    previous = warm
    stable = 0
    stalled = 0
    previous_cost = np.inf
    for step, (candidate, residual, offset) in enumerate(_bounded_steps(
        warm, forcing, observed, penalty, bounds, periodic, not centered, barrier,
        budget - coarse_steps, reference_speed, prior, threshold, fixed,
    ), 1):
        iteration = coarse_steps + step
        cost, mse, anchor = score(candidate, residual, offset)
        improvement = best_cost - cost
        if improvement > 0:
            best, best_cost, best_mse, best_anchor = candidate, cost, mse, anchor
        # The barrier changes between steps. A single small step at the
        # initial bound is not convergence. Also check for a stable objective
        # once full-grid refinement has nearly removed the barrier.
        change = np.abs(previous - candidate)
        scale_cost = max(best_cost, np.finfo(float).tiny)
        settled = (np.mean(change) < 1.e-3 * reference_speed
                   and abs(improvement) <= 1.e-3 * scale_cost)
        stable = stable + 1 if settled else 0
        converged = (
            step >= 3 and np.max(change) <= 1.e-6 * reference_speed
        ) or (step >= 8 and stable >= 3)
        # A trial can temporarily increase the loss as the barrier relaxes.
        # Stop only after repeated rejections with no further descent.
        stalled = stalled + 1 if improvement <= 0 and cost >= previous_cost else 0
        previous_cost = cost
        done = converged or (stalled >= 4 and step >= 10)
        previous = candidate
        remaining = (time.perf_counter() - started) * (budget - iteration) / step
        progress(iteration, iteration if done else budget,
                         0. if done else remaining, label="Fitting fork speed", err=best_mse)
        if done:
            break
    info = {
        "iterations": iteration,
        "iteration_budget": budget,
        "adaptive_fitting": bool(coarse_steps),
        "converged": converged,
        "fit_objective": float(best_cost),
        "timing_offset": float(best_anchor),
        "speed_prior_scale": float(prior),
        "timing_huber_threshold": float(threshold),
        "speed_anchor": float(reference_speed),
    }
    _report_speed_bounds(info, best, fixed, bounds)
    return _RmapInfoArray(best, info=info)


def _report_speed_bounds(info, speed, fixed, bounds):
    """Report saturation only among fitted bins, excluding fixed mask values."""
    values = speed if fixed is None else speed[~fixed]
    low, high = bounds
    if values.size and high > low * 1.02:
        near_bound = float(np.mean((values <= low * 1.01) | (values >= high * .99)))
        info["speed_bound_fraction"] = near_bound
        if near_bound >= .1:
            info["warnings"] = (
                f"{near_bound:.0%} of fitted speeds are within 1% of a bound. "
                "Check timing units, track alignment and speed bounds before interpreting the fit.",
            )


# Empirical weights of the paired spatial fit. Times are in minutes, distances
# in kb and speeds in kb/min. The gradient term is scaled by the grid spacing.
_RFD_WEIGHT = 185.
_SPEED_PRIOR = 32.
_SMOOTH_LENGTH = 70.


def _paired_timing(timing, rfd, speed, dx, linked):
    """Minimise timing and RFD error at fixed speed, with a free offset per run."""
    from scipy.linalg import solveh_banded

    edge = .5 * (speed[1:] + speed[:-1]) / dx
    edge[~linked] = 0.
    k = (_RFD_WEIGHT * edge)**2
    b = _RFD_WEIGHT**2 * edge * rfd[1:]
    diagonal = np.ones_like(speed)
    diagonal[1:] += k
    diagonal[:-1] += k
    rhs = timing.copy()
    rhs[1:] += b
    rhs[:-1] -= b
    return solveh_banded(np.array([diagonal, np.r_[-k, 0.]]), rhs, lower=True,
                         overwrite_ab=True, overwrite_b=True, check_finite=False)


def _joint_step(timing, rfd, fitted, speed, dx, linked, free, centre, bounds):
    """Damped Gauss-Newton update of interleaved timing and speed.

    The weighted directionality residual at each edge has four derivatives
    (-h, g, h, g). Its normal matrix therefore needs just four lower bands.
    A second right-hand side enforces the mean speed via a Schur complement.
    """
    from scipy.linalg import solveh_banded

    n = speed.size
    lo, hi = bounds
    prior = _SPEED_PRIOR**2
    smooth = (_SPEED_PRIOR * _SMOOTH_LENGTH / dx)**2 * linked
    barrier = .032 * prior
    h = (.5 * _RFD_WEIGHT / dx) * (speed[1:] + speed[:-1])
    delta = np.diff(fitted)
    g = (.5 * _RFD_WEIGHT / dx) * delta
    h[~linked] = g[~linked] = 0.
    error = h * delta - _RFD_WEIGHT * rfd[1:]
    # Fixed speeds are physical inputs and may even lie outside the fit bounds.
    below = np.where(free, speed - lo, 1.)
    above = np.where(free, hi - speed, 1.)
    band = np.zeros((4, 2*n), order="F")
    tt = band[0, ::2]
    vv = band[0, 1::2]
    tv = band[1, ::2]
    tt[:] = 1.
    hh = h*h
    tt[1:] += hh
    tt[:-1] += hh
    vv[:] = prior + barrier * (1./below**2 + 1./above**2)
    gg = g*g
    vv[1:] += gg + smooth
    vv[:-1] += gg + smooth
    hg = h*g
    tv[1:] += hg
    tv[:-1] -= hg
    band[1, 1:-1:2] = hg
    band[2, :-2:2] = -hh
    band[2, 1:-2:2] = gg - smooth
    band[3, :-2:2] = -hg

    rhs = np.zeros((2*n, 2), order="F")
    rt, rv = rhs[::2, 0], rhs[1::2, 0]
    rt[:] = timing - fitted
    rt[1:] -= h * error
    rt[:-1] += h * error
    rv[:] = prior * (centre - speed) + barrier * (1./below - 1./above)
    gradient = smooth * np.diff(speed)
    rv[1:] -= gradient + g * error
    rv[:-1] += gradient - g * error
    rhs[1::2, 1] = free
    if not free.all():
        # Eliminate fixed speed increments without cutting the timing edges.
        vv[~free] = 1.
        tv[~free] = rv[~free] = 0.
        band[1, 1:-1:2] *= free[:-1]
        band[2, 1:-2:2] *= free[:-1] & free[1:]
        band[3, :-2:2] *= free[1:]

    solution = solveh_banded(band, rhs, lower=True, overwrite_ab=True,
                              overwrite_b=True, check_finite=False)
    increment, constraint = solution.T
    multiplier = (increment[1::2].sum() + np.sum(speed - centre, where=free)) / constraint[1::2].sum()
    increment -= multiplier * constraint
    increment *= .75
    fitted += increment[::2]
    change = np.clip(increment[1::2], -.85 * below, .85 * above)
    speed += change
    if not np.isfinite(speed).all() or not np.isfinite(fitted).all():
        raise ValueError("Could not fit finite profiles. Check timing units and speed bounds.")
    return np.max(abs(change))


def _paired_directionality(fitted, rfd, speed, dx, linked, runs):
    """Enforce |RFD| <= 1 in travel time, preserving the timing identity."""
    edge = .5 * (speed[1:] + speed[:-1]) / dx
    predicted = rfd.copy()
    predicted[1:] = np.where(linked, edge * np.diff(fitted), rfd[1:])
    if np.any(abs(predicted) > 1.):
        for a, b in runs:
            if not np.any(abs(predicted[a+1:b]) > 1.):
                continue
            travel = np.r_[0., np.cumsum(1. / edge[a:b-1])]

            def upper(values):
                left = np.maximum.accumulate(values + travel) - travel
                right = np.maximum.accumulate((values - travel)[::-1])[::-1] + travel
                return np.maximum(left, right)

            values = fitted[a:b]
            values[:] = .5 * (upper(values) - upper(-values))
            predicted[a+1:b] = edge[a:b-1] * np.diff(values)
        np.clip(predicted, -1., 1., out=predicted)  # round-off at a slope bound
    return predicted


def _bridge_speed(speed, indices, size, centre, dx):
    """Provide finite simulation inputs without treating gaps as observations."""
    full = np.interp(np.arange(size), indices, speed)
    taper = max(1, round(100. / dx))
    for i in np.flatnonzero(np.diff(indices) > 2 * taper + 1):
        a, b = indices[i:i+2]
        full[a:b+1] = np.interp(np.arange(a, b+1), [a, a+taper, b-taper, b],
                               [speed[i], centre, centre, speed[i+1]])
    return full


def _reverse_step(speed, free, centre, bounds, linked, increments, timing_diff,
                  slope, rfd, weight, prior, length):
    """Gauss–Newton update for the two reverse maps, with one mean constraint.

    B differences the timing residual within each covered stretch, and G is
    minus the derivative of the RFD integral increments w.r.t. speed. Eliminate
    the residual and interleave each edge multiplier with the speed increment.
    The resulting [-B B.T, G; G.T, H] has only five diagonals. A second RHS
    supplies the correction enforcing the global mean over adjustable bins.
    """
    n = speed.size
    lo, hi = bounds
    edge = .5 * (speed[1:] + speed[:-1])
    target = increments / edge
    g = .5 * target / edge
    h = .5 * weight * slope
    err = weight * (edge * slope - rfd)
    gradient = h * err
    stiff = (prior * length)**2 * linked
    smooth = stiff * np.diff(speed)
    below = np.where(free, speed - lo, 1.)
    above = np.where(free, hi - speed, 1.)
    barrier = .025 * prior**2
    band = np.zeros((5, 2*n))
    # The multiplier at the first site of each block is a disconnected
    # dummy. The free intercept absorbs the first directionality value.
    band[2, 0::2] = -1.
    band[2, 2::2] -= linked
    band[4, 2:-2:2] = linked[1:] & linked[:-1]
    band[3, 1:-1:2] = g * free[:-1]
    band[3, 2::2] = g * free[1:]
    diag = band[2, 1::2]
    diag[:] = prior**2 + barrier * (1./below**2 + 1./above**2)
    diag[1:] += h*h + stiff
    diag[:-1] += h*h + stiff
    diag[~free] = 1.
    band[4, 1:-2:2] = (h*h - stiff) * (free[1:] & free[:-1])
    band[0, 2:] = band[4, :-2]
    band[1, 1:] = band[3, :-1]
    rhs = np.zeros((2*n, 2), order="F")
    # slope is dT/dx. The timing constraint uses dT, in minutes.
    rhs[2::2, 0] = target - timing_diff
    b = rhs[1::2, 0]
    b[:] = prior**2 * (centre - speed) + barrier * (1./below - 1./above)
    b[1:] -= gradient + smooth
    b[:-1] -= gradient - smooth
    b[~free] = 0.
    rhs[1::2, 1] = free
    solution = solve_banded((2, 2), band, rhs, overwrite_b=True, check_finite=False)
    step, constraint = solution[1::2].T
    step -= constraint * ((step.sum() + np.sum(speed - centre, where=free)) / constraint.sum())
    return step


def _bidirectional_fit(t, d, speed, dx, linked, starts, free, centre, bounds, budget,
                       weight, prior, length):
    """Keep both observations fixed and optimise only the spatial speed."""
    for name, value in (("RFD weight", weight), ("Speed penalty", prior), ("Speed smoothing length", length)):
        if (isinstance(value, (bool, np.bool_)) or np.ndim(value) or value is None
                or not np.isfinite(float(value)) or float(value) < 0):
            raise ValueError(f"{name} must be finite and non-negative.")
    weight, prior, length = float(weight), float(prior), float(length) / dx
    if not prior:
        raise ValueError("Speed penalty must be positive.")
    lo, hi = bounds
    widths = np.diff(np.r_[starts, len(t)])
    timing_diff = np.diff(t) * linked
    slope = timing_diff / dx
    rfd = d[1:] * linked
    increments = rfd * dx

    def evaluate(v):
        edge = .5 * (v[:-1] + v[1:])
        residual = np.empty_like(t)
        residual[0] = 0.
        np.cumsum(increments / edge - timing_diff, out=residual[1:])
        means = np.add.reduceat(residual, starts) / widths
        residual -= np.repeat(means, widths)
        mse = np.mean(residual**2)
        speeds = v[free]
        penalty = np.sum((speeds - centre)**2 - .05 * np.log((speeds-lo)*(hi-speeds)))
        penalty += length**2 * np.sum((np.diff(v) * linked)**2)
        fit = weight**2 * np.sum((edge * slope - rfd)**2)
        return mse + (fit + prior**2 * penalty) / len(v), mse

    started = time.perf_counter()
    best, mse = evaluate(speed)
    count = 0
    if free.any():
        for count in range(1, budget+1):
            check_cancelled()
            step = _reverse_step(speed, free, centre, bounds, linked, increments, timing_diff,
                                 slope, rfd, weight, prior, length)
            factor = .8
            for _ in range(10):
                trial = speed + np.clip(factor * step, -.8 * (speed - lo), .8 * (hi - speed))
                trial[~free] = speed[~free]
                mean = np.mean(trial, where=free)
                limit = lo if mean > centre else hi
                trial[free] += (limit - trial[free]) * ((centre - mean) / (limit - mean))
                loss, new_mse = evaluate(trial)
                if loss < best:
                    break
                factor *= .5
            else:
                break
            speed, mse = trial, new_mse
            if count == budget or best - loss < 1.e-8 * max(best, 1.):
                break
            best = loss
            eta = (time.perf_counter() - started) * (budget - count) / count
            _progress_update(count, budget, eta, label="Fitting fork speed", err=float(mse))

    # Use the public map conventions for the reported curves, including
    # RFD clipping and a zero sentinel for the undefined first slope.
    from .mapping import map_directionality_timing, map_timing_directionality

    fitted, predicted = np.empty_like(t), np.empty_like(d)
    offsets = np.empty(len(starts))
    for k, (a, width) in enumerate(zip(starts, widths)):
        check_cancelled()
        s = slice(a, a + width)
        integral = map_directionality_timing(d[s], speed[s], resolution=dx, T0=0.)
        offsets[k] = np.mean(t[s] - integral)
        fitted[s] = integral + offsets[k]
        predicted[s] = map_timing_directionality(t[s], speed[s], resolution=dx)
    return speed, fitted, predicted, offsets, count


def _paired_profiles(t, d, speed, resolution, linked, starts, free, reference_speed, bounds, iterations):
    runs = list(zip(starts, np.r_[starts[1:], t.size]))
    started = time.perf_counter()
    fitted = _paired_timing(t, d, speed, resolution, linked)
    count = 0
    if free.any():
        for count in range(1, iterations+1):
            check_cancelled()
            change = _joint_step(t, d, fitted, speed, resolution, linked, free,
                                 reference_speed, bounds)
            if count == iterations or change < 1.e-9 * reference_speed:
                break
            eta = (time.perf_counter() - started) * (iterations - count) / count
            _progress_update(count, iterations, eta, label="Fitting fork speed",
                             err=float(np.mean((fitted - t)**2)))
        # Restore the requested mean after a bound-limited step.
        mean = np.mean(speed, where=free)
        if abs(mean - reference_speed) > 1.e-12 * reference_speed:
            limit = bounds[1] if mean < reference_speed else bounds[0]
            speed[free] += (limit - speed[free]) * ((reference_speed - mean) / (limit - mean))
        fitted = _paired_timing(t, d, speed, resolution, linked)
    check_cancelled()
    predicted = _paired_directionality(fitted, d, speed, resolution, linked, runs)
    offsets = fitted[starts] - resolution * predicted[starts] / speed[starts]
    return speed, fitted, predicted, offsets, count


def fit_paired_directionality_speed(timing, directionality, *, resolution, bounds,
                                    reference_speed, iterations, gap_timing=None, reverse_weights=None):
    """Spatial fits sharing exact gap handling, frozen regions and a prescribed mean."""
    from ._fit_constraints import fit_free_mask, project_fit
    from .fitting import _RmapInfoArray

    bidirectional = reverse_weights is not None
    if (isinstance(iterations, (bool, np.bool_)) or np.ndim(iterations)
            or np.asarray(iterations).dtype.kind not in "iuf" or not np.isfinite(iterations)
            or int(iterations) != iterations or iterations < 1):
        label = "Fit iterations" if bidirectional else "Refinement iterations"
        raise ValueError(f"{label} must be a positive integer.")
    iterations = int(iterations)
    lo, hi = bounds
    method = "Bidirectional fit" if bidirectional else "Paired fit"
    if (isinstance(reference_speed, (bool, np.bool_)) or np.ndim(reference_speed)
            or not np.isfinite(hi) or not lo < float(reference_speed) < hi):
        raise ValueError(f"For {method}, set the mean speed strictly between the speed bounds.")
    reference_speed = float(reference_speed)
    check_cancelled()
    valid = np.ones(timing.size, dtype=bool)
    if gap_timing is not None:
        if (isinstance(gap_timing, (bool, np.bool_)) or np.ndim(gap_timing)
                or not np.isfinite(float(gap_timing))):
            raise ValueError("Gap timing must be a finite number in minutes.")
        valid &= (timing != float(gap_timing)) | (directionality != 0.)
    idx = np.flatnonzero(valid)
    linked = np.diff(idx) == 1
    t, d = timing[idx], directionality[idx]
    if not np.any(linked) or not np.any(np.diff(t)[linked]):
        raise ValueError(f"{method} needs adjacent covered bins with varying replication timing.")
    if not np.any(d[1:][linked]):
        raise ValueError(f"{method} needs nonzero directionality between covered bins.")
    starts = np.r_[0, np.flatnonzero(~linked) + 1]

    initial = project_fit(np.full(timing.shape, reference_speed), "fork_speed", "x")
    adjustable = fit_free_mask(initial, "fork_speed", "x")
    free = np.ones(idx.size, dtype=bool) if adjustable is None else adjustable[idx]
    args = (t, d, initial[idx], resolution, linked, starts, free, reference_speed, bounds, iterations)
    if bidirectional:
        speed, fitted, predicted, offsets, count = _bidirectional_fit(*args, *reverse_weights)
        directionality_mse = np.mean((predicted[1:][linked] - d[1:][linked])**2)
    else:
        speed, fitted, predicted, offsets, count = _paired_profiles(*args)
        directionality_mse = np.mean((predicted - d)**2)
    mse = float(np.mean((fitted - t)**2))
    _progress_update(count or 1, count or 1, 0., label="Fitting fork speed", err=mse)
    info = {
        "iterations": count, "iteration_budget": iterations,
        "speed_anchor": reference_speed, "timing_offset": float(offsets[0]),
        "adaptive_fitting": False, "fit_mse": mse,
        "fit_mse_description": ("MSE between measured timing and timing from measured RFD in covered bins, in min²."
                                if bidirectional else "MSE between measured and paired timing in covered bins, in min²."),
        "directionality_mse": float(directionality_mse),
        "fork_speed_shape": "bidirectional spatial v(x)" if bidirectional else "paired spatial v(x)",
        "target_shape": "best",
    }
    _report_speed_bounds(info, speed, ~free, bounds)
    if idx.size != timing.size:
        info["valid_mask"] = valid
        info["timing_offsets"] = offsets
        if bidirectional:
            full_speed = initial.copy()
            full_speed[idx] = speed
            speed = full_speed
        else:
            speed = _bridge_speed(speed, idx, timing.size, reference_speed, resolution)
        if adjustable is not None:
            speed[~adjustable] = initial[~adjustable]
        # Preserve the input padding for re-upload. It carries no fitted data.
        full_t, full_d = timing.copy(), directionality.copy()
        full_t[idx], full_d[idx] = fitted, predicted
        fitted, predicted = full_t, full_d
    info["replication_timing_fit"] = fitted
    info["fork_directionality_fit"] = predicted
    residual = fitted - timing
    residual[~valid] = np.nan
    info["residual"] = residual
    return _RmapInfoArray(speed, info=info)
