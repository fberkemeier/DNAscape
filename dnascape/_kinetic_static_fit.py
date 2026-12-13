"""Stationary cell integrals for spatial initiation and fork-speed fitting."""

from collections import OrderedDict

import numpy as np

from ._hazard_static import StationaryHazard
from ._kinetic_tail import eventual_sources
from ._kinetic_tiled import TiledKineticFit
from ._resources import ensure_capacity, working_bytes
from .utils import check_cancelled, measured_work_phase, report_measured_work


class FixedSpatialHazard(StationaryHazard):
    """Stationary cones when only the source amplitudes are fitted.

    Both endpoints depend only on the speed. Batch adjacent time slices and
    retain their interpolation coefficients within the existing cache budget.
    The reverse pass needs only these coefficients and the sign of the hazard,
    never the masses, moments or a second prediction.
    """

    def _blocks(self):
        # Keep the scattered reads and their temporary arrays small enough
        # for cache, even when the spatial grid spans a chromosome.
        block = max(1, min(64, 16384 // self.receiver_count))
        for k in range(1, len(self.t), block):
            check_cancelled()
            yield slice(k, k + block), self.t[k:k + block, None]

    def _endpoint(self, times, direction, first):
        key = direction, first
        cached = self._geometry.get(key)
        if cached is not None:
            return cached
        position = self._inverse(self.yc + direction * times)
        limit = self.centers + direction * self.cap
        clip = np.maximum if direction < 0 else np.minimum
        clip(position, limit, out=position)
        turns = None
        if self.periodic:
            turns = np.floor(position / self.length)
            position -= turns * self.length
        cell = (position / self.dx).astype(np.intp)
        np.clip(cell, 0, self.n - 1, out=cell)
        h = position - cell * self.dx
        q = self.y[cell] * h + .5 * self.slow[cell] * h * h
        data = cell, h, q, turns
        size = sum(a.nbytes for a in data if a is not None) + 640
        if self.recorded and self._geometry_bytes + size <= self._cache_bytes:
            self._geometry[key] = data
            self._geometry_bytes += size
        return data

    def _integrals(self, geometry):
        cell, h, q, turns = geometry
        amplitude = self.rate[cell]
        mass = self.mass[cell] + h * amplitude
        moment = self.moment[cell] + q * amplitude
        if turns is not None:
            moment += turns * self.moment[-1]
            moment += .5 * turns * (turns - 1.) * self.y[-1] * self.mass[-1]
            moment += turns * self.y[-1] * mass
            mass += turns * self.mass[-1]
        return mass, moment

    def _prepare_source(self, rate, record=False):
        ensure_capacity(len(self.t) * self.receiver_count * 64 + self.n * 128,
                        "Evaluating replication timing")
        self.recorded = record
        self.rate = np.asarray(rate, dtype=float)
        if self.rate.shape != (self.n,) or np.any(~np.isfinite(self.rate)) or np.any(self.rate < 0):
            raise ValueError("Stationary initiation must be a non-negative spatial vector.")
        self.mass = np.r_[0., np.cumsum(self.rate * self.dx)]
        self.moment = np.r_[0., np.cumsum(self.rate * (
            self.y[:-1] * self.dx + .5 * self.slow * self.dx ** 2))]
        mass, moment, self.center = self._prefix(self.centers)
        return mass, moment

    def cone_integrals(self, times, center, selected=None):
        """Return hazard and endpoint masses for a block or a quadrature node."""
        mass, moment = center
        first = selected.start if selected is not None else None
        ml, ql = self._integrals(self._endpoint(times, -1, first))
        if first == 1 and selected.stop >= len(self.t):
            # A short clock can fit in one block. The first endpoint still
            # completes half of its travel-coordinate searches.
            report_measured_work(.5)
        mr, qr = self._integrals(self._endpoint(times, 1, first))
        distance = self.yc * (2 * mass - ml - mr) + ql + qr - 2 * moment
        return times * (mr - ml) - distance, ml, mr

    def forward(self, rate, record=False):
        center = self._prepare_source(rate, record)
        out = np.zeros((len(self.t), self.receiver_count))
        for selected, times in self._blocks():
            hazard, _, _ = self.cone_integrals(times, center, selected)
            np.maximum(hazard, 0., out=out[selected])
            report_measured_work(min(selected.stop - 1, len(self.t) - 1) / (len(self.t) - 1))
        self.active = out > 0 if record else None
        return out

    def backward(self, gradient, with_speed=False):
        if with_speed or not self.recorded:
            raise RuntimeError("Record the fixed-speed prediction before differentiating initiation.")
        gradient = np.asarray(gradient)
        if gradient.shape != self.active.shape:
            raise ValueError("Hazard gradient must match (time, position).")
        gm, gq, gi = np.zeros(self.n + 1), np.zeros(self.n + 1), np.zeros(self.n)

        def scatter(geometry, a, b):
            cell, h, q, turns = geometry
            if turns is not None:
                gm[-1] += np.sum(turns * a + .5 * turns * (turns - 1.) * self.y[-1] * b)
                gq[-1] += np.sum(turns * b)
                a = a + turns * self.y[-1] * b
            j = cell.ravel()
            gm[:-1] += np.bincount(j, a.ravel(), minlength=self.n)
            gq[:-1] += np.bincount(j, b.ravel(), minlength=self.n)
            gi[:] += np.bincount(j, (h * a + q * b).ravel(), minlength=self.n)

        center = np.zeros(self.receiver_count)
        for selected, times in self._blocks():
            g = gradient[selected] * self.active[selected]
            scatter(self._endpoint(times, -1, selected.start), g * (self.yc - times), -g)
            scatter(self._endpoint(times, 1, selected.start), g * (self.yc + times), -g)
            center += g.sum(axis=0)
        cell, h, _, _, q = self.center
        scatter((cell, h, q, None), -2 * center * self.yc, 2 * center)
        gi += self.dx * np.cumsum(gm[:0:-1])[::-1]
        gi += np.cumsum(gq[:0:-1])[::-1] * (
            self.y[:-1] * self.dx + .5 * self.slow * self.dx ** 2)
        return gi, None

    def release_working(self):
        self.active = self.center = None
        super().release_working()


class FixedRateSpatialHazard(FixedSpatialHazard):
    """Same exact cell integrals, but differentiate only the travel clock."""

    def backward(self, gradient, with_speed=True):
        if not with_speed:
            return super().backward(gradient, with_speed=False)
        if not self.recorded:
            raise RuntimeError("Record a prediction before differentiating it.")
        gradient = np.asarray(gradient)
        if gradient.shape != self.active.shape:
            raise ValueError("Hazard gradient must match (time, position).")
        gq, gy, gw = np.zeros(self.n + 1), np.zeros(self.n + 1), np.zeros(self.n)
        receiver, center = np.zeros(self.receiver_count), np.zeros(self.receiver_count)

        def scatter(geometry, b):
            cell, h, _, turns = geometry
            j = cell.ravel()
            density = self.rate[cell]
            mass = self.mass[cell] + h * density
            if turns is not None:
                gq[-1] += np.sum(turns * b)
                gy[-1] += np.sum((.5 * turns * (turns - 1.) * self.mass[-1] + turns * mass) * b)
                mass += turns * self.mass[-1]
            gq[:-1] += np.bincount(j, b.ravel(), minlength=self.n)
            gy[:-1] += np.bincount(j, (density * h * b).ravel(), minlength=self.n)
            gw[:] += np.bincount(j, (.5 * density * h * h * b).ravel(), minlength=self.n)
            return mass

        cell, h, _, mass, q = self.center
        for selected, times in self._blocks():
            g = gradient[selected] * self.active[selected]
            ml = scatter(self._endpoint(times, -1, selected.start), -g)
            mr = scatter(self._endpoint(times, 1, selected.start), -g)
            receiver += np.sum(g * (ml + mr - 2 * mass), axis=0)
            center += g.sum(axis=0)
        scatter((cell, h, q, None), 2 * center)
        qm = np.cumsum(gq[:0:-1])[::-1]
        gy[:-1] += qm * self.rate * self.dx
        gy[self.receivers] += receiver
        gw += .5 * qm * self.rate * self.dx**2
        gw[self.receivers] += .5 * self.dx * receiver
        gw += self.dx * np.cumsum(gy[:0:-1])[::-1]
        return np.broadcast_to(0., gw.shape), -gw / self.speed**2


class StaticInitiationTiming(TiledKineticFit):
    """Retain one global objective while reusing unchanged influence tiles.

    Every tile keeps all its source cells, including the full radius halo.
    Only its receiving core is integrated/differentiated. The cache tracks the
    last evaluated parameters, including rejected proposals, so a reused tile
    always has exactly the same source values as its cached calculation.
    """

    def __init__(self, *args):
        super().__init__(*args)
        self.plan = tuple(super().tiles())
        self.speed = np.asarray(self.supplied, dtype=float).reshape(-1)
        if self.speed.size != self.model.n:
            raise ValueError("Spatial fork speed must match the fitted region.")
        self.operators = OrderedDict()
        self.operator_bytes = 0
        self.operator_budget = working_bytes(64 * 1024**2)
        self.geometry_budget = working_bytes(64 * 1024**2)
        n = self.model.n
        ensure_capacity(n * 128, "Preparing spatial initiation fitting")
        self.previous_parameters = None
        self.timing = np.empty(n)
        self.sensitivity = np.empty(n)
        self.final_survival = np.empty(n)
        self.tile_gradients = [None] * len(self.plan)
        self.forward_evaluations = 0
        self.reused_tiles = 0

    def _operator(self, index, indices, core, periodic):
        cached = self.operators.pop(index, None)
        if cached is not None:
            self.operators[index] = cached
            return cached[0]
        cost = len(indices) * 64 + (core.stop - core.start) * 32
        while self.operators and self.operator_bytes + cost > self.operator_budget:
            _, (_, released) = self.operators.popitem(last=False)
            self.operator_bytes -= released
        operator = FixedSpatialHazard(
            self.speed[indices], self.model.clock, self.dx, periodic, self.radius,
            receivers=core, cache_bytes=self.geometry_budget,
        )
        if cost <= self.operator_budget:
            self.operators[index] = (operator, cost)
            self.operator_bytes += cost
        return operator

    def evaluate_retaining(self, p, need_gradient, enforce_completion,
                           completion_tolerance, *, retain_gradient=True):
        # An accepted profile will immediately need its gradient. Compute both
        # in one pass instead of rebuilding its forward prediction afterwards.
        return self.evaluate(p, need_gradient or retain_gradient,
                             enforce_completion, completion_tolerance)

    def evaluate(self, p, need_gradient, enforce_completion, completion_tolerance):
        from ._kinetic_fit import _trapz_weights

        check_cancelled()
        changed = (np.ones(self.model.n, dtype=bool) if self.previous_parameters is None
                   else p != self.previous_parameters)
        fields, state = self.model.evaluate(p)
        rate = fields[0]
        raw, _, _, _, free = state
        weights = _trapz_weights(self.model.clock)
        count = len(self.plan)
        for index, (indices, core, destination, periodic) in enumerate(self.plan):
            check_cancelled()
            stale = bool(np.any(changed[indices]))
            if stale:
                self.tile_gradients[index] = None
            differentiate = need_gradient and self.tile_gradients[index] is None
            if not stale and not differentiate:
                self.reused_tiles += 1
                continue
            operator = self._operator(index, indices, core, periodic)
            try:
                middle = (index + (.5 if differentiate else 1.)) / count
                with measured_work_phase(index / count, middle):
                    hazard = operator.forward(rate[indices], record=differentiate)
                survival = np.exp(-hazard)
                if stale:
                    self.timing[destination] = weights @ survival + self.offset
                    self.sensitivity[destination] = np.einsum(
                        "t,tx,tx->x", weights, hazard, survival)
                    self.final_survival[destination] = survival[-1]
                self.forward_evaluations += 1
                if differentiate:
                    residual = np.where(
                        self.valid[destination], self.timing[destination] - self.observed[destination], 0.)
                    derivative = -weights[:, None] * survival * residual[None, :]
                    derivative *= 2. / (self.count * self.scale_loss)
                    with measured_work_phase(middle, (index + 1.) / count):
                        density_gradient = operator.backward(derivative, with_speed=False)[0]
                    # Match the general fitter's multiplication before adding
                    # overlapping source contributions to the global gradient.
                    self.tile_gradients[index] = (
                        density_gradient * raw[0, indices] * free[0, indices])
            finally:
                # Only immutable travel geometry survives between proposals.
                operator.release_working()
        self.previous_parameters = np.array(p, copy=True)
        if not np.all(eventual_sources(rate, self.dx, self.radius, self.periodic)):
            if not enforce_completion:
                raise ValueError("The kinetics allow no continuing initiation within the influence radius.")
            invalid = True
        else:
            invalid = enforce_completion and np.max(self.final_survival) > completion_tolerance
        if invalid:
            return dict(loss=np.inf, mse=np.inf, gradient=np.zeros(self.model.count))
        gradient = np.zeros(self.model.count)
        if need_gradient:
            for (indices, *_), contribution in zip(self.plan, self.tile_gradients):
                np.add.at(gradient, indices, contribution)
        prediction = self.timing.copy()
        residual = prediction - self.observed
        mse = float(np.sum(np.where(self.valid, residual, 0.) ** 2) / self.count)
        return dict(
            loss=mse / self.scale_loss, mse=mse, gradient=gradient,
            fitted=None, survival=self.final_survival[None, :].copy(),
            prediction=prediction, residual=residual, hazard=None,
            sensitivity=self.sensitivity.copy(), timing_prediction=prediction,
            positive_rate=bool(np.any(rate > 0.)), spatial_groups=None,
            backend="tiled_stationary_travel_primitive",
            gradient_ready=need_gradient,
            tiled_parameters=None if need_gradient else np.array(p, copy=True),
        )

    def public(self, p, *, project=True, order="C"):
        # Static outputs are one vector; exporting them needs no XT tile work.
        values, _ = self.model.evaluate(p, need_state=False)
        return self.model.public(values)

    def statistics(self):
        return dict(receiver_only_fitting=True,
                    local_forward_evaluations=self.forward_evaluations,
                    unchanged_tiles_reused=self.reused_tiles)
