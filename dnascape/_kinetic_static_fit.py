"""Exact receiver-only updates for spatial initiation with fixed spatial speed."""

from collections import OrderedDict

import numpy as np

from ._hazard_static import StationaryHazard
from ._kinetic_tail import eventual_sources
from ._kinetic_tiled import TiledKineticFit
from ._resources import ensure_capacity, working_bytes
from .utils import check_cancelled, measured_work_phase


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
        operator = StationaryHazard(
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
