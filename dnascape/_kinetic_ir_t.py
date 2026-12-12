"""Initiation-only adjoints for a prescribed, spatially uniform speed."""

import math

import numpy as np
from scipy.fft import irfft, rfft

from ._hazard_stationary_source import StationarySourceHazard
from ._hazard_uniform import UniformKineticsHazard
from ._kinetic_ir_xt import PrescribedTransport
from .utils import check_cancelled, report_measured_work


class TemporalTransport(PrescribedTransport):
    """Apply uniform translations with slices instead of per-cell scatter maps.

    Every characteristic departs the same fractional number of bins from its
    receiver. The translated cubic has one stencil for all interior receivers.
    Keep the limiter decisions for the transpose, including the two half cells
    at the ends of an open region. Radius crossings still use the parent solver.
    """

    def _departure(self, k, dt, high, count, q, direction, *, with_derivative=True):
        if self._reference:
            return super()._departure(k, dt, high, count, q, direction, with_derivative=with_derivative)
        weight = high - .5 * (1. - q) / count
        speed = (1. - weight) * self.speed[k - 1, 0] + weight * self.speed[k, 0]
        return -direction * dt * (1. - q) * speed / self.dx, None

    def _translate(self, field, shift, total, left=0.):
        n = self.n
        if self.periodic:
            turns, j = divmod(shift, n)
            out = np.empty(n)
            out[:n - j] = field[j:] + turns * total
            out[n - j:] = field[:j] + (turns + 1) * total
        elif shift < 0:
            j = min(n, -shift)
            out = np.empty(n)
            out[:j] = 0.
            out[j:] = field[:n - j]
            if -shift <= n:
                out[j - 1] = left
        elif shift > 0:
            j = min(n, shift)
            out = np.empty(n)
            out[:n - j] = field[j:]
            out[n - j:] = total
        else:
            return field
        return out

    def _transpose(self, g, shift):
        n = self.n
        if self.periodic:
            turns, j = divmod(shift, n)
            out = np.empty(n)
            out[j:] = g[:n - j]
            out[:j] = g[n - j:]
            return out, turns * g.sum() + g[n - j:].sum()
        if shift < 0:
            j = min(n, -shift)
            out = np.zeros(n)
            out[:n - j] = g[j:]
            return out, 0.
        if shift > 0:
            j = min(n, shift)
            out = np.zeros(n)
            out[j:] = g[:n - j]
            return out, g[n - j:].sum()
        return g, 0.

    def _source_sample(self, prefix, positions, **kwargs):
        if self._reference:
            return super()._source_sample(prefix, positions, **kwargs)
        shift = math.floor(positions + .5)
        f = positions + .5 - shift
        if self._reverse:
            return None, (shift, f)
        values = (1. - f) * prefix[:-1] + f * prefix[1:]
        return self._translate(values, shift, prefix[-1]), None

    def _source_pullback(self, gradient, record, *, with_position=True):
        if self._reference:
            return super()._source_pullback(gradient, record, with_position=with_position)
        shift, f = record
        g, total = self._transpose(gradient, shift)
        result = np.empty(self.n + 1)
        result[:-1] = (1. - f) * g
        result[-1] = total
        result[1:] += f * g
        return result, None

    def _potential_sample(self, values, positions, total, direction, *, with_position=True, record=True):
        # Nonintegral radius corrections request arbitrary receiver positions.
        if isinstance(positions, np.ndarray):
            return super()._potential_sample(values, positions, total, direction,
                                             with_position=with_position, record=record)
        shift = math.floor(positions)
        f = positions - shift
        if self._reverse:
            # Parent walks time backwards, with the positive departure first.
            if direction > 0:
                self._cursor -= 2
            return None, (shift, f, self._limits[self._cursor + int(direction < 0)])
        n = self.n
        if self.periodic:
            extended = np.empty(n + 3)
            extended[0] = values[-1] - total
            extended[1:n + 1] = values
            extended[n + 1:] = values[:2] + total
            out = np.empty(n)
            inside = out
        else:
            extended = values
            out = np.empty(n)
            out[0] = values[0] + f * (values[1] - values[0])
            out[-2] = values[-2] + f * (values[-1] - values[-2])
            out[-1] = values[-1] + min(1., 2. * f) * (total - values[-1])
            inside = out[1:-2]
        a, b, c, d = extended[:-3], extended[1:-2], extended[2:-1], extended[3:]
        c1 = (-2. * a - 3. * b + 6. * c - d) / 6.
        c2 = .5 * (a - 2. * b + c)
        c3 = (-a + 3. * b - 3. * c + d) / 6.
        inside[:] = b + f * (c1 + f * (c2 + f * c3))
        lo, hi = np.minimum(b, c), np.maximum(b, c)
        if self._record:
            limited = np.flatnonzero((inside < lo) | (inside > hi))
            choice = None
            if limited.size:
                lower = inside[limited] < lo[limited]
                left = np.where(lower, b[limited] <= c[limited], b[limited] >= c[limited])
                choice = limited, left
            self._limits.append(choice)
        np.clip(inside, lo, hi, out=inside)
        return self._translate(out, shift, total, max(0., 2. * f - 1.) * values[0]), None

    def _potential_pullback(self, gradient, record, *, with_position=True):
        if len(record) != 3:
            return super()._potential_pullback(gradient, record, with_position=with_position)
        shift, f, choice = record
        g, total = self._transpose(gradient, shift)
        if self.periodic:
            out = np.zeros(self.n + 3)
            inside = g
        else:
            out = np.zeros(self.n)
            inside = g[1:-2]
            if -self.n <= shift < 0:
                out[0] += max(0., 2. * f - 1.) * gradient[-shift - 1]
            out[0] += (1. - f) * g[0]
            out[1] += f * g[0]
            out[-2] += (1. - f) * g[-2]
            out[-1] += f * g[-2] + (1. - min(1., 2. * f)) * g[-1]
            total += min(1., 2. * f) * g[-1]
        if choice is not None:
            limited, left = choice
            inside = inside.copy()
            out[1:-2][limited[left]] += inside[limited[left]]
            out[2:-1][limited[~left]] += inside[limited[~left]]
            inside[limited] = 0.
        out[:-3] += (-f * (f - 1.) * (f - 2.) / 6.) * inside
        out[1:-2] += ((f + 1.) * (f - 1.) * (f - 2.) / 2.) * inside
        out[2:-1] += (-(f + 1.) * f * (f - 2.) / 2.) * inside
        out[3:] += ((f + 1.) * f * (f - 1.) / 6.) * inside
        if self.periodic:
            out[-3] += out[0]
            out[1:3] += out[-2:]
            total += out[-2] + out[-1] - out[0]
            out = out[1:-2]
        return out, total, None

    def forward(self, rate_tx, record=False):
        # At a flat, empty interval the limiter and monotonicity tests may
        # tie to round-off. Preserve the reference arithmetic for sparse or
        # near-empty regions, including masked profiles and delayed onsets.
        self._reference = (self.n < 4 or not self.uniform_speed or
                           np.any(rate_tx.min(axis=1) <= 1e-8 * rate_tx.max(axis=1)))
        self._reverse = False
        self._record = record
        self._limits = []
        return super().forward(rate_tx, record=record)

    def backward(self, dH, with_speed=False, *, with_rate=True):
        self._reverse = True
        self._cursor = len(self._limits)
        try:
            return super().backward(dH, with_speed=with_speed, with_rate=with_rate)
        finally:
            self._reverse = False


class TemporalUniform(UniformKineticsHazard):
    """Reuse the two source weights at each fixed travel-clock crossing."""

    def _prepare(self):
        v = self.speed[:, 0]
        travel = np.r_[0., np.cumsum(.5 * (v[:-1] + v[1:]) * self.dt)]
        self.travel = travel
        delta = self.distances - travel[:, None]
        z = np.maximum(-delta, 0.)
        index = np.clip(np.searchsorted(travel, z, side="right") - 1, 0, len(self.dt) - 1)
        offset = z - travel[index]
        vl = v[index]
        slope = (v[index + 1] - vl) / self.dt[index]
        root = np.sqrt(np.maximum(vl ** 2 + 2. * slope * offset, 0.))
        s = np.clip(2. * offset / (vl + root), 0., self.dt[index])
        a0, a1, c0, c1, e0, e1 = self._moments(index, s)
        # G = D(t)A(t)-B(t) + (d-D(t))A(sigma)+B(sigma). Combine the
        # fractional-interval terms in A and B into two linear coefficients.
        self.index, self.delta = index, delta
        self.l0 = (delta + travel[index]) * a0 + vl * c0 + slope * e0
        self.l1 = (delta + travel[index]) * a1 + vl * c1 + slope * e1
        a0, a1, c0, c1, e0, e1 = self._moments(np.arange(len(self.dt)), self.dt)
        slope = np.diff(v) / self.dt
        self.b0 = travel[:-1] * a0 + v[:-1] * c0 + slope * e0
        self.b1 = travel[:-1] * a1 + v[:-1] * c1 + slope * e1

    def forward(self, rate_tx, record=False):
        check_cancelled()
        if len(self.t) == 1 or self.groups is None and self.n > 1:
            return super().forward(rate_tx, record=record)
        if not record and rate_tx.strides[0] == 0:
            # A scalar fit needs the unit response just once. Its one-sided
            # integral is J(t) - J(sigma), without a separate adjoint tape.
            op = StationarySourceHazard(self.speed, self.t, self.dx, differentiate_speed=False)
            op._prepare_primitives()
            G = op.J[:, None] - op._primitive(op.travel[:, None] - self.distances)[0]
            result = G[:, self.left] + G[:, self.right]
            result *= rate_tx[0, 0]
            report_measured_work(1.)
            return np.maximum(result, 0., out=result)
        if not hasattr(self, "travel"):
            self._prepare()
        rate = rate_tx[:, 0]
        A = np.r_[0., np.cumsum(.5 * self.dt * (rate[:-1] + rate[1:]))]
        B = np.r_[0., np.cumsum(self.b0 * rate[:-1] + self.b1 * rate[1:])]
        report_measured_work(.5)
        G = (self.travel * A - B)[:, None] + self.delta * A[self.index] + B[self.index]
        G += self.l0 * rate[self.index] + self.l1 * rate[self.index + 1]
        result = G[:, self.left] + G[:, self.right]
        result[0] = 0.
        np.maximum(result, 0., out=result)
        report_measured_work(1.)
        return result

    def backward(self, dH, with_speed=False):
        check_cancelled()
        nt = len(self.t)
        if nt == 1 or self.groups is None and self.n > 1:
            return super().backward(dH, with_speed=with_speed)
        # The short (left) distances are consecutive. The far distances are
        # a repeated interior endpoint, then the reversed remaining entries.
        q = np.zeros((nt, len(self.distances)))
        q[:, self.left] = dH
        last = self.right[0]
        count = np.count_nonzero(self.right == last)
        q[:, last] += np.sum(dH[:, :count], axis=1)
        q[:, self.right[count:]] += dH[:, count:]
        q[0] = 0.
        k = self.index.ravel()
        total = q.sum(axis=1)
        ga = self.travel * total + np.bincount(k, (self.delta * q).ravel(), minlength=nt)
        gb = -total + np.bincount(k, q.ravel(), minlength=nt)
        ga = .5 * self.dt * np.cumsum(ga[:0:-1])[::-1]
        gb = np.cumsum(gb[:0:-1])[::-1]
        gi = np.bincount(k, (self.l0 * q).ravel(), minlength=nt)
        gi[1:] += np.bincount(k, (self.l1 * q).ravel(), minlength=nt - 1)
        gi[:-1] += ga + self.b0 * gb
        gi[1:] += ga + self.b1 * gb
        return gi[:, None], None


class TemporalStationary(StationarySourceHazard):
    """Cache a real-valued, even kernel and reduce its adjoint over time."""

    def _kernel(self):
        if self._spectrum is not None:
            return
        from ._resources import ensure_capacity

        self._prepare_primitives()
        self.workers = 2 if self.n * len(self.t) >= 250_000 else 1
        edges = self._cell_edges()
        columns = self.length // 2 + 1
        ensure_capacity(len(self.t) * columns * 8 + min(16, len(self.t)) *
                        (self.length * 24 + len(edges) * 160), "Building the mapping convolution")
        spectrum = np.empty((len(self.t), columns))
        for start in range(0, len(self.t), 16):
            check_cancelled()
            selected = slice(start, start + 16)
            travel = self.travel[selected, None]
            # Cells outside the furthest cone in this block contribute zero.
            end = min(len(edges), np.searchsorted(edges, travel[-1, 0]) + 1)
            values = self._primitive(travel - edges[:end])[0]
            ring = np.maximum(values[:, :-1] - values[:, 1:], 0.)
            width = ring.shape[1]
            kernel = np.zeros((len(ring), self.length))
            kernel[:, :width] = ring
            kernel[:, 0] *= 2.
            if width > 1:
                kernel[:, -width + 1:] += ring[:, :0:-1]
            spectrum[selected] = rfft(kernel, axis=1).real
        self._spectrum = spectrum

    def forward(self, rate, record=False):
        check_cancelled()
        self._kernel()
        report_measured_work(.3)
        rate = np.asarray(rate, dtype=float)
        if rate.shape != self.speed.shape or rate.strides[0] != 0 and np.any(rate != rate[:1]):
            raise ValueError("Initiation must be stationary in time and match the speed grid.")
        source = rate[0]
        if np.any(~np.isfinite(source)) or np.any(source < 0):
            raise ValueError("Stationary initiation must be a non-negative spatial vector.")
        spectrum = rfft(source, n=self.length)
        result = irfft(self._spectrum * spectrum, n=self.length, axis=1,
                       workers=self.workers, overwrite_x=True)[:, :self.n]
        check_cancelled()
        self._state = (spectrum, result > 0.) if record else None
        np.maximum(result, 0., out=result)
        report_measured_work(1.)
        return result

    def backward(self, gradient, with_speed=False, *, with_rate=True, reduce_speed=False):
        check_cancelled()
        if self._state is None:
            raise RuntimeError("Record a prediction before differentiating it.")
        _, active = self._state
        g = rfft(gradient * active, n=self.length, axis=1, workers=self.workers)
        spectrum = np.einsum("tf,tf->f", g, self._spectrum)
        return irfft(spectrum, n=self.length)[None, :self.n], None
