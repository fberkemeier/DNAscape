"""Rate-only adjoint for transport through a prescribed, nonuniform speed."""

import numpy as np

from ._hazard_transport import FastTransportHazard
from .utils import check_cancelled

_GAUSS = (0.5 - np.sqrt(3.0) / 6.0, 0.5 + np.sqrt(3.0) / 6.0)


class PrescribedTransport(FastTransportHazard):
    """Only interpolate the earlier times actually used at the radius."""

    def _shift_fields(self, potential, cumulative, labels, direction):
        if self._integer_cap:
            return super()._shift_fields(potential, cumulative, labels, direction)

        # At nonintegral radii the shifted potentials require limited cubic
        # interpolation. The (fixed) characteristic crossings determine
        # which rows enter it, independently of every proposed source.
        positions = self.x - direction * self.cap
        su = np.empty(0)
        if self.labelled:
            su = np.empty_like(labels)
            _, (lo, hi, w, _) = self._speed_sample(self.x, positions)
            for start in range(0, len(self.t), 32):
                check_cancelled()
                block = slice(start, start + 32)
                delta = labels[block] - self.x
                su[block] = positions + ((1. - w) * delta[:, lo] + w * delta[:, hi])

        if not hasattr(self, "_crossing_rows"):
            self._crossing_rows = {}
        if direction not in self._crossing_rows:
            used = np.zeros(len(self.t), dtype=bool)
            for k in range(1, len(self.t)):
                check_cancelled()
                lo, hi, _, _, active = self._root(k, labels, su, direction)
                if not np.any(active):
                    continue
                if not self.uniform_speed:
                    lo, hi = lo[active], hi[active]
                used[lo] = used[hi] = True
            self._crossing_rows[direction] = np.flatnonzero(used)
        sd = np.zeros_like(potential)
        for k in self._crossing_rows[direction]:
            check_cancelled()
            sd[k] = self._potential_sample(
                potential[k] - cumulative[k], positions, 0., direction,
                with_position=False, record=False,
            )[0]
        return su, sd

    def _field_pullback(self, dH, with_speed):
        return super()._field_pullback(
            dH, with_speed, shifted_rows=getattr(self, "_crossing_rows", None)
        )


class FixedSpeedTransport(PrescribedTransport):
    """Share interpolation geometry between proposals and their rate adjoints.

    For a fixed speed, departures and source interpolation weights do not
    depend on initiation. The cubic limiter does. Save just its exceptions
    for each proposal, so the reverse pass need not replay the forward pass.
    """

    def __init__(self, *args, differentiate_speed=False, **kwargs):
        if differentiate_speed:
            raise ValueError("Fixed transport only differentiates initiation.")
        super().__init__(*args, differentiate_speed=False, **kwargs)
        # Without a radius crossing the second cache would hold only
        # departures, which duplicate the plans. Pool both existing limits.
        if not self.capped:
            self._CACHE_BYTES *= 2
        self._index_dtype = np.int16 if self.n <= 32_760 else np.int32
        # On small grids native indices avoid repeated casting for gathers.
        if self.speed.strides[0] == 0 or self.speed.size * 180 <= self._CACHE_BYTES:
            self._index_dtype = np.intp
        self._fixed_steps = None
        self._representative = np.arange(len(self.t))
        # A spatial profile and a held final speed row both produce repeated
        # travel maps. Keep the first *pair* of equal rows as their shared key.
        if self.speed.strides[0] == 0:
            self._representative[1:] = 1
        else:
            previous_equal = False
            for k in range(1, len(self.t)):
                if k % 256 == 0:
                    check_cancelled()
                same = np.array_equal(self.speed[k], self.speed[k - 1])
                if same and previous_equal:
                    self._representative[k] = self._representative[k - 1]
                previous_equal = same

    def _cache_kinematics(self, key, value):
        # Cached stencils already contain everything needed for interpolating
        # the source and potential. Retain labels and roots only.
        if key[0] == "travel":
            return value
        return super()._cache_kinematics(key, value)

    def _steps(self):
        if self._fixed_steps is None:
            self._fixed_steps = super()._steps()
        return self._fixed_steps

    def _plan(self, k, dt, high, count, direction):
        row = self._representative[k]
        key = (row, dt, high, count, direction)
        cached = self._geometry_cache.get(key)
        if cached is not None:
            return cached
        departure = self._departure(row, dt, high, count, 0., direction)[0]
        u = departure / self.dx
        j = np.floor(u).astype(np.intp)
        f = u - j
        if self.periodic:
            linear = slice(None) if self.n < 4 else None
        else:
            left, right = u < 0., u >= self.n - 1
            np.clip(j, -1, self.n - 1, out=j)
            f[left] = np.clip(2. * (u[left] + .5), 0., 1.)
            f[right] = np.clip(2. * (u[right] - (self.n - 1)), 0., 1.)
            linear = np.flatnonzero((j < 1) | (j > self.n - 3))
            j = j.astype(self._index_dtype)
        sources = []
        for q in _GAUSS:
            position = self._departure(row, dt, high, count, q, direction)[0]
            coordinate = (position + .5 * self.dx) / self.dx
            if self.periodic:
                lower = np.floor(coordinate).astype(np.intp)
                weight = coordinate - lower
                turns = np.floor_divide(lower, self.n).astype(float)
                lower %= self.n
            else:
                np.clip(coordinate, 0., self.n, out=coordinate)
                lower = np.minimum(coordinate.astype(np.intp), self.n - 1)
                weight = coordinate - lower
                turns = None
            sources.append((high - (1. - q) / count, lower.astype(self._index_dtype), weight, turns))
        return self._cache_geometry(key, (j, f, linear, sources, departure if self.labelled else None, key))

    def _sample(self, values, total, plan, record):
        j, f, linear = plan[:3]
        if self.periodic:
            loc = j % self.n
            extended = np.empty(self.n + 3)
            extended[0], extended[1:-2] = values[-1] - total, values
            extended[-2] = values[0] + total
            extended[-1] = values[1] + total if self.n > 1 else values[0] + 2 * total
            a, b, c, d = (extended[loc + s] for s in (0, 1, 2, 3))
        else:
            # Two virtual cells at either end let us use one gather for
            # boundary and interior samples. The outer stencils are linear.
            extended = np.empty(self.n + 4)
            extended[:2], extended[2:-2], extended[-2:] = 0., values, total
            a, b, c, d = (extended[j + s] for s in (1, 2, 3, 4))
        c1 = (-2. * a - 3. * b + 6. * c - d) / 6.
        c2 = .5 * (a - 2. * b + c)
        c3 = (-a + 3. * b - 3. * c + d) / 6.
        result = b + f * (c1 + f * (c2 + f * c3))
        if linear is not None:
            result[linear] = b[linear] + f[linear] * (c[linear] - b[linear])
        low, high = np.minimum(b, c), np.maximum(b, c)
        limited = None
        if record:
            exceptions = np.flatnonzero((result < low) | (result > high))
            if exceptions.size:
                right = np.where(result[exceptions] < low[exceptions],
                                 b[exceptions] > c[exceptions], b[exceptions] < c[exceptions])
                limited = exceptions, right
        np.clip(result, low, high, out=result)
        if self.periodic:
            result += np.floor_divide(j, self.n) * total
        return result, limited

    def _advance(self, states, prefix, k, dt, high, middle, count):
        plus, minus, total, uplus, uminus = states
        result, labels, limits = [], [], []
        label_key = ("labels", k, dt, high, middle, count)
        cached_labels = self._kinematic_cache.get(label_key)
        record = self._tape is not None
        for direction, previous, old in ((1., plus, uplus), (-1., minus, uminus)):
            plan = self._plan(k, dt, high, count, direction)
            value, limited = self._sample(previous, total, plan, record)
            limits.append(limited)
            for weight, lower, f, turns in plan[3]:
                source = (prefix[0] if prefix.strides[0] == 0 else
                          (1. - weight) * prefix[k - 1] + weight * prefix[k])
                sampled = (1. - f) * source[lower] + f * source[lower + 1]
                if turns is not None:
                    sampled += turns * source[-1]
                value += .5 * dt * sampled
            result.append(value)
            if self.labelled and cached_labels is None:
                labels.append(self._label_sample(old, plan[4])[0])
        if self.labelled:
            labels = cached_labels or self._cache_kinematics(label_key, tuple(labels))
        if record:
            # Discard the previous potentials and labels held by the general
            # speed tape. Only the limiter choices enter the rate derivative.
            self._tape[-1] = (*self._tape[-1][:-1], limits)
        total += dt * ((1. - middle) * prefix[k - 1, -1] + middle * prefix[k, -1])
        return (result[0], result[1], total,
                labels[0] if labels else None, labels[1] if labels else None)

    def _scatter_weights(self, plan):
        key = ("weights", plan[5])
        cached = self._geometry_cache.get(key)
        if cached is not None:
            return cached
        _, f, linear = plan[:3]
        weights = (
            -f * (f - 1.) * (f - 2.) / 6.,
            (f + 1.) * (f - 1.) * (f - 2.) / 2.,
            -(f + 1.) * f * (f - 2.) / 2.,
            (f + 1.) * f * (f - 1.) / 6.,
        )
        if linear is not None:
            weights[0][linear] = weights[3][linear] = 0.
            weights[1][linear] = 1. - f[linear]
            weights[2][linear] = f[linear]
        if self._geometry_bytes + self.n * 32 < self._CACHE_BYTES:
            return self._cache_geometry(key, weights)
        return weights

    def _scatter(self, gradient, plan, limited):
        j = plan[0]
        base = None if self.periodic else j.astype(np.intp, copy=False) + 1
        result = np.zeros(self.n)
        total = 0.
        for offset, w in zip((-1, 0, 1, 2), self._scatter_weights(plan)):
            value = gradient * w
            if limited is not None:
                indices, right = limited
                value[indices] = gradient[indices] * (right == offset)
            if self.periodic:
                index = j + offset
                result += np.bincount(index % self.n, value, minlength=self.n)
                total += np.dot(value, np.floor_divide(index, self.n))
            else:
                # Offset all four scatters from the same base indices. Keep
                # the two virtual boundary cells outside the returned slice.
                accum = np.bincount(base, value, minlength=self.n + 1)
                start = 1 - offset
                lo, hi = max(0, start), min(self.n + 1, self.n + start)
                result[lo - start:hi - start] += accum[lo:hi]
                if offset > 0:
                    total += value[j >= self.n - offset].sum()
        return result, total

    def backward(self, dH, with_speed=False, *, with_rate=True):
        gp, gm, _, _, gc = self._field_pullback(dH, with_speed)
        zero = np.broadcast_to(0., self.speed.shape)
        if not with_rate:
            return zero, zero
        gradient = np.zeros_like(self._prefix)
        gplus, gminus, gtotal = np.zeros(self.n), np.zeros(self.n), 0.
        for k, output, dt, high, middle, count, limits in reversed(self._tape):
            check_cancelled()
            if output:
                gplus += gp[k]
                gminus += gm[k]
            gradient[k - 1, -1] += (1. - middle) * dt * gtotal
            gradient[k, -1] += middle * dt * gtotal
            for direction, value, limited in ((1., gplus, limits[0]), (-1., gminus, limits[1])):
                plan = self._plan(k, dt, high, count, direction)
                old, total = self._scatter(value, plan, limited)
                gtotal += total
                local = .5 * dt * value
                for weight, lower, f, turns in plan[3]:
                    ps = np.bincount(lower, local * (1. - f), minlength=self.n + 1)
                    ps[1:] += np.bincount(lower, local * f, minlength=self.n)
                    if turns is not None:
                        ps[-1] += np.dot(local, turns)
                    gradient[k - 1] += (1. - weight) * ps
                    gradient[k] += weight * ps
                if direction > 0:
                    gplus = old
                else:
                    gminus = old
        if self.capped:
            temporal = np.cumsum(gc[:0:-1], axis=0)[::-1] * (.5 * np.diff(self.t))[:, None]
            centres = np.zeros_like(gc)
            centres[:-1] += temporal
            centres[1:] += temporal
            gradient[:, :-1] += .5 * centres
            gradient[:, 1:] += .5 * centres
        return self.dx * np.cumsum(gradient[:, :0:-1], axis=1)[:, ::-1], zero
