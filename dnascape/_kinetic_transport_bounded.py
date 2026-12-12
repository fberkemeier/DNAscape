"""The existing kinetic transport and adjoint with nonresident time histories.

Only row storage changes. Characteristics, interpolation, finite-radius roots,
monotonicity corrections, objective and parameter derivatives are shared with
FastTransportHazard. All temporary files close on success, failure or cancel.
"""

import mmap
import shutil
import sys
import tempfile
from collections import OrderedDict
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar

import numpy as np

from ._hazard_transport import FastTransportHazard
from ._kinetic_bounded import BoundedTimingFit
from ._resources import MIB, ensure_capacity, working_bytes
from .utils import check_cancelled, report_measured_work

_TRANSPORT_LIFETIME = ContextVar("dnascape_transport_lifetime", default=None)


@contextmanager
def transport_lifetime():
    """Release retained tapes even when an interrupted fit stays in a traceback."""
    models = []
    token = _TRANSPORT_LIFETIME.set(models)
    try:
        yield
    finally:
        failed = sys.exc_info()[0] is not None
        cleanup_error = None
        try:
            for model in models:
                try:
                    model.release_working()
                except Exception as error:
                    cleanup_error = error
            if cleanup_error is not None and not failed:
                raise cleanup_error
        finally:
            _TRANSPORT_LIFETIME.reset(token)


class _HistoryPool:
    """One bounded cache shared by every history in an objective evaluation."""

    def __init__(self):
        self.limit = working_bytes(16 * MIB)
        self.resident_bytes = 0
        self.mapped_bytes = 0
        self.windows = OrderedDict()
        self.peak_bytes = 0

    def resident(self, size):
        # Small histories are faster in RAM. Leave at least half of the same
        # shared allowance for mapped windows of larger histories.
        if size <= 256 * 1024 and self.resident_bytes + size <= self.limit // 2:
            while self.windows and self.resident_bytes + self.mapped_bytes + size > self.limit:
                _, (old, cost) = self.windows.popitem(last=False)
                old._mmap.close()
                self.mapped_bytes -= cost
            self.resident_bytes += size
            self.peak_bytes = max(self.peak_bytes, self.resident_bytes + self.mapped_bytes)
            return True
        return False

    def window(self, history, chunk):
        key = history, chunk
        cached = self.windows.get(key)
        if cached is not None:
            self.windows.move_to_end(key)
            return cached[0]
        start = chunk * history.chunk_rows
        stop = min(start + history.chunk_rows, history.shape[0])
        offset = start * history.strides[0]
        size = (stop - start) * history.strides[0] + offset % mmap.ALLOCATIONGRANULARITY
        allowance = max(0, self.limit - self.resident_bytes)
        while self.windows and self.mapped_bytes + size > allowance:
            _, (old, cost) = self.windows.popitem(last=False)
            old._mmap.close()
            self.mapped_bytes -= cost
        value = np.memmap(history.handle, dtype=history.dtype, mode="r+", offset=offset,
                          shape=(stop - start, history.shape[1]))
        self.windows[key] = value, size
        self.mapped_bytes += size
        self.peak_bytes = max(self.peak_bytes, self.resident_bytes + self.mapped_bytes)
        return value

    def close(self):
        while self.windows:
            _, (value, _) = self.windows.popitem()
            value._mmap.close()
        self.mapped_bytes = 0


class _History:
    """Numeric history with copied rows and a bounded shared mapping window."""

    def __init__(self, owner, shape, dtype=float):
        self.shape, self.dtype = tuple(shape), np.dtype(dtype)
        self.strides = (self.shape[1] * self.dtype.itemsize, self.dtype.itemsize)
        self.handle = owner.enter_context(
            tempfile.TemporaryFile(prefix="dnascape-transport-", buffering=0)
        )
        size = int(np.prod(shape)) * self.dtype.itemsize
        self.handle.truncate(size)
        pool = getattr(owner, "_transport_history_pool", None)
        if pool is None:
            pool = owner._transport_history_pool = _HistoryPool()
        self.pool = pool
        # Closing all windows before any file handles also works on Windows.
        owner.callback(pool.close)
        self.data = np.zeros(self.shape, dtype=self.dtype) if pool.resident(size) else None
        self.closed = False
        owner.callback(self.close)
        # A single oversized row is unavoidable; every other mapping stays
        # below the global allowance, independent of the complete XT shape.
        self.chunk_rows = max(1, min(16, max(1, pool.limit // 8) // max(1, self.strides[0])))

    def close(self):
        if not self.closed:
            self.closed = True
            if self.data is not None:
                self.pool.resident_bytes -= self.data.nbytes
                self.data = None
            for key in list(self.pool.windows):
                if key[0] is self:
                    value, cost = self.pool.windows.pop(key)
                    value._mmap.close()
                    self.pool.mapped_bytes -= cost

    def _groups(self, rows):
        chunks = rows // self.chunk_rows
        order = np.argsort(chunks, kind="stable")
        breaks = np.r_[0, np.flatnonzero(np.diff(chunks[order])) + 1, len(order)]
        for start, stop in zip(breaks[:-1], breaks[1:]):
            if start == stop:
                continue
            selected = order[start:stop]
            chunk = int(chunks[selected[0]])
            yield selected, rows[selected] - chunk * self.chunk_rows, self.pool.window(self, chunk)

    def _points(self, first, tail):
        if len(tail) != 1:
            return None
        column = tail[0]
        if isinstance(first, (list, np.ndarray)) and isinstance(column, (list, np.ndarray)):
            rows, columns = np.broadcast_arrays(np.asarray(first), np.asarray(column))
            return rows, columns
        return None

    def __getitem__(self, key):
        if self.closed:
            raise ValueError("This temporary Mapping history is closed.")
        if self.data is not None:
            value = np.array(self.data[key], copy=True)
            return value[()] if value.ndim == 0 else value
        first, tail = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        if isinstance(first, (int, np.integer)):
            index = int(first) % self.shape[0]
            view = self.pool.window(self, index // self.chunk_rows)
            row = view[index % self.chunk_rows]
            result = np.array(row[tail] if tail else row, copy=True)
        elif (points := self._points(first, tail)) is not None:
            rows, columns = points
            result = np.empty(rows.shape, dtype=self.dtype)
            flat = result.ravel()
            columns = columns.ravel()
            for selected, local, view in self._groups(rows.ravel()):
                flat[selected] = view[local, columns[selected]]
        elif isinstance(first, slice) and first.step in (None, 1):
            start, stop, _ = first.indices(self.shape[0])
            result = np.empty((max(0, stop - start), self.shape[1]), dtype=self.dtype)
            row = start
            while row < stop:
                chunk = row // self.chunk_rows
                view = self.pool.window(self, chunk)
                end = min(stop, (chunk + 1) * self.chunk_rows)
                result[row-start:end-start] = view[row % self.chunk_rows:end - chunk*self.chunk_rows]
                row = end
            if tail:
                result = result[(slice(None), *tail)]
        else:
            raise IndexError("Unsupported Mapping history selection.")
        return result[()] if result.ndim == 0 else result

    def __setitem__(self, key, value):
        if self.closed:
            raise ValueError("This temporary Mapping history is closed.")
        if self.data is not None:
            self.data[key] = value
            return
        first, tail = (key[0], key[1:]) if isinstance(key, tuple) else (key, ())
        if isinstance(first, (int, np.integer)):
            index = int(first) % self.shape[0]
            view = self.pool.window(self, index // self.chunk_rows)
            local = index % self.chunk_rows
            view[(local, *tail) if tail else local] = value
        elif not tail and isinstance(first, slice) and first.step in (None, 1):
            start, stop, _ = first.indices(self.shape[0])
            self.write_rows(start, np.broadcast_to(value, (stop - start, self.shape[1])))
        else:
            raise IndexError("Unsupported Mapping history assignment.")

    def write_rows(self, start, values):
        if self.closed:
            raise ValueError("This temporary Mapping history is closed.")
        if self.data is not None:
            self.data[start:start + len(values)] = values
            return
        stop = start + len(values)
        while start < stop:
            chunk = start // self.chunk_rows
            end = min(stop, (chunk + 1) * self.chunk_rows)
            view = self.pool.window(self, chunk)
            view[start % self.chunk_rows:end - chunk*self.chunk_rows] = values[:end-start]
            values, start = values[end-start:], end

    def add_at(self, key, value):
        if self.closed:
            raise ValueError("This temporary Mapping history is closed.")
        if self.data is not None:
            np.add.at(self.data, key, value)
            return
        rows, columns = np.broadcast_arrays(*key)
        values = np.broadcast_to(value, rows.shape).ravel()
        columns = columns.ravel()
        for selected, local, view in self._groups(rows.ravel()):
            np.add.at(view, (local, columns[selected]), values[selected])


class _DiskTransport(FastTransportHazard):
    def __init__(self, owner, speed, clock, maximum, steps, dx, periodic, radius):
        self.owner, self.steps = owner, steps
        # Constructor validation needs the true travel upper bound, but must
        # not copy the complete speed history. Actual velocities remain in
        # the file and are read by the shared characteristic routines.
        super().__init__(
            np.broadcast_to(maximum[:, None], speed.shape),
            clock,
            dx,
            periodic,
            radius,
            uniform_speed=False,
        )
        self.speed = speed
        self._CACHE_BYTES = min(self._CACHE_BYTES, working_bytes(2 * MIB))
        self.backend = "disk_bounded_retarded_potential_transport"

    def _workspace_bytes(self, speed):
        return speed.shape[1] * 1024 + 16 * MIB

    def _steps(self):
        return self.steps

    def history(self, columns=None, dtype=float, rows=None):
        return _History(
            self.owner,
            (len(self.t) if rows is None else rows, self.n if columns is None else columns),
            dtype,
        )

    def _root(self, k, labels, shifted, direction):
        index = 0 if direction > 0 else 1
        if self._root_history is not None and self._root_ready[index, k]:
            row = self._root_history[index][k]
            return tuple(row[name] for name in ("lo", "hi", "weight", "denominator", "active"))
        value = super()._root(k, labels, shifted, direction)
        if self._root_history is not None:
            row = np.empty(self.n, dtype=self._root_history[index].dtype)
            for name, item in zip(row.dtype.names, value):
                row[name] = item
            self._root_history[index][k] = row
            self._root_ready[index, k] = True
        return value

    def forward(self, rate, record=False):
        nt, n = len(self.t), self.n
        # Radius crossings are part of the exact forward tape. Keeping them
        # on the same bounded store avoids repeating every binary search in
        # the accepted candidate's reverse pass.
        root_dtype = np.dtype([("lo", "i4"), ("hi", "i4"), ("weight", "f8"),
                               ("denominator", "f8"), ("active", "?")])
        self._root_history = (tuple(self.history(dtype=root_dtype) for _ in range(2))
                              if record and self.capped else None)
        self._root_ready = np.zeros((2, nt), dtype=bool)
        prefix = self.history(n + 1)
        for k in range(nt):
            check_cancelled()
            prefix[k] = np.r_[0.0, np.cumsum(rate[k]) * self.dx]
        plus, minus = self.history(), self.history()
        up, um = (self.history(), self.history()) if self.labelled else (None, None)
        if self.labelled:
            up[0] = um[0] = self.x
        states = (
            np.zeros(n),
            np.zeros(n),
            0.0,
            self.x if self.labelled else None,
            self.x if self.labelled else None,
        )
        old_states = (
            self.history(4 * n if self.labelled else 2 * n, rows=int(self.steps.sum()))
            if record
            else None
        )
        self._tape = []
        entry = 0
        for k, count in enumerate(self.steps, 1):
            check_cancelled()
            dt = (self.t[k] - self.t[k - 1]) / count
            for step in range(count):
                high, middle = (step + 1.0) / count, (step + 0.5) / count
                if record:
                    old_states[entry] = (
                        np.concatenate((states[0], states[1], *states[3:]))
                        if self.labelled
                        else np.r_[states[0], states[1]]
                    )
                    self._tape.append(
                        (k, step == count - 1, dt, high, middle, count, entry, states[2])
                    )
                    entry += 1
                states = self._advance(states, prefix, k, dt, high, middle, count)
            plus[k], minus[k] = states[:2]
            if self.labelled:
                up[k], um[k] = states[3:]
            report_measured_work(0.35 * k / max(1, nt - 1))
        cumulative, shifted = None, []
        if self.capped:
            cumulative = self.history()
            previous = 0.5 * (prefix[0, :-1] + prefix[0, 1:])
            total = np.zeros(n)
            for k in range(1, nt):
                current = 0.5 * (prefix[k, :-1] + prefix[k, 1:])
                total = total + 0.5 * (previous + current) * (self.t[k] - self.t[k - 1])
                cumulative[k], previous = total, current
            for direction, potential, labels in ((1.0, plus, up), (-1.0, minus, um)):
                su, sd = self.history(), self.history()
                positions = self.x - direction * self.cap
                indices = np.clip(
                    np.arange(n) - int(direction) * int(round(self.cap / self.dx)), 0, n - 1
                )
                for k in range(nt):
                    check_cancelled()
                    if self._integer_cap:
                        sd[k] = self._shift((potential[k] - cumulative[k])[None, :], direction)[0]
                        if self.labelled:
                            displacement = labels[k] - self.x
                            su[k] = positions + (
                                self._shift(displacement[None, :], direction)[0]
                                if self.periodic
                                else displacement[indices]
                            )
                    else:
                        sd[k] = self._potential_sample(
                            potential[k] - cumulative[k],
                            positions,
                            0.0,
                            direction,
                            with_position=False,
                            record=False,
                        )[0]
                        if self.labelled:
                            su[k] = self._label_sample(labels[k], positions)[0]
                shifted.append((su, sd))
        hazard, active, winner = (
            self.history(),
            self.history(dtype=bool),
            self.history(dtype=np.int32),
        )
        monotone, winning = np.zeros(n), np.zeros(n, dtype=np.int32)
        rows, correction = np.arange(n), 0.0
        for k in range(nt):
            check_cancelled()
            raw = minus[k] - plus[k]
            if self.capped and k:
                for j, (direction, labels) in enumerate(((1.0, up), (-1.0, um))):
                    su, sd = shifted[j]
                    lo, hi, weight, _, enabled = self._root(k, labels, su, direction)
                    raw += direction * np.where(
                        enabled, (1.0 - weight) * sd[lo, rows] + weight * sd[hi, rows], 0.0
                    )
            clipped = np.maximum(raw, 0.0)
            monotone = np.maximum(monotone, clipped)
            correction = max(correction, float(np.max(monotone - clipped)))
            winning = np.maximum(winning, np.where(clipped >= monotone, k, 0))
            hazard[k], active[k], winner[k] = monotone, raw > 0.0, winning
            report_measured_work(0.35 + 0.15 * k / max(1, nt - 1))
        self._prefix, self._active, self._winner = prefix, active, winner
        self._fields = plus, minus, up, um, cumulative, shifted
        self.old_states = old_states
        self.diagnostics["max_monotone_correction"] = correction
        return hazard

    def backward(self, derivative, with_speed=True, *, with_rate=False):
        if with_rate or not with_speed:
            raise ValueError("This bounded Mapping operator fits fork speed only.")
        nt, n = len(self.t), self.n
        plus, minus, up, um, cumulative, shifted = self._fields
        rows = np.arange(n)
        g = self.history()
        for k in range(nt):
            check_cancelled()
            g.add_at((self._winner[k], rows), derivative[k])
        gp, gm = self.history(), self.history()
        for k in range(nt):
            value = g[k] * self._active[k]
            gp[k], gm[k] = -value, value
            g[k] = value
        gu = [self.history(), self.history()] if self.labelled else [None, None]
        if self.capped:
            for j, (direction, potential, labels) in enumerate(
                ((1.0, plus, up), (-1.0, minus, um))
            ):
                su, sd = shifted[j]
                gsu, gsd = self.history(), self.history()
                for k in range(1, nt):
                    check_cancelled()
                    lo, hi, weight, denominator, enabled = self._root(k, labels, su, direction)
                    if not np.any(enabled):
                        continue
                    value = direction * g[k] * enabled
                    gsd.add_at((lo, rows), value * (1.0 - weight))
                    gsd.add_at((hi, rows), value * weight)
                    q = np.divide(
                        value * (sd[hi, rows] - sd[lo, rows]),
                        denominator,
                        out=np.zeros(n),
                        where=denominator != 0.0,
                    )
                    gu[j][k] += q
                    gsu.add_at((lo, rows), -q * (1.0 - weight))
                    gsu.add_at((hi, rows), -q * weight)
                positions = self.x - direction * self.cap
                for k in range(nt):
                    if self._integer_cap:
                        value = self._shift(gsd[k][None, :], direction, adjoint=True)[0]
                        (gp if direction > 0 else gm)[k] += value
                        if self.labelled:
                            gu[j][k] += self._shift(gsu[k][None, :], direction, adjoint=True)[0]
                    else:
                        _, sample = self._potential_sample(
                            potential[k] - cumulative[k],
                            positions,
                            0.0,
                            direction,
                            with_position=False,
                        )
                        (gp if direction > 0 else gm)[k] += self._potential_pullback(
                            gsd[k], sample, with_position=False
                        )[0]
                        if self.labelled:
                            _, label_record = self._label_sample(labels[k], positions)
                            gu[j][k] += self._label_pullback(gsu[k], label_record)[0]
        speed_gradient = self.history()
        gplus, gminus, gtotal = np.zeros(n), np.zeros(n), 0.0
        gup, gum = np.zeros(n), np.zeros(n)
        gauss = (0.5 - np.sqrt(3.0) / 6.0, 0.5 + np.sqrt(3.0) / 6.0)
        for index, (k, output, dt, high, _middle, count, entry, old_total) in enumerate(
            reversed(self._tape)
        ):
            check_cancelled()
            if output:
                gplus += gp[k]
                gminus += gm[k]
                if self.labelled:
                    gup += gu[0][k]
                    gum += gu[1][k]
            previous = self.old_states[entry].reshape(-1, n)
            previous_total = gtotal
            left_gradient, right_gradient = np.zeros(n), np.zeros(n)
            for direction in (1.0, -1.0):
                departure, travel_record = self._departure(k, dt, high, count, 0.0, direction)
                old = previous[0 if direction > 0 else 1]
                value = gplus if direction > 0 else gminus
                _, sample = self._potential_sample(
                    old, departure, old_total, direction, with_position=True
                )
                gold, gb, gd = self._potential_pullback(value, sample, with_position=True)
                previous_total += gb
                if self.labelled:
                    _, label_record = self._label_sample(
                        previous[2 if direction > 0 else 3], departure
                    )
                    glu, gdu = self._label_pullback(gup if direction > 0 else gum, label_record)
                    gd += gdu
                    if direction > 0:
                        gup = glu
                    else:
                        gum = glu
                velocity, weight_velocity = self._travel_pullback(gd, travel_record)
                left_gradient += (1.0 - weight_velocity) * velocity
                right_gradient += weight_velocity * velocity
                for q in gauss:
                    position, source_travel = self._departure(k, dt, high, count, q, direction)
                    weight = high - (1.0 - q) / count
                    source = (1.0 - weight) * self._prefix[k - 1] + weight * self._prefix[k]
                    gs = 0.5 * dt * value * self._source_slope(source, position)
                    velocity, weight_velocity = self._travel_pullback(gs, source_travel)
                    left_gradient += (1.0 - weight_velocity) * velocity
                    right_gradient += weight_velocity * velocity
                if direction > 0:
                    gplus = gold
                else:
                    gminus = gold
            speed_gradient[k - 1] += left_gradient
            speed_gradient[k] += right_gradient
            gtotal = previous_total
            report_measured_work(0.5 + 0.5 * (index + 1) / len(self._tape))
        return None, speed_gradient


class _TransportState:
    """Own one candidate tape, including cleanup when an exception retains its result."""

    def __init__(self, files, operator, hazard, block):
        self.files, self.operator, self.hazard, self.block = files, operator, hazard, block

    @property
    def closed(self):
        return self.files is None

    def close(self):
        if self.files is not None:
            files = self.files
            self.files, self.operator, self.hazard = None, None, None
            files.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


class DiskTransportTiming(BoundedTimingFit):
    """Fit spatial/space-time speed with native grids and bounded resident RAM."""

    def __init__(self, *args, supplied, native_clock, dt):
        super().__init__(*args)
        self.supplied, self.native_clock, self.dt = supplied, native_clock, dt
        self.pending = None
        lifetime = _TRANSPORT_LIFETIME.get()
        if lifetime is not None:
            lifetime.append(self)
        ensure_capacity(32 * MIB + self.model.n * 4096, "Preparing bounded Mapping transport")
        required = self.model.n * len(self.model.clock) * 320
        free = shutil.disk_usage(tempfile.gettempdir()).free
        if required > max(0, free - 64 * MIB):
            raise ValueError(
                f"This Mapping needs about {required / MIB:.0f} MiB of temporary disk space; "
                f"{free / MIB:.0f} MiB is available. Free space on the temporary drive "
                "or choose a smaller region."
            )

    def source(self, p):
        from ._kinetic_fit import _supplied_on_clock

        return _supplied_on_clock(
            self.supplied, self.model.clock, self.native_clock, self.model.n,
            self.dt, "initiation_rate",
        )

    def release_working(self):
        if self.pending is not None:
            state, self.pending = self.pending, None
            state.close()

    def evaluate_retaining(self, p, need_gradient, *, retain_gradient=True):
        return self.evaluate(p, need_gradient, retain_gradient=retain_gradient)

    def evaluate(self, p, need_gradient, *, retain_gradient=True):
        # A rejected proposal can never be accepted later. Keep only the
        # latest candidate, and close it before allocating its replacement.
        self.release_working()
        n, clock = self.model.n, self.model.clock
        nt = len(clock)
        block = max(1, min(16, working_bytes(8 * MIB) // max(1, n * 80)))
        fixed = self.source(p)
        files = ExitStack()
        try:
            speed = _History(files, (nt, n))
            maximum, steps = np.empty(nt), np.ones(nt - 1, dtype=int)
            previous = None
            for start in range(0, nt, block):
                _, fitted, _ = self.fields(p, start, start + block, need_state=False)
                stop = min(start + block, nt)
                speed[start:stop] = fitted
                maximum[start:stop] = np.max(fitted, axis=1)
                for row, value in enumerate(fitted, start):
                    if previous is not None:
                        steps[row - 1] = max(
                            1,
                            int(np.ceil(2.0 * np.max(np.abs(value - previous) / (value + previous)))),
                        )
                    previous = value.copy()
                del fitted
            operator = _DiskTransport(
                files, speed, clock, maximum, steps, self.dx, self.periodic, self.radius
            )
            hazard = operator.forward(fixed, record=need_gradient or retain_gradient)
            prediction, sensitivity = np.full(n, self.offset), np.zeros(n)
            for k in range(nt):
                check_cancelled()
                value = hazard[k]
                survival = np.exp(-value)
                prediction += self.weights[k] * survival
                sensitivity += self.weights[k] * value * survival
            state = _TransportState(files, operator, hazard, block)
            result = self.result(p, prediction, survival, sensitivity, operator.backend, state)
            self.pending = state
            if need_gradient:
                self.complete(result)
            elif not retain_gradient:
                result.pop("bounded_state")
                self.release_working()
            return result
        except BaseException:
            self.release_working()
            files.close()
            raise

    def adjoint(self, p, result, state):
        if state is None or state.closed:
            # This only applies to external callers keeping an older rejected
            # result; ordinary line search always consumes the latest tape.
            return self.evaluate(p, True)["gradient"]
        try:
            files, operator, hazard, block = state.files, state.operator, state.hazard, state.block
            n, nt = self.model.n, len(self.model.clock)
            residual = np.where(self.valid, result["residual"], 0.0) * (
                2.0 / (self.count * self.scale)
            )
            derivative = _History(files, (nt, n))
            for k in range(nt):
                check_cancelled()
                derivative[k] = -self.weights[k] * np.exp(-hazard[k]) * residual
            _, speed_gradient = operator.backward(derivative)
            gradient = np.zeros(self.model.count)
            for start in range(0, nt, block):
                local, _, model_state = self.fields(p, start, start + block)
                gradient += local.gradient(speed_gradient[start:start + block], p, model_state)
            return gradient
        finally:
            state.close()
            if self.pending is state:
                self.pending = None
