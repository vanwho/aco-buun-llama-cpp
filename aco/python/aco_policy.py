"""Optional ctypes binding for the standalone ACO v1 shared library.

Use one synchronous call per host snapshot or expanded selection. For example,

    import ctypes as ct
    from aco_policy import Binding, Page, Plan, PolicyLibrary, Selection, Snapshot, Status

    policy = PolicyLibrary("/opt/aco/lib/libaco_policy.so")
    pages = (Page * 2)(Page(id=10), Page(id=20))
    snapshot = Snapshot(epoch=1, pages=pages, capacity_pages=1, write_id=20)
    plan = Plan(target=(ct.c_uint64 * 1)(), victims=(ct.c_uint64 * 2)())
    if policy.plan_dense(snapshot, plan) == Status.OK:
        print(plan.epoch, plan.target[:plan.target_count])

    selected = (Selection * 2)(Selection(7, 0), Selection(0, -1))
    bindings = (Binding * 1)(Binding(7, -1, 0))
    refs = (ct.c_int32 * 2)()
    if policy.resolve_rows(selected, bindings, refs, hot_rows=0, cold_rows=1) == Status.OK:
        print(refs[:])  # [-2, -1]

Use (Page * n).from_buffer(storage) for an aligned, native-layout host
buffer without copying. Keep all buffers disjoint and stable during a call.
ctypes releases the GIL. Validate record fields before assignment because
ctypes narrows integers to the field width. Set absent slots explicitly to -1.
Invalid buffer descriptors raise Python exceptions. Native errors are returned
as Status values. Consume outputs only on OK, except for counts on NO_SPACE.
"""

import ctypes as ct
from dataclasses import dataclass, field
from enum import IntEnum, IntFlag
from operator import index
from pathlib import Path

__all__ = [
    "Binding", "Page", "PageFlags", "Plan", "PolicyLibrary", "Selection", "Snapshot", "Status",
]


class Status(IntEnum):
    OK = 0
    INVALID = 1
    PIN_OVERFLOW = 2
    NO_SPACE = 3
    STALE = 4
    MISSING_ROW = 5
    UNAVAILABLE = 6


class PageFlags(IntFlag):
    RESIDENT = 1 << 0
    PREVIOUS = 1 << 1
    OBSERVED = 1 << 2
    RECENT = 1 << 3
    STRUCTURE = 1 << 4
    PINNED = 1 << 5


# Native alignment and field order must match aco/include/aco.h.
class Page(ct.Structure):
    _fields_ = [
        ("id", ct.c_uint64),
        ("age", ct.c_uint64), ("recency", ct.c_uint64),
        ("attention_ema", ct.c_uint64), ("recent_peak", ct.c_uint64),
        ("reuse_count", ct.c_uint64), ("dirty_cost", ct.c_uint64),
        ("fault_cost", ct.c_uint64),
        ("flags", ct.c_uint32), ("reserved", ct.c_uint32),
    ]


class Selection(ct.Structure):
    _fields_ = [
        ("generation", ct.c_uint64), ("index", ct.c_int32), ("reserved", ct.c_uint32),
    ]


class Binding(ct.Structure):
    _fields_ = [
        ("generation", ct.c_uint64), ("hot", ct.c_int32), ("cold", ct.c_int32),
    ]


class _Snapshot(ct.Structure):
    _fields_ = [
        ("epoch", ct.c_uint64), ("write_id", ct.c_uint64),
        ("pages", ct.POINTER(Page)),
        ("page_count", ct.c_uint32), ("capacity_pages", ct.c_uint32),
        ("summary_ids", ct.POINTER(ct.c_uint64)),
        ("exploration_ids", ct.POINTER(ct.c_uint64)),
        ("summary_count", ct.c_uint32), ("exploration_count", ct.c_uint32),
    ]


class _Plan(ct.Structure):
    _fields_ = [
        ("target", ct.POINTER(ct.c_uint64)), ("victims", ct.POINTER(ct.c_uint64)),
        ("target_capacity", ct.c_uint32), ("victim_capacity", ct.c_uint32),
        ("target_count", ct.c_uint32), ("victim_count", ct.c_uint32),
        ("epoch", ct.c_uint64),
    ]


@dataclass(frozen=True)
class Snapshot:
    """One generation of one request and layer or allocation group."""

    epoch: int
    pages: ct.Array
    capacity_pages: int
    write_id: int = 0
    summary_ids: ct.Array = field(default_factory=ct.c_uint64 * 0)
    exploration_ids: ct.Array = field(default_factory=ct.c_uint64 * 0)


@dataclass
class Plan:
    """Caller-owned uint64 output arrays. NO_SPACE reports required counts."""

    target: ct.Array
    victims: ct.Array
    target_count: int = field(init=False, default=0)
    victim_count: int = field(init=False, default=0)
    epoch: int = field(init=False, default=0)


def _uint(value: int, bits: int = 32) -> int:
    value = index(value)
    if not 0 <= value < 1 << bits:
        raise OverflowError(f"value outside uint{bits} range")
    return value


def _counts(*buffers: tuple[ct.Array, type]) -> list[int]:
    """Validate buffer descriptors in constant time with respect to row count."""
    counts = []
    spans = []
    for array, item_type in buffers:
        if not isinstance(array, ct.Array) or type(array)._type_ is not item_type:
            raise TypeError(f"expected a ctypes array of {item_type.__name__}")
        counts.append(_uint(len(array)))
        if not counts[-1]:
            continue
        start = ct.addressof(array)
        if start % ct.alignment(item_type):
            raise ValueError("unaligned ACO buffer")
        end = start + ct.sizeof(array)
        if any(start < high and end > low for low, high in spans):
            raise ValueError("overlapping ACO buffers")
        spans.append((start, end))
    return counts


class PolicyLibrary:
    """Load a specific shared library exporting both v1 C functions."""

    def __init__(self, path: str | Path):
        self._lib = ct.CDLL(str(Path(path).resolve(strict=True)))
        self._plan = self._lib.aco_plan_dense_v1
        self._plan.argtypes = [ct.POINTER(_Snapshot), ct.POINTER(_Plan)]
        self._plan.restype = ct.c_int32
        self._resolve = self._lib.aco_resolve_rows_v1
        self._resolve.argtypes = [
            ct.POINTER(Selection), ct.c_uint32, ct.POINTER(Binding), ct.c_uint32,
            ct.c_uint32, ct.c_uint32, ct.POINTER(ct.c_int32),
        ]
        self._resolve.restype = ct.c_int32

    def plan_dense(self, snapshot: Snapshot, plan: Plan) -> Status:
        """Check the returned epoch against live ownership before committing."""
        target_ids, victim_ids = plan.target, plan.victims
        pages, summaries, exploration, targets, victims = _counts(
            (snapshot.pages, Page), (snapshot.summary_ids, ct.c_uint64),
            (snapshot.exploration_ids, ct.c_uint64),
            (target_ids, ct.c_uint64), (victim_ids, ct.c_uint64),
        )
        source = _Snapshot(
            _uint(snapshot.epoch, 64), _uint(snapshot.write_id, 64),
            snapshot.pages, pages, _uint(snapshot.capacity_pages),
            snapshot.summary_ids, snapshot.exploration_ids, summaries, exploration,
        )
        result = _Plan(target_ids, victim_ids, targets, victims)
        status = Status(self._plan(ct.byref(source), ct.byref(result)))
        plan.target_count = result.target_count
        plan.victim_count = result.victim_count
        plan.epoch = result.epoch
        return status

    def resolve_rows(self, selected: ct.Array, bindings: ct.Array, refs: ct.Array,
                     *, hot_rows: int, cold_rows: int) -> Status:
        """Resolve a complete host selection into signed int32 row references."""
        count, binding_count, capacity = _counts(
            (selected, Selection), (bindings, Binding), (refs, ct.c_int32),
        )
        if capacity < count:
            raise ValueError("refs must hold every selection")
        return Status(self._resolve(
            selected, count, bindings, binding_count, _uint(hot_rows), _uint(cold_rows), refs,
        ))
