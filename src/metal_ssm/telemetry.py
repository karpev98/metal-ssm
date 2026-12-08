"""Opt-in dispatch telemetry counters and unified-memory state accounting."""

from __future__ import annotations

import threading

from metal_ssm.config import get_config

__all__ = [
    "DispatchTelemetryKey",
    "MemoryLedger",
    "get_dispatch_telemetry",
    "get_memory_ledger",
    "get_memory_stats",
    "record_dispatch",
    "reset_dispatch_telemetry",
    "reset_memory_stats",
]

DispatchTelemetryKey = tuple[str, str, str, str, str, str, bool]

_telemetry_lock = threading.Lock()
_dispatch_counts: dict[DispatchTelemetryKey, int] = {}


def record_dispatch(
    *,
    op_name: str,
    pass_kind: str,
    framework: str,
    requested_tier: str,
    executed_tier: str,
    execution_path: str,
    cache_hit: bool,
) -> None:
    """Record a kernel dispatch event when ``METAL_SSM_PROFILE_DISPATCH=1`` is active."""
    if not get_config().profile_dispatch:
        return
    key: DispatchTelemetryKey = (
        op_name,
        pass_kind,
        framework,
        requested_tier,
        executed_tier,
        execution_path,
        bool(cache_hit),
    )
    with _telemetry_lock:
        _dispatch_counts[key] = _dispatch_counts.get(key, 0) + 1


def get_dispatch_telemetry() -> dict[DispatchTelemetryKey, int]:
    """Return a snapshot mapping 7-tuple dispatch keys to execution counts."""
    with _telemetry_lock:
        return dict(_dispatch_counts)


def reset_dispatch_telemetry() -> None:
    """Reset all recorded dispatch telemetry counters."""
    with _telemetry_lock:
        _dispatch_counts.clear()


class MemoryLedger:
    """Thread-safe byte accounting ledger for ``PrefixStateCache`` and training checkpoints."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._prefix_cache_bytes: int = 0
        self._training_checkpoint_bytes: int = 0
        self._peak_state_bytes: int = 0
        self._eviction_count: int = 0

    @property
    def prefix_cache_bytes(self) -> int:
        with self._lock:
            return self._prefix_cache_bytes

    @property
    def training_checkpoint_bytes(self) -> int:
        with self._lock:
            return self._training_checkpoint_bytes

    @property
    def peak_state_bytes(self) -> int:
        with self._lock:
            return self._peak_state_bytes

    @property
    def eviction_count(self) -> int:
        with self._lock:
            return self._eviction_count

    def update_prefix_cache(self, delta_bytes: int, *, evicted: bool = False) -> None:
        """Adjust tracked ``PrefixStateCache`` byte usage and update peak watermark."""
        with self._lock:
            self._prefix_cache_bytes = max(0, self._prefix_cache_bytes + int(delta_bytes))
            if evicted and delta_bytes < 0:
                self._eviction_count += 1
            total = self._prefix_cache_bytes + self._training_checkpoint_bytes
            self._peak_state_bytes = max(self._peak_state_bytes, total)

    def record_eviction(self, freed_bytes: int = 0, *, count: int = 1) -> None:
        """Record ``count`` cache evictions and subtract ``freed_bytes`` from prefix cache bytes."""
        with self._lock:
            if freed_bytes > 0:
                self._prefix_cache_bytes = max(0, self._prefix_cache_bytes - int(freed_bytes))
            if count > 0:
                self._eviction_count += int(count)

    def update_training_checkpoints(self, delta_bytes: int) -> None:
        """Adjust tracked training checkpoint byte usage and update peak watermark."""
        with self._lock:
            self._training_checkpoint_bytes = max(
                0, self._training_checkpoint_bytes + int(delta_bytes)
            )
            total = self._prefix_cache_bytes + self._training_checkpoint_bytes
            self._peak_state_bytes = max(self._peak_state_bytes, total)

    def snapshot(self) -> dict[str, int]:
        """Return a dictionary snapshot of current and peak unified-memory state bytes."""
        with self._lock:
            return {
                "prefix_cache_bytes": self._prefix_cache_bytes,
                "training_checkpoint_bytes": self._training_checkpoint_bytes,
                "peak_state_bytes": self._peak_state_bytes,
                "eviction_count": self._eviction_count,
            }

    def reset(self) -> None:
        """Reset all tracked byte counters and watermarks to zero."""
        with self._lock:
            self._prefix_cache_bytes = 0
            self._training_checkpoint_bytes = 0
            self._peak_state_bytes = 0
            self._eviction_count = 0


_default_ledger = MemoryLedger()


def get_memory_ledger() -> MemoryLedger:
    """Return the process-wide ``MemoryLedger`` instance."""
    return _default_ledger


def get_memory_stats() -> dict[str, int]:
    """Return current unified-memory state accounting stats."""
    return _default_ledger.snapshot()


def reset_memory_stats() -> None:
    """Reset the process-wide unified-memory state ledger."""
    _default_ledger.reset()
