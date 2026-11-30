"""The bounds of the tool calls the gateway runs for one request.

Parsed from the operator's ``mcp.exec`` config section and read by the executor
(``proxy/mcp_loop.py``).  It lives here, in the foundation layer, so the config
can parse it without importing the engine.  The rules and the reason for each
bound are in the executor's docstring (#1862, decision record 7271795156).
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any


@dataclass(frozen=True)
class ExecPolicy:
    """The bounds of one request's tool calls."""

    max_steps: int = 8
    total_time_s: float = 120.0
    call_time_s: float = 30.0
    result_bytes: int = 64 * 1024
    #: The most one server answer may hold.  Apart from ``result_bytes``: the
    #: model reads at most that much, but a doc page arrives as one answer far
    #: larger than the cap it is cut to, and the fetch's 1 MiB limit is the
    #: wrong bound for it.  ``concurrency`` of them can be in memory at once.
    response_bytes: int = 4 * 1024 * 1024
    total_result_bytes: int = 256 * 1024
    max_calls: int = 16
    concurrency: int = 4

    @classmethod
    def from_config(cls, raw: Any) -> ExecPolicy:
        """Parse ``mcp.exec``.

        Args:
            raw: The ``exec`` object, or ``None`` when the key is absent.

        Raises:
            ValueError: If it is not an object, names an unknown key, or holds
                a value that is not a positive number.
        """
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError(f"config: mcp.exec must be an object, got {raw!r}")
        known = {f.name: f for f in fields(cls)}
        unknown = set(raw) - set(known)
        if unknown:
            raise ValueError(
                f"config: mcp.exec has unknown key(s): {', '.join(sorted(unknown))}"
            )
        values: dict[str, Any] = {}
        for key, value in raw.items():
            ok = (
                isinstance(value, (int, float))
                and not isinstance(value, bool)
                and value > 0
            )
            if not ok:
                raise ValueError(
                    f"config: mcp.exec.{key} must be a positive number, got {value!r}"
                )
            values[key] = float(value) if known[key].type == "float" else int(value)
        return cls(**values)
