"""Config discovery and the load/write facade.

A thin layer over :mod:`config.io`: find the file, read it through the default
reader, write it back atomically, and build the runtime config object.
"""

from __future__ import annotations

import os
from typing import Any

from llm_rosetta.api import paths

from .core import GatewayConfig
from .errors import RetiredConfigName
from .io import JsoncConfigIO


def search_paths() -> list[str]:
    """Return the config paths discovery tries, in order.

    One path: ``<ROOT>/config.jsonc``.  The legacy locations
    (``./config.jsonc``, ``~/.config/llm-rosetta-gateway/config.jsonc``,
    ``~/.llm-rosetta-gateway/config.jsonc``) are moved into the ROOT by the
    one-shot layout migration and are not searched afterwards.  An explicit
    ``--config`` still names any file.
    """
    return [str(paths.config_file())]


def load_config(path: str) -> dict[str, Any]:
    """Load a JSONC config file for use, with env-var substitution.

    The document comes back through the load-time maintenance steps
    (:class:`JsoncConfigIO`), so a caller gets the shape the current code
    expects rather than whatever was written to disk, however long ago.  A step
    that changed something writes the migrated document back and leaves a
    ``.pre-migration.bak`` beside it; a step that cannot run raises, and there
    is no config to serve.  Env-var placeholders are substituted *and* kept in
    the written-back copy, so a round-trip does not bake a secret into the file.

    The registry the steps ran belongs to the reader that ran them, which this
    one-shot call drops.  A caller that serves an admin surface wants it —
    :func:`load_gateway_config` is that caller's entry point.
    """
    return JsoncConfigIO().load(path)


def load_config_raw(path: str) -> dict[str, Any]:
    """Load a JSONC config file for editing, without env-var substitution.

    The same steps as :func:`load_config` run, for the same reason: a document
    that is about to be written back should be brought forward first.  Env-var
    placeholders are left as they are, so editing a config does not replace them
    with their values.
    """
    return JsoncConfigIO().load_raw(path)


def discover_config(explicit_path: str | None = None) -> str | None:
    """Find the first existing config file.

    If *explicit_path* is given, return it unconditionally (caller is
    responsible for handling missing files).  Otherwise search
    :func:`search_paths` in order and return the first hit, or ``None``.
    """
    if explicit_path is not None:
        return explicit_path
    for path in search_paths():
        if os.path.isfile(path):
            return path
    return None


def load_gateway_config(path: str) -> GatewayConfig:
    """Read a config document and build the config the gateway serves.

    The load-time steps run as part of the read, and the config carries the
    registry they ran — which is what the admin surface reports the config's
    maintenance from.  A retired name in the document raises
    :class:`~llm_rosetta_gateway.config.errors.RetiredConfigName` (a
    :class:`ValueError`) naming this file and the JSON path of the name.  That is the whole difference between this and
    ``GatewayConfig(load_config(path))``, which has run the steps without
    keeping any trace of them.
    """
    reader = JsoncConfigIO()
    # The migrated document is written back only once it has been accepted, so
    # a config that is refused for a retired name keeps its bytes.
    raw = reader.load(path, defer_write=True)
    try:
        config = GatewayConfig(
            raw, maintenance=reader.last_load_registry, config_path=path
        )
    except RetiredConfigName as exc:
        raise exc.located(path=path) from None
    reader.flush()
    return config
