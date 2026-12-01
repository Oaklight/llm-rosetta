"""The top-level ``mcp`` section: operator-only fetch and exec settings.

``mcp.fetch.allow_hosts`` names the hosts and networks exempt from the public
address rule when the gateway fetches ``tools/list`` from a URL a client chose.
``mcp.exec`` bounds the tool calls the gateway runs for one request.  Neither
is reachable from a request or a provider entry, so the only way to change
them is this panel or the config file.

The write is validated by the same parser the loader runs
(``AdminCatalogue.mcp_settings``), and ``config_mutate`` reloads the config, so
a saved value is in force before the response returns.
"""

from __future__ import annotations

import copy
import logging
from typing import Any

from llm_rosetta_gateway._vendor.httpserver import JSONResponse, Response
from llm_rosetta_gateway.admin_api import catalogue

from .._shared import _expand_env, config_mutate, parse_json_body

logger = logging.getLogger("llm-rosetta-gateway")


def _apply_fetch(target: dict[str, Any], fetch: Any) -> Response | None:
    """Merge a ``fetch`` object into *target*; return an error or ``None``."""
    if not isinstance(fetch, dict):
        return JSONResponse({"error": "'mcp.fetch' must be an object"}, status_code=400)
    unknown = set(fetch) - {"allow_hosts"}
    if unknown:
        return JSONResponse(
            {"error": "'mcp.fetch' has unknown key(s): " + ", ".join(sorted(unknown))},
            status_code=400,
        )
    if "allow_hosts" not in fetch:
        return None
    hosts = fetch["allow_hosts"]
    if not isinstance(hosts, list) or not all(isinstance(host, str) for host in hosts):
        return JSONResponse(
            {"error": "'mcp.fetch.allow_hosts' must be a list of strings"},
            status_code=400,
        )
    entries = [host.strip() for host in hosts]
    if any(not entry for entry in entries):
        return JSONResponse(
            {"error": "'mcp.fetch.allow_hosts' may not hold an empty entry"},
            status_code=400,
        )
    if entries:
        target.setdefault("fetch", {})["allow_hosts"] = entries
    else:
        # An empty list is the default (public addresses only); drop the
        # section rather than leave a key that says nothing.
        target.pop("fetch", None)
    return None


def _candidate_mcp(stored: Any, body: dict[str, Any]) -> dict[str, Any] | Response:
    """The section a write would leave behind, or the refusal it earns."""
    candidate = copy.deepcopy(stored) if isinstance(stored, dict) else {}

    if "fetch" in body:
        error = _apply_fetch(candidate, body["fetch"])
        if error is not None:
            return error

    if "exec" in body:
        supplied = body["exec"]
        if not isinstance(supplied, dict):
            return JSONResponse(
                {"error": "'mcp.exec' must be an object"}, status_code=400
            )
        exec_cfg = candidate.setdefault("exec", {})
        exec_cfg.update(supplied)
        if not exec_cfg:
            candidate.pop("exec", None)

    try:
        # Validate what the loader will read, not the placeholders it expands
        # first: a stored ``${MCP_STEPS}`` must not fail a save that leaves it
        # in place.
        catalogue().mcp_settings(_expand_env(candidate))
    except ValueError as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    return candidate


async def put_mcp_settings(request: Any) -> Response:
    """Update ``mcp.fetch.allow_hosts`` and the ``mcp.exec`` bounds."""
    body, err = parse_json_body(request)
    if err:
        return err
    if not isinstance(body, dict):
        return JSONResponse({"error": "The body must be an object"}, status_code=400)
    unknown = set(body) - {"fetch", "exec"}
    if unknown:
        return JSONResponse(
            {"error": "mcp has unknown key(s): " + ", ".join(sorted(unknown))},
            status_code=400,
        )

    async with config_mutate(request) as ctx:
        if ctx.error:
            return ctx.error

        candidate = _candidate_mcp(ctx.data.get("mcp"), body)
        if isinstance(candidate, Response):
            return candidate

        if candidate:
            ctx.data["mcp"] = candidate
        else:
            ctx.data.pop("mcp", None)
        ctx.commit()

    if ctx.error:
        return ctx.error

    return JSONResponse(
        {"ok": True, "mcp": catalogue().mcp_settings(ctx.data.get("mcp"))}
    )
