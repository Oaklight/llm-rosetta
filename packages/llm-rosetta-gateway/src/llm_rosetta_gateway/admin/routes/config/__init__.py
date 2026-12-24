"""Config CRUD routes, split by resource.

``register_config_routes`` is the one place the config endpoints are wired;
each handler lives in the module for the resource it edits:

============================  ============================================
:mod:`.payload`               the config document the panel reads/writes
:mod:`.providers`             provider create/update/delete/toggle/rename
:mod:`.models`                model create/update/delete/toggle/bulk
:mod:`.model_providers`       model-to-provider links and weights
:mod:`.settings`              server settings, rate limits, log format
:mod:`.mcp`                   the operator-only MCP fetch and exec settings
:mod:`.shims`                 shim sources, reload, update check
:mod:`.shim_files`            loaded shims: inventory, view, enable switch
:mod:`.shim_manifests`        vendor manifests: rows, view, inheritance
:mod:`.shim_source_catalog`   manifest sources and every vendor they publish
:mod:`.extensions`            extension declaration and installed extensions
:mod:`.upstream`              upstream model discovery and routing loops
:mod:`.bulk`                  bulk add: merge a provider into a model entry
============================  ============================================
"""

from __future__ import annotations

from typing import Any

from .._shared import _guard
from ..observability import get_provider_key, record_provider_key_copy
from .model_providers import (
    remove_model_provider,
    reorder_model_providers,
    update_model_provider,
)
from .models import (
    _model_fields,
    bulk_update_models,
    delete_model,
    put_model,
    toggle_model,
)
from .payload import (
    _base_formats_payload,
    _get_model_type_metadata,
    get_config,
    provider_groups_enabled,
)
from .provider_groups import (
    create_group_alias,
    delete_group_channel,
    delete_provider_group,
    fetch_group_channel_models,
    get_group_channel_impact,
    list_vendor_group_presets,
    put_group_channel,
    put_provider_group,
    register_vendor_group,
    test_group_channel,
    toggle_group_channel,
)
from .providers import (
    delete_provider,
    put_provider,
    toggle_provider,
)
from .settings import put_server_settings
from .mcp import put_mcp_settings
from .connectivity import (
    get_connectivity,
    post_connectivity_install_cloudflared,
    post_connectivity_start,
    post_connectivity_stop,
    put_connectivity,
)
from .shim_files import (
    get_loaded_shim,
    get_loaded_shims,
    post_shim_enabled,
)
from .shim_manifests import (
    get_shim_manifest,
    get_shim_manifests,
)
from .extensions import (
    get_extension_config,
    get_extension_removal_plan,
    get_extensions,
    post_extension_check_updates,
    post_extension_enabled,
    post_extension_install_cli,
    post_extension_remove,
    post_extension_update,
    put_extension_config,
)
from .shim_source_catalog import get_shim_source_catalog
from .shims import (
    _merge_shim_sources_body,
    _shim_status_payload,
    _validate_shim_sources_body,
    post_shims_check_updates,
    post_shims_reload,
    put_shim_sources,
    reload_config,
)
from .bulk import (
    _add_new_models,
    _append_provider_to_model,
    _merge_provider_into_model,
    bulk_add_models,
)
from .upstream import (
    check_routing_loops,
    fetch_upstream_models,
)

__all__ = [
    "_add_new_models",
    "_append_provider_to_model",
    "_base_formats_payload",
    "_get_model_type_metadata",
    "_merge_provider_into_model",
    "_model_fields",
    "_merge_shim_sources_body",
    "_shim_status_payload",
    "_validate_shim_sources_body",
    "bulk_add_models",
    "bulk_update_models",
    "check_routing_loops",
    "create_group_alias",
    "delete_group_channel",
    "delete_model",
    "delete_provider",
    "delete_provider_group",
    "fetch_group_channel_models",
    "fetch_upstream_models",
    "get_group_channel_impact",
    "list_vendor_group_presets",
    "get_config",
    "get_extension_config",
    "get_extension_removal_plan",
    "get_extensions",
    "post_extension_check_updates",
    "post_extension_enabled",
    "post_extension_install_cli",
    "post_extension_remove",
    "post_extension_update",
    "get_loaded_shim",
    "get_loaded_shims",
    "get_shim_manifest",
    "get_shim_manifests",
    "post_shims_check_updates",
    "post_shims_reload",
    "post_shim_enabled",
    "put_extension_config",
    "put_mcp_settings",
    "put_group_channel",
    "put_model",
    "put_provider",
    "put_provider_group",
    "put_server_settings",
    "put_shim_sources",
    "register_config_routes",
    "reload_config",
    "remove_model_provider",
    "register_vendor_group",
    "reorder_model_providers",
    "test_group_channel",
    "toggle_group_channel",
    "toggle_model",
    "toggle_provider",
    "update_model_provider",
]


def register_config_routes(app: Any) -> None:
    """Register the config routes: providers, models, settings and shims."""
    app.route("/admin/api/config", methods=["GET"])(get_config)
    app.route("/admin/api/config/providers/<name>", methods=["PUT"])(
        _guard("providers", put_provider)
    )
    app.route("/admin/api/config/providers/<name>", methods=["DELETE"])(
        _guard("providers", delete_provider)
    )
    app.route("/admin/api/config/providers/<name>/toggle", methods=["POST"])(
        _guard("providers", toggle_provider)
    )
    app.route("/admin/api/config/providers/<name>/key", methods=["GET"])(
        get_provider_key
    )
    app.route("/admin/api/config/providers/<name>/key/copy", methods=["POST"])(
        _guard("providers", record_provider_key_copy)
    )
    # Provider groups: one card per account, one route pair per channel.  The
    # compiled id carries ``/``, so the group and channel are separate path
    # parameters and the handlers join them; a ``<name>`` segment cannot.
    # The feature is still in development: the public registration is gated
    # with the config payload (see payload.provider_groups_enabled).
    if provider_groups_enabled():
        app.route("/admin/api/config/provider-groups/<group>", methods=["PUT"])(
            _guard("providers", put_provider_group)
        )
        app.route("/admin/api/config/provider-groups/<group>", methods=["DELETE"])(
            _guard("providers", delete_provider_group)
        )
        app.route(
            "/admin/api/config/provider-groups/<group>/channels/<channel>",
            methods=["PUT"],
        )(_guard("providers", put_group_channel))
        app.route(
            "/admin/api/config/provider-groups/<group>/channels/<channel>",
            methods=["DELETE"],
        )(_guard("providers", delete_group_channel))
        app.route(
            "/admin/api/config/provider-groups/<group>/channels/<channel>/toggle",
            methods=["POST"],
        )(_guard("providers", toggle_group_channel))
        app.route(
            "/admin/api/config/provider-groups/<group>/channels/<channel>/impact",
            methods=["GET"],
        )(_guard("providers", get_group_channel_impact))
        app.route(
            "/admin/api/config/provider-groups/<group>/channels/<channel>/models",
            methods=["GET"],
        )(_guard("providers", fetch_group_channel_models))
        app.route(
            "/admin/api/config/provider-groups/<group>/channels/<channel>/test",
            methods=["POST"],
        )(_guard("providers", test_group_channel))
        app.route("/admin/api/config/provider-groups/<group>/alias", methods=["POST"])(
            _guard("providers", create_group_alias)
        )
        # Vendor presets: the installed shim trees declare one group preset per
        # vendor; registering it writes the group (or one flat provider) and
        # binds discovered models to their measured channel.
        app.route("/admin/api/config/provider-groups/presets", methods=["GET"])(
            list_vendor_group_presets
        )
        app.route(
            "/admin/api/config/provider-groups/presets/<vendor>/register",
            methods=["POST"],
        )(_guard("providers", register_vendor_group))
    app.route("/admin/api/config/models/<path:name>", methods=["PUT"])(
        _guard("models", put_model)
    )
    app.route("/admin/api/config/models/<path:name>", methods=["DELETE"])(
        _guard("models", delete_model)
    )
    app.route("/admin/api/config/models/<path:name>/toggle", methods=["POST"])(
        _guard("models", toggle_model)
    )
    app.route("/admin/api/config/models/<path:name>/remove-provider", methods=["POST"])(
        _guard("models", remove_model_provider)
    )
    app.route("/admin/api/config/models/<path:name>/update-provider", methods=["POST"])(
        _guard("models", update_model_provider)
    )
    app.route(
        "/admin/api/config/models/<path:name>/reorder-providers", methods=["POST"]
    )(_guard("models", reorder_model_providers))
    app.route("/admin/api/config/models/bulk", methods=["POST"])(
        _guard("models", bulk_update_models)
    )
    app.route("/admin/api/config/providers/<name>/models", methods=["GET"])(
        fetch_upstream_models
    )
    app.route("/admin/api/config/models", methods=["POST"])(
        _guard("models", bulk_add_models)
    )
    app.route("/admin/api/config/models/loop-check", methods=["GET"])(
        check_routing_loops
    )
    app.route("/admin/api/config/server", methods=["PUT"])(put_server_settings)
    # The top-level MCP section: the fetch allowlist and the exec bounds.
    app.route("/admin/api/config/mcp", methods=["PUT"])(put_mcp_settings)
    # Outbound connectivity exposure: status, config, start and stop.
    app.route("/admin/api/connectivity", methods=["GET"])(get_connectivity)
    app.route("/admin/api/config/connectivity", methods=["PUT"])(put_connectivity)
    app.route("/admin/api/connectivity/start", methods=["POST"])(
        post_connectivity_start
    )
    app.route("/admin/api/connectivity/stop", methods=["POST"])(post_connectivity_stop)
    app.route("/admin/api/connectivity/install-cloudflared", methods=["POST"])(
        post_connectivity_install_cloudflared
    )
    # Loaded shims: what is registered, where each is defined, the enable switch.
    app.route("/admin/api/config/shims", methods=["GET"])(
        _guard("providers", get_loaded_shims)
    )
    # The canonical extension declaration: sources and install selectors.
    # Registered before the ``extensions/<id>`` routes, which are narrower.
    app.route("/admin/api/config/extensions", methods=["GET"])(
        _guard("providers", get_extension_config)
    )
    app.route("/admin/api/config/extensions", methods=["PUT"])(
        _guard("providers", put_extension_config)
    )
    # The vendor catalogue is offered at the extensions resource and keeps its
    # old path as an alias for panels that have not moved yet.
    app.route("/admin/api/extensions/source-catalog", methods=["GET"])(
        _guard("providers", get_shim_source_catalog)
    )
    app.route("/admin/api/config/shims/source-catalog", methods=["GET"])(
        _guard("providers", get_shim_source_catalog)
    )
    app.route("/admin/api/extensions", methods=["GET"])(
        _guard("providers", get_extensions)
    )
    app.route("/admin/api/extensions/<ext_id>/removal-plan", methods=["GET"])(
        _guard("providers", get_extension_removal_plan)
    )
    app.route("/admin/api/extensions/<ext_id>/remove", methods=["POST"])(
        _guard("providers", post_extension_remove)
    )
    app.route("/admin/api/extensions/check-updates", methods=["POST"])(
        _guard("providers", post_extension_check_updates)
    )
    app.route("/admin/api/extensions/<ext_id>/enabled", methods=["POST"])(
        _guard("providers", post_extension_enabled)
    )
    app.route("/admin/api/extensions/<ext_id>/update", methods=["POST"])(
        _guard("providers", post_extension_update)
    )
    app.route("/admin/api/extensions/<ext_id>/install-cli", methods=["POST"])(
        _guard("providers", post_extension_install_cli)
    )
    app.route("/admin/api/config/shims/<name>", methods=["GET"])(
        _guard("providers", get_loaded_shim)
    )
    app.route("/admin/api/config/shims/<name>/enabled", methods=["POST"])(
        _guard("providers", post_shim_enabled)
    )
    app.route("/admin/api/config/shims", methods=["PUT"])(
        _guard("providers", put_shim_sources)
    )
    app.route("/admin/api/config/shims/reload", methods=["POST"])(
        _guard("providers", post_shims_reload)
    )
    app.route("/admin/api/config/shims/check-updates", methods=["POST"])(
        _guard("providers", post_shims_check_updates)
    )
    # Vendor manifests: not shims, so a separate resource.  The path travels in
    # the query or the body rather than in the URL, because a filesystem path
    # is not a URL segment; either way it is matched against the manifests the
    # sources define before anything is read.
    app.route("/admin/api/config/shim-manifests", methods=["GET"])(
        _guard("providers", get_shim_manifests)
    )
    app.route("/admin/api/config/shim-manifests/detail", methods=["GET"])(
        _guard("providers", get_shim_manifest)
    )
    app.route("/admin/api/config/reload", methods=["POST"])(reload_config)
