"""Expose a local gateway listener through an outbound connectivity provider.

Providers are pluggable through :class:`ConnectivityProvider` and
:func:`register_provider`.  Built-in providers cover Cloudflare quick
tunnels (``cloudflare_quick``), named tunnels (``cloudflare_auth``), and
relaying an existing inbound tunnel (``reverse_tunnel``); additional
providers (Tailscale Funnel, login-based flows) register themselves without
touching the gateway or CLI.
"""

from .cloudflare import CloudflareAuthProvider, CloudflareQuickProvider
from .errors import ConnectivityConflictError, ConnectivityError
from .installer import (
    PINNED_VERSION,
    install_cloudflared,
    installed_version,
    platform_key,
)
from .lease import TunnelLease, default_lease_dir
from .manager import ConnectivityManager
from .models import ConnectivityConfig, Exposure
from .policy import MIN_PASSWORD_LENGTH, exposure_refusal, password_strength_error
from .provider import (
    ConnectivityProvider,
    available_providers,
    create_provider,
    register_provider,
    unregister_provider,
)
from .reverse_tunnel import ReverseTunnelProvider
from .service import public_origin, public_url, start_provider
from .settings import (
    CONNECTIVITY_SECTION,
    connectivity_public_url,
    merge_cli_connectivity,
    parse_connectivity_section,
    parse_reverse_listen,
)

__all__ = [
    "CONNECTIVITY_SECTION",
    "CloudflareAuthProvider",
    "CloudflareQuickProvider",
    "ConnectivityConfig",
    "ConnectivityConflictError",
    "ConnectivityError",
    "ConnectivityManager",
    "ConnectivityProvider",
    "Exposure",
    "MIN_PASSWORD_LENGTH",
    "PINNED_VERSION",
    "ReverseTunnelProvider",
    "TunnelLease",
    "available_providers",
    "connectivity_public_url",
    "create_provider",
    "exposure_refusal",
    "install_cloudflared",
    "installed_version",
    "default_lease_dir",
    "merge_cli_connectivity",
    "parse_connectivity_section",
    "parse_reverse_listen",
    "password_strength_error",
    "platform_key",
    "public_origin",
    "public_url",
    "register_provider",
    "start_provider",
    "unregister_provider",
]
