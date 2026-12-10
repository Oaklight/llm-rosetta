"""The CA bundle a bundled interpreter may not know about.

A Nuitka binary bundles the build runner's OpenSSL, whose compiled-in trust
store (``/usr/lib/ssl/cert.pem`` on the Ubuntu runner) need not exist on the
host that runs it.  ``ssl.get_default_verify_paths`` then names a file that is
missing, and every HTTPS request — an extension install, an index refresh, an
upstream call — fails with ``CERTIFICATE_VERIFY_FAILED``.

``SSL_CERT_FILE`` is the one override that both ``urllib`` and the vendored
HTTP client honour, so an entry point that finds its default store missing
points it at the host's own bundle before anything dials out.
"""

from __future__ import annotations

import os
import ssl

#: The system bundle each distribution ships, in the order they are tried.
CA_BUNDLES = (
    "/etc/ssl/certs/ca-certificates.crt",  # Debian, Arch, Alpine
    "/etc/pki/tls/certs/ca-bundle.crt",  # Fedora, RHEL, CentOS
    "/etc/ssl/ca-bundle.pem",  # openSUSE
    "/etc/ssl/cert.pem",  # Alpine's short name, macOS Homebrew
)


def ensure_ca_bundle() -> str | None:
    """Point SSL at a system CA bundle when the default one is missing.

    Returns:
        The bundle the environment now names, or ``None`` when nothing
        changed: the caller already chose one, the compiled-in default
        exists, or the host ships none of the known bundles.
    """
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return None
    default = ssl.get_default_verify_paths().cafile
    if default and os.path.isfile(default):
        return None
    for path in CA_BUNDLES:
        if os.path.isfile(path):
            os.environ["SSL_CERT_FILE"] = path
            return path
    return None
