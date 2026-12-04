"""Repair stale CA-bundle environment variables before any TLS call.

Python's `ssl` module does not fall back when `SSL_CERT_FILE` points at a path
that no longer exists, it raises `FileNotFoundError` from inside client
construction, so every HTTPS request dies, including the Together AI calls this
whole app is built on. If the variable points at a missing file we replace it
with certifi's bundle. Verification is never disabled.
"""

from __future__ import annotations

import os


def repair_ssl_env() -> list[str]:
    notes: list[str] = []
    try:
        import certifi
    except ImportError:  # pragma: no cover - certifi is a hard dependency
        return ["certifi not installed; leaving SSL_CERT_FILE untouched"]

    bundle = certifi.where()
    for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        value = os.environ.get(var)
        if value and not os.path.exists(value):
            os.environ[var] = bundle
            notes.append(f"{var} pointed at missing {value!r}; repaired to certifi bundle")
        elif value == "":
            # An empty value counts as "set" for some libraries and breaks them.
            del os.environ[var]
            notes.append(f"{var} was set but empty; unset")
    return notes
