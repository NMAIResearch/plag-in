"""Open an address on this computer, never through a proxy and never further.

`urllib.request.urlopen` follows `http_proxy` for loopback addresses too, so
a prompt and the local key would be handed to the proxy. It also follows a
redirect, which may name another computer. Every request PLAG IN sends goes
to this computer and goes through this opener.
"""
from __future__ import annotations

import urllib.request


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Follow no redirect: the caller gets it as an `HTTPError`, like any other refusal."""

    def redirect_request(self, *_args):
        return None


open_local = urllib.request.build_opener(urllib.request.ProxyHandler({}), _NoRedirect).open
