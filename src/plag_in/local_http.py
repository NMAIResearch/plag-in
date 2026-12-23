"""Open an address on this computer, never through a proxy.

`urllib.request.urlopen` follows `http_proxy` for loopback addresses too, so
a prompt and the local key would be handed to the proxy. Every request
PLAG IN sends goes to this computer and goes through this opener.
"""
from __future__ import annotations

import urllib.request

open_local = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
