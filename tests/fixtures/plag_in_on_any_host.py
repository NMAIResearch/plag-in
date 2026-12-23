"""The plag-in command with stand-ins for its two demands on the host.

The memory check reports a computer with room, and `env` stands in for
`systemd-run`: like it, `env` replaces itself with the command it is given.
Everything else is the product, in the same two processes.
"""
import signal
import sys
from unittest.mock import patch

from plag_in import cli

GIB = 1024**3
ROOM = (
    {"memory.high": 10 * GIB, "memory.max": 12 * GIB, "memory.swap.max": 0},
    {
        "available_ram_bytes": 32 * GIB,
        "required_available_ram_bytes": 20 * GIB,
        "gpu": None,
        "required_free_vram_mib": None,
    },
)


def _unbounded(argv: list[str]) -> list[str]:
    return ["env", "PLAG_IN_BOUNDED_CHAT=1", sys.executable, __file__, *argv]


if __name__ == "__main__":
    # A test run that a script puts in the background starts with Ctrl+C ignored.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    with (
        patch("plag_in.cli._model_load_safety", return_value=ROOM),
        patch("plag_in.cli._bounded_command", _unbounded),
    ):
        sys.exit(cli.main())
