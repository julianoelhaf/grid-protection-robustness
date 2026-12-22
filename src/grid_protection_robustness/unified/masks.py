"""One restriction function for every task and model.

Channels are chosen by their recorded PROTECT-90 names, never by position. The semantics
equal both published implementations (tests/unified/test_masks.py):
- channel restrictions zero the channels on every sample of the window;
- phase loss zeroes the current and the voltage of that phase at every relay;
- bus loss zeroes every relay at that bus;
- decimation keeps every k-th sample, without an anti-alias filter;
- a gap zeroes all channels on ``int(g / 1000 * rate)`` samples from ``int(0.1 * n)``.
"""

import re
from functools import lru_cache

import numpy as np

from .protocol import CHANNEL_CONDITIONS, RATE

CHANNEL = re.compile(
    r"^(?P<relay>Bus_(?P<bus>[1-9])_Line_\d+_\d+[A-Z])_(?P<quantity>cur|vol)_L(?P<phase>[123])_[AV]$"
)
PHASES = {"A": "1", "B": "2", "C": "3"}


@lru_cache(maxsize=8)
def layout(names):
    """(relay number, bus, quantity, phase) per channel; relays numbered in file order."""
    relays, channels = {}, []
    for name in names:
        match = CHANNEL.match(name)
        if match is None:
            raise ValueError(f"Unexpected PROTECT-90 channel name: {name}")
        relay = relays.setdefault(match["relay"], len(relays) + 1)
        channels.append((relay, int(match["bus"]), match["quantity"], match["phase"]))
    for relay in relays.values():
        block = {(q, p) for r, _, q, p in channels if r == relay}
        if block != {(q, p) for q in ("cur", "vol") for p in "123"}:
            raise ValueError(f"Relay {relay} does not have one current and voltage per phase")
    if len(channels) != 6 * len(relays):
        raise ValueError("Each relay must have exactly six channels")
    return tuple(channels)


def channels(names, condition, value=""):
    """Indices of the channels a channel restriction removes."""
    tests = {
        "current_loss": lambda r, b, q, p: q == "cur",
        "voltage_loss": lambda r, b, q, p: q == "vol",
        "phase": lambda r, b, q, p: p == PHASES[value],
        "relay": lambda r, b, q, p: r == int(value),
        "bus": lambda r, b, q, p: b == int(value),
    }
    if condition not in tests:
        raise ValueError(f"{condition} is not a channel restriction")
    if condition == "phase" and value not in PHASES:
        raise ValueError(f"Unknown phase {value}")
    selected = [i for i, c in enumerate(layout(tuple(names))) if tests[condition](*c)]
    if not selected:
        raise ValueError(f"No channel matches {condition} {value}")
    return np.array(selected)


def gap_samples(gap_ms, rate=RATE):
    # Same float expression as both published runs, so the rounding agrees.
    return int((int(gap_ms) / 1000) * rate)


def restrict(x, condition, value, names, rate=RATE, *, copy=True):
    """Restrict windows of shape (n, samples, channels); returns a 3D array.

    With ``copy=False`` the array is changed in place where possible, so pass a
    writable array you own (for example rows taken from the memory-mapped cache).
    """
    if x.ndim != 3:
        raise ValueError("Windows must have shape (n, samples, channels)")
    if len(names) != x.shape[2]:
        raise ValueError(f"{len(names)} channel names for {x.shape[2]} channels")
    layout(tuple(names))
    if condition == "decimation":
        factor = int(value)
        if factor < 1 or x.shape[1] % factor:
            raise ValueError(f"Factor {factor} does not divide {x.shape[1]} samples")
        return np.array(x[:, ::factor, :], copy=True, order="C")
    out = x.copy() if copy else x
    if condition == "complete":
        return out
    if condition == "gap_ms":
        length, start = gap_samples(value, rate), int(x.shape[1] * 0.1)
        if not 0 < length < x.shape[1]:
            raise ValueError(f"A {value} ms gap does not fit a {x.shape[1]}-sample window")
        out[:, start:start + length, :] = 0
        return out
    if condition in CHANNEL_CONDITIONS:
        out[:, :, channels(names, condition, value)] = 0
        return out
    raise ValueError(f"Unknown restriction {condition}")
