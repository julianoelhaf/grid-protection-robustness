"""Resolve the window backend for the historical PROTECT-90 protocols."""

from functools import lru_cache
from importlib.metadata import PackageNotFoundError, distribution
from math import ceil
from types import SimpleNamespace
import json

from .jobs import read_json

GRIDWAVEFORMS_REVISION = "c20d6a3b56666690f7880e6a5a3c3097bc0349e3"
GRIDWAVEFORMS_URL = "https://github.com/julianoelhaf/GridWaveforms.git"
GRIDWAVEFORMS_REQUIREMENT = f"gridwaveforms @ git+{GRIDWAVEFORMS_URL}@{GRIDWAVEFORMS_REVISION}"
BACKENDS = ("legacy", "gridwaveforms")


def add_backend_option(parser):
    parser.add_argument(
        "--window-backend", choices=BACKENDS,
        help="GridWaveforms for a new run, or the backend recorded for an existing run.",
    )


def require_gridwaveforms():
    try:
        package = distribution("gridwaveforms")
    except PackageNotFoundError:
        package = None
    if package is not None:
        origin = json.loads(package.read_text("direct_url.json") or "{}")
        if (package.version == "0.3.0rc6" and origin.get("url") == GRIDWAVEFORMS_URL
                and origin.get("vcs_info", {}).get("commit_id") == GRIDWAVEFORMS_REVISION):
            return
    raise ValueError(f"Install the pinned window backend: pip install '{GRIDWAVEFORMS_REQUIREMENT}'")


def resolve_backend(manifest, requested=None):
    """Choose GridWaveforms for new runs and preserve the backend of bound runs."""
    if requested is not None and requested not in BACKENDS:
        raise ValueError(f"Unknown window backend: {requested}")
    if manifest.exists():
        stored = read_json(manifest).get("window_backend", {"name": "legacy"})
        backend = stored.get("name")
        if backend not in BACKENDS:
            raise ValueError(f"Unknown recorded window backend in {manifest}: {backend}")
        if requested is not None and requested != backend:
            raise ValueError(f"Run is bound to the {backend} window backend. Use a fresh run directory to select {requested}.")
        if backend == "gridwaveforms" and stored.get("revision") != GRIDWAVEFORMS_REVISION:
            raise ValueError(f"Use the original benchmark wheel and GridWaveforms revision for {manifest}")
    else:
        backend = requested or "gridwaveforms"
    if backend == "gridwaveforms":
        require_gridwaveforms()
    return backend


def backend_binding(manifest, requested):
    """Legacy manifests retain their original format."""
    backend = resolve_backend(manifest, requested)
    if backend == "legacy":
        return {}
    return {"window_backend": {"name": backend, "revision": GRIDWAVEFORMS_REVISION}}


def gridwaveforms_slicer(config):
    """Resolve the shared slicer once, keeping the study's label calculation outside it."""
    from gridwaveforms.constants import TIME_OUTPUT_NAME
    from gridwaveforms.windows_helper import create_sliding_windows

    geometry = config.window_extraction
    rate = config.dataset.sampling_frequency
    dt = getattr(geometry, "time_diff", 1 / rate)
    width = ceil(geometry.window_length / dt)
    step = ceil(geometry.step_length_seconds / dt)
    if width <= step:
        step = max(1, width // 2)
    settings = SimpleNamespace(
        dataset=SimpleNamespace(
            sampling_frequency=config.dataset.sampling_frequency, event_start_column="t_evnt_start",
        ),
        window_extraction=SimpleNamespace(
            window_length=width / rate,
            step_length_seconds=step / rate,
            period_of_interest=geometry.period_of_interest,
            alignment="interval_start",
            crop_boundary="recorded_timestamps",
        ),
    )

    def slice_episode(dataframe, labels_series, config):
        if dataframe.empty:
            return []
        # Shallow copies preserve the samples and channel order. The library
        # can replace the time column as part of sampling-rate validation.
        episode = dataframe.copy(deep=False)
        episode.rename(columns={"timestamp": TIME_OUTPUT_NAME}, inplace=True)
        windows = create_sliding_windows(episode, labels_series, settings)
        for window in windows:
            window.rename(columns={TIME_OUTPUT_NAME: "timestamp"}, inplace=True)
        return windows

    return slice_episode


@lru_cache(maxsize=32)
def _channel_layout(feature_names):
    from gridwaveforms.channel_layout import check_relay_block_layout
    from gridwaveforms.io.feature_meta import build_channels_descriptor

    check_relay_block_layout(feature_names)
    channels = build_channels_descriptor(feature_names)
    if not channels or any(channel["bus"] is None for channel in channels):
        raise ValueError("Expected complete PROTECT-90 relay channels with bus identities")
    relays = tuple(dict.fromkeys(channel["cubicle"] for channel in channels))
    if len(relays) * 6 != len(channels):
        raise ValueError("PROTECT-90 relay blocks must be unique")
    return channels, relays


def gridwaveforms_channels(feature_names, quantity=None, phase=None, *, bus=None, relay=None):
    """Resolve physical indices while preserving the recorder's channel order."""
    from gridwaveforms.channel_layout import channel_indices

    channels, relays = _channel_layout(tuple(feature_names))
    if relay is not None:
        if not 1 <= relay <= len(relays):
            raise ValueError(f"Unknown PROTECT-90 relay: {relay}")
        channels = [channel for channel in channels if channel["cubicle"] == relays[relay - 1]]
    indices = channel_indices(
        channels=channels,
        quantity={"cur": "I", "vol": "V"}[quantity] if quantity is not None else None,
        phase={"A": "L1", "B": "L2", "C": "L3"}[phase] if phase is not None else None,
        bus=bus,
    )
    if not indices:
        raise ValueError(f"No PROTECT-90 channels match quantity={quantity}, phase={phase}, bus={bus}, relay={relay}")
    return indices
