"""
Data sparsity scenarios.

Emulates degraded measurement conditions on window arrays of shape
(n_samples, n_timesteps, n_features): channel loss (voltage, current, single phase),
relay and substation (bus) communication failures, temporal communication loss
(zeroed blocks) and reduced sampling rates. Applied during window extraction.
"""

import logging
import re
from typing import List, Optional, Sequence, Tuple

import numpy as np

from fcl_robustness.config import MainConfig
from fcl_robustness.constants import BUS_TO_RELAY_MAPPING
from grid_protection_robustness.window_backend import gridwaveforms_channels

logger = logging.getLogger(__name__)

# Bump when the channels a voltage/current mask removes change, so that window caches
# built with the old masks are never reused (see sparsity_tag). Version 2: masks select
# channels by name; release 1.0.0 used swapped positional indices.
CHANNEL_MASK_VERSION = 2

# PROTECT-90 channel names end in "_<cur|vol>_L<phase>_<unit>", e.g.
# "Bus_2_Line_02_03A_vol_L3_V".
_CHANNEL_NAME = re.compile(r"_(?P<quantity>cur|vol)_L(?P<phase>[123])_[AV]$")
_PHASE_NUMBER = {"A": 1, "B": 2, "C": 3}


class ChannelLayoutError(RuntimeError):
    """Feature names do not identify each channel's quantity and phase.

    A RuntimeError rather than a ValueError: apply_sparsity_transform turns ValueErrors
    into an empty "invalid configuration" result, but an unreadable channel layout must
    stop the run.
    """


def channel_indices(
    feature_names: Optional[Sequence[str]], quantity: str, phase: Optional[str] = None
) -> List[int]:
    """
    Feature indices of all current ("cur") or voltage ("vol") channels, optionally of one
    phase ("A", "B", "C"), read from the channel names.

    Raises:
        ChannelLayoutError: If names are missing or a name has no quantity/phase suffix.
    """
    if feature_names is None:
        raise ChannelLayoutError(
            "Voltage/current masks need the feature names to find the channels."
        )
    selected = []
    for index, name in enumerate(feature_names):
        match = _CHANNEL_NAME.search(name)
        if match is None:
            raise ChannelLayoutError(
                f"Cannot tell whether channel '{name}' is a current or a voltage."
            )
        if match["quantity"] == quantity and (
            phase is None or int(match["phase"]) == _PHASE_NUMBER[phase]
        ):
            selected.append(index)
    return selected


def sparsity_tag(config: MainConfig) -> str:
    """
    Short, deterministic name for the active sparsity scenario, e.g. ``baseline``,
    ``ds16`` or ``phaseA-vloss-closs``. Used to keep each scenario's window files apart.
    """
    ds = config.data_sparsity
    parts = []
    if ds.downsampling_factor > 1:
        parts.append(f"ds{ds.downsampling_factor}")
    if ds.phase_failure_id != "None":
        parts.append(f"phase{ds.phase_failure_id}")
    if ds.voltage_loss:
        parts.append("vloss")
    if ds.current_loss:
        parts.append("closs")
    if ds.voltage_loss != ds.current_loss:
        # Only one quantity is masked, so the result depends on which channels the mask
        # picks; tag the mask version so windows from older masks are never reused.
        parts.append(f"m{CHANNEL_MASK_VERSION}")
    relays = [int(r) for r in ds.relay_failure_ids if int(r) != 0]
    if relays:
        parts.append("relay" + "_".join(str(r) for r in relays))
    if ds.bus_failure_id != 0:
        parts.append(f"bus{ds.bus_failure_id}")
    if ds.zeroing_duration_s > 0:
        parts.append(f"zero{ds.zeroing_duration_s * 1000:g}ms")
    return "-".join(parts) if parts else "baseline"


def apply_voltage_only_mask(
    reshaped_data: np.ndarray, config: MainConfig, feature_names: Optional[Sequence[str]] = None,
    *, select=channel_indices,
) -> np.ndarray:
    """
    Zero all voltage channels across all relays if ``voltage_loss`` is set.

    Skipped when a phase failure is active; ``simulate_phase_failure`` then handles
    the phase-specific voltage loss.
    """
    if config.data_sparsity.voltage_loss:
        if config.data_sparsity.phase_failure_id != "None":
            logger.debug(
                "Phase failure is active; 'voltage_only' mask will be skipped (handled by phase failure sim)."
            )
            return reshaped_data

        voltage_indices = select(feature_names, "vol")
        reshaped_data[:, :, voltage_indices] = 0

        logger.debug(
            f"Applied 'voltage_only' masking to {len(voltage_indices)} features. Shape: {reshaped_data.shape}"
        )
    else:
        logger.debug("No 'voltage_only' masking applied.")

    return reshaped_data


def apply_current_only_mask(
    reshaped_data: np.ndarray, config: MainConfig, feature_names: Optional[Sequence[str]] = None,
    *, select=channel_indices,
) -> np.ndarray:
    """
    Zero all current channels across all relays if ``current_loss`` is set.

    Skipped when a phase failure is active; ``simulate_phase_failure`` then handles
    the phase-specific current loss.
    """
    if config.data_sparsity.current_loss:
        if config.data_sparsity.phase_failure_id != "None":
            logger.debug(
                "Phase failure is active; 'current_only' mask will be skipped (handled by phase failure sim)."
            )
            return reshaped_data

        current_indices = select(feature_names, "cur")
        reshaped_data[:, :, current_indices] = 0

        logger.debug(
            f"Applied 'current_only' masking to {len(current_indices)} features. Shape: {reshaped_data.shape}"
        )
    else:
        logger.debug("No 'current_only' masking applied.")

    return reshaped_data


def simulate_protective_relay_failure(reshaped_data: np.ndarray, config: MainConfig) -> np.ndarray:
    """Zero all 6 channels of each failed relay (1-indexed ids; [0] means no failure)."""
    if (
        len(config.data_sparsity.relay_failure_ids) == 1
        and config.data_sparsity.relay_failure_ids[0] == 0
    ):
        logger.debug("No relay failures applied.")
        return reshaped_data
    for relay_id in config.data_sparsity.relay_failure_ids:
        if relay_id == 0:
            continue
        start_channel = (relay_id - 1) * 6  # Relay IDs are 1-indexed
        end_channel = start_channel + 6
        reshaped_data[:, :, start_channel:end_channel] = 0

        logger.debug(
            f"Simulated failure of protective relay {relay_id}: "
            f"Set features {start_channel}-{end_channel - 1} to zero "
            f"across all {reshaped_data.shape[1]} timesteps."
        )

    return reshaped_data


def apply_block_zeroing_across_timesteps(
    reshaped_data: np.ndarray, config: MainConfig
) -> np.ndarray:
    """
    Zero one contiguous block of ``zeroing_duration_s`` across all features, starting
    after the first 10 % of the window (fixed for reproducibility).

    Raises:
        ValueError: If the array is empty / not 3D, or the block does not fit the window.
    """
    if reshaped_data.size == 0 or reshaped_data.ndim != 3:
        raise ValueError(
            "Input data must be a non-empty 3D array (n_samples, n_timesteps, n_features)."
        )

    zeroing_duration_s = config.data_sparsity.zeroing_duration_s
    sampling_frequency = config.dataset.sampling_frequency

    if zeroing_duration_s <= 0:
        logger.debug("No block zeroing applied.")
        return reshaped_data

    n_timesteps_to_zero = int(zeroing_duration_s * sampling_frequency)
    logger.debug(f"Zeroing {n_timesteps_to_zero} timesteps ({zeroing_duration_s}s).")

    _, n_timesteps, _ = reshaped_data.shape

    if n_timesteps_to_zero == 0:
        logger.warning("Zeroing duration too short; no timesteps will be zeroed.")
        return reshaped_data

    if n_timesteps_to_zero >= n_timesteps:
        logger.warning(
            f"Zeroing duration ({zeroing_duration_s}s) exceeds or equals the number of available timesteps ({n_timesteps})."
        )
        raise ValueError("Zeroing duration exceeds available timesteps.")

    start_idx = int(n_timesteps * 0.1)
    reshaped_data[:, start_idx : start_idx + n_timesteps_to_zero, :] = 0

    logger.debug(
        f"Zeroed {n_timesteps_to_zero} timesteps (duration: {zeroing_duration_s}s) starting at index {start_idx}."
    )
    return reshaped_data


def downsample_data(data: np.ndarray, config: MainConfig) -> np.ndarray:
    """
    Keep every ``downsampling_factor``-th timestep.

    Raises:
        ValueError: If the factor is not an integer in [1, n_timesteps] or does not
            divide n_timesteps.
    """
    if data.ndim != 3:
        raise ValueError("Input data must be a 3D array (n_samples, n_timesteps, n_features).")

    _, n_timesteps, _ = data.shape
    downsample_factor = config.data_sparsity.downsampling_factor

    if not isinstance(downsample_factor, int) or not (1 <= downsample_factor <= n_timesteps):
        raise ValueError(
            f"downsampling_factor must be an integer between 1 and {n_timesteps}, got {downsample_factor}."
        )

    if n_timesteps % downsample_factor != 0:
        raise ValueError(
            f"n_timesteps ({n_timesteps}) must be divisible by downsampling_factor ({downsample_factor})."
        )

    if downsample_factor > 1:
        data = data[:, ::downsample_factor, :]
        logger.debug(
            f"Downsampled data by a factor of {downsample_factor}. New shape: {data.shape}"
        )
    else:
        logger.debug("No downsampling applied.")

    return data


def simulate_bus_failure(reshaped_data: np.ndarray, config: MainConfig) -> np.ndarray:
    """
    Zero all channels of every relay connected to the failed bus
    (see ``BUS_TO_RELAY_MAPPING``; 0 means no failure).

    Raises:
        ValueError: If the array is not 3D or the bus id is unknown.
    """
    if reshaped_data.ndim != 3:
        raise ValueError("Input data must be a 3D array (n_samples, n_timesteps, n_features).")

    n_samples, n_timesteps, n_features = reshaped_data.shape

    if config.data_sparsity.bus_failure_id == 0:
        logger.debug("No bus failure applied.")
        return reshaped_data

    bus_failure_id = config.data_sparsity.bus_failure_id

    if not bus_failure_id:
        raise ValueError(
            f"bus_failure_ids must be a non-empty list of valid bus IDs. Got: {bus_failure_id}"
        )

    if bus_failure_id not in BUS_TO_RELAY_MAPPING:
        raise ValueError(
            f"Invalid bus ID: {bus_failure_id}. Must be in {list(BUS_TO_RELAY_MAPPING.keys())}"
        )
    if max(BUS_TO_RELAY_MAPPING[bus_failure_id]) * 6 > n_features:
        raise ValueError(
            f"Relay mapping for bus ID {bus_failure_id} exceeds the number of features ({n_features})."
        )

    for relay_id in BUS_TO_RELAY_MAPPING[bus_failure_id]:
        start_channel = relay_id * 6
        end_channel = start_channel + 6

        if end_channel > n_features:
            raise ValueError(
                f"Relay ID {relay_id} results in out-of-bounds feature indexing: {start_channel}-{end_channel} "
                f"(available features: {n_features}). Check BUS_TO_RELAY_MAPPING."
            )

        reshaped_data[:, :, start_channel:end_channel] = 0

    logger.debug(
        f"Simulated failure of bus {bus_failure_id}: "
        f"Set all associated relay features on relays {BUS_TO_RELAY_MAPPING[bus_failure_id]} to zero."
    )

    return reshaped_data


def simulate_phase_failure(
    reshaped_data: np.ndarray, config: MainConfig, feature_names: Optional[Sequence[str]] = None,
    *, select=channel_indices,
) -> np.ndarray:
    """
    Zero the channels of one phase at every relay.

    Only the channel types enabled by ``voltage_loss`` / ``current_loss`` are dropped;
    with both set, the phase is lost entirely (the paper's "phase measurement failure").
    Channels are found by name (``..._vol_L1_V``, ``..._cur_L1_A``).
    """
    if reshaped_data.ndim != 3:
        raise ValueError("Input data must be a 3D array (n_samples, n_timesteps, n_features).")

    phase_failure_id = config.data_sparsity.phase_failure_id

    if phase_failure_id == "None":
        logger.debug("No phase failure applied.")
        return reshaped_data

    if phase_failure_id not in _PHASE_NUMBER:
        raise ValueError(f"Invalid phase ID: {phase_failure_id}. Must be in ['A', 'B', 'C']")

    if config.data_sparsity.voltage_loss:
        voltage_indices = select(feature_names, "vol", phase_failure_id)
        reshaped_data[:, :, voltage_indices] = 0
        logger.debug(
            f"Simulated voltage failure of phase {phase_failure_id}: Set {len(voltage_indices)} voltage channels to zero."
        )

    if config.data_sparsity.current_loss:
        current_indices = select(feature_names, "cur", phase_failure_id)
        reshaped_data[:, :, current_indices] = 0
        logger.debug(
            f"Simulated current failure of phase {phase_failure_id}: Set {len(current_indices)} current channels to zero."
        )

    if not config.data_sparsity.voltage_loss and not config.data_sparsity.current_loss:
        logger.warning(
            f"Phase failure {phase_failure_id} specified, but both voltage_loss and current_loss are False. No changes made."
        )

    return reshaped_data


def apply_sparsity_transform(
    windows: np.ndarray, config: MainConfig, feature_names: Optional[Sequence[str]] = None,
    *, window_backend="legacy",
) -> Tuple[np.ndarray, Tuple[int, int, int]]:
    """
    Apply all configured sparsity scenarios and flatten the windows.

    Returns:
        - A 2D array (n_samples, n_timesteps * n_features) with sparsity applied.
        - The 3D shape after the transforms (downsampling changes n_timesteps).
        An invalid configuration returns an empty array and (0, 0, 0).
    """
    n_samples, n_timesteps, n_features = windows.shape
    if feature_names is not None and len(feature_names) != n_features:
        raise ChannelLayoutError(f"{len(feature_names)} feature names for {n_features} channels.")

    original_zero_ratio = 1 - np.count_nonzero(windows) / windows.size
    logger.debug(f"Original zeroed out ratio: {original_zero_ratio:.2%}")

    reshaped_data = windows.copy()
    shared = window_backend == "gridwaveforms"
    if shared and feature_names is None:
        raise ChannelLayoutError("GridWaveforms selection requires recorded channel names")
    select = gridwaveforms_channels if shared else channel_indices

    logger.info(f"Data sparsity scenario: {sparsity_tag(config)}")

    try:
        # Order matters: downsampling first, then channel masks, relay/bus failures,
        # temporal zeroing and finally the phase-specific failure.
        reshaped_data = downsample_data(reshaped_data, config)
        reshaped_data = apply_voltage_only_mask(reshaped_data, config, feature_names, select=select)
        reshaped_data = apply_current_only_mask(reshaped_data, config, feature_names, select=select)
        if shared:
            for relay in config.data_sparsity.relay_failure_ids:
                if relay:
                    reshaped_data[..., select(feature_names, relay=relay)] = 0
            bus = config.data_sparsity.bus_failure_id
            if bus:
                reshaped_data[..., select(feature_names, bus=bus)] = 0
        else:
            reshaped_data = simulate_protective_relay_failure(reshaped_data, config)
            reshaped_data = simulate_bus_failure(reshaped_data, config)
        reshaped_data = apply_block_zeroing_across_timesteps(reshaped_data, config)
        reshaped_data = simulate_phase_failure(reshaped_data, config, feature_names, select=select)

        n_samples, n_timesteps, n_features = reshaped_data.shape
        new_shape = (n_samples, n_timesteps, n_features)
        reshaped_data = reshaped_data.reshape(n_samples, n_timesteps * n_features)

    except ValueError as e:
        if shared:
            raise
        logger.error(f"Invalid data sparsity configuration: {e}")
        return np.array([]), (0, 0, 0)

    zeroed_ratio = 1 - np.count_nonzero(reshaped_data) / reshaped_data.size
    logger.debug(
        f"Final zeroed out ratio: {zeroed_ratio:.2%} (change: {zeroed_ratio - original_zero_ratio:.2%})"
    )

    return reshaped_data, new_shape
