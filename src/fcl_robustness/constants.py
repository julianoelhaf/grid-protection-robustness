"""
Channel layout, label values and fault-class mapping for PROTECT-90.

The 48 input channels are 8 protective relays x 6 channels, in relay order
Bus 1 (2 relays), Bus 2 (4 relays), Bus 3 (2 relays).
"""

# ==========================================
# Channel Definitions (within one 6-channel relay block)
# ==========================================
# PROTECT-90 stores each relay block as [cur_L1, cur_L2, cur_L3, vol_L1, vol_L2, vol_L3].
# The masks in data_sparsity select channels by name, not by these positions. Up to
# release 1.0.0 the two lists were swapped, so the "voltage loss" scenario removed the
# currents and "current loss" the voltages (the phase scenario, which drops both, was
# unaffected).
CURRENT_CHANNELS = [0, 1, 2]
VOLTAGE_CHANNELS = [3, 4, 5]

# Relays (0-indexed) whose measurements reach each substation (bus).
BUS_TO_RELAY_MAPPING = {1: [0, 1], 2: [2, 3, 4, 5], 3: [6, 7]}

# ==========================================
# Window Labels
# ==========================================
LABEL_NO_FAULT_CLASS = 0
LABEL_FAULT_CLASS = 1

# Fault inception must lie at least this far (s) inside a window for it to count as faulted.
MIN_DELTA = 0.001

# Maps each prediction target to its task type.
FAULT_TARGET_TASK_TYPE = {
    "fault_class": "classification",
    "fault_location": "localization",  # regression
}

# ==========================================
# Fault Class Mapping
# ==========================================
# (sc_type, phase_select) -> fault class. Class 0 is reserved for "no fault".
FAULT_CLASSES = {
    # 3-phase short circuit (sc_type 0), symmetric
    (0, 0): 1,
    (0, 1): 1,
    (0, 2): 1,
    # 2-phase short circuit (sc_type 1)
    (1, 0): 2,  # L1-L2
    (1, 1): 3,  # L2-L3
    (1, 2): 4,  # L3-L1
    # 1-phase to ground (sc_type 2)
    (2, 0): 5,  # L1-E
    (2, 1): 6,  # L2-E
    (2, 2): 7,  # L3-E
    # 2-phase to ground (sc_type 3)
    (3, 0): 8,  # L1-L2-E
    (3, 1): 9,  # L2-L3-E
    (3, 2): 10,  # L3-L1-E
}
