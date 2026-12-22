"""The four tasks, all read from one window cache before any restriction is applied.

fd   onset inside the window by more than 1 ms (cache ``fault``); all windows
fli  faulted line (``fault_target``, four lines); onset windows
fc   fault type, 10 classes plus 0 for windows without onset; all windows
fl   fault position in percent of line length (``sc_location``); onset windows
"""

import numpy as np

from fcl_robustness.constants import FAULT_CLASSES

ALL_WINDOWS = ("fd", "fc")
ONSET_WINDOWS = ("fli", "fl")
REGRESSION = ("fl",)


def rows(frame, task):
    if task in ALL_WINDOWS:
        return np.arange(len(frame))
    if task in ONSET_WINDOWS:
        return np.flatnonzero(frame["fault"].to_numpy() == 1)
    raise ValueError(f"Unknown task {task}")


def fault_classes(fault, sc_type, phase_select):
    out = np.zeros(len(fault), dtype=np.int64)
    for i, (onset, family, phase) in enumerate(zip(fault, sc_type, phase_select)):
        if onset:
            out[i] = FAULT_CLASSES[(int(family), int(phase))]
    return out


def target(frame, task):
    """Row indices into the cache and the target of each, in cache order."""
    index = rows(frame, task)
    part = frame.iloc[index]
    if task == "fd":
        y = part["fault"].to_numpy().astype(np.int64)
    elif task == "fli":
        y = part["fault_target"].to_numpy().astype(str)
    elif task == "fc":
        y = fault_classes(part["fault"].to_numpy(), part["sc_type"].to_numpy(),
                          part["phase_select"].to_numpy())
    else:
        # The DPSP run stored positions as float32; keep that rounding.
        y = part["sc_location"].to_numpy().astype(np.float32).astype(np.float64)
    return index, y
