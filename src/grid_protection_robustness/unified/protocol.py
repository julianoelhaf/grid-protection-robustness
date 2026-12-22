"""The harmonized grid: window x restriction x task x model x seed x fold.

Every fit has a key built from its content, so extending a stage never renumbers
existing fits, and a fit shared by two stages (Stage 0 is part of Stage 1) runs once.
"""

import hashlib

import pandas as pd

WINDOWS = (10, 20, 30, 40, 50)
RATE = 6400
TASKS = ("fd", "fli", "fc", "fl")
MODELS = ("rf", "mlp")
FOLDS = (1, 2, 3, 4, 5)
PUBLISHED_SEED = 42
EXTRA_SEEDS = (43, 44, 45, 46)
DECIMATION = (2, 4, 8, 16, 32, 64)
GAPS_MS = tuple(range(5, 50, 5))
CHANNEL_CONDITIONS = ("current_loss", "voltage_loss", "phase", "relay", "bus")
# Stage 2 repeats these at 50 ms with four more seeds.
HEADLINE = (
    ("complete", ""), ("current_loss", ""), ("voltage_loss", ""),
    ("phase", "A"), ("phase", "B"), ("phase", "C"), ("relay", "1"),
    ("bus", "1"), ("bus", "2"), ("bus", "3"),
    ("decimation", "16"), ("decimation", "64"), ("gap_ms", "20"), ("gap_ms", "40"),
)
# Small real-data check on the 20-episode smoke caches.
SMOKE = (("complete", ""), ("current_loss", ""), ("phase", "B"), ("decimation", "4"),
         ("gap_ms", "15"))
STAGES = ("0", "1", "2", "smoke")
COLUMNS = ["key", "window_ms", "condition", "value", "task", "model", "seed", "fold"]


def samples(window_ms):
    return round(window_ms * RATE / 1000)


def conditions():
    """The union of both published studies' restrictions, in report order."""
    out = [("complete", ""), ("current_loss", ""), ("voltage_loss", "")]
    out += [("phase", phase) for phase in "ABC"]
    out += [("relay", str(relay)) for relay in range(1, 9)]
    out += [("bus", str(bus)) for bus in (1, 2, 3)]
    out += [("decimation", str(factor)) for factor in DECIMATION]
    out += [("gap_ms", str(gap)) for gap in GAPS_MS]
    return out


def eligible(window_ms, condition, value):
    """A gap must be shorter than the window; a decimation factor must divide it."""
    if condition == "gap_ms":
        return int(value) < window_ms
    if condition == "decimation":
        return samples(window_ms) % int(value) == 0
    return True


def cells():
    rows = [(w, c, v) for w in WINDOWS for c, v in conditions() if eligible(w, c, v)]
    return pd.DataFrame(rows, columns=["window_ms", "condition", "value"])


def key(window_ms, condition, value, task, model, seed, fold):
    restriction = f"{condition}-{value}" if value else condition
    return f"w{window_ms}-{restriction}-{task}-{model}-s{seed}-f{fold}"


def _expand(cell_rows, seeds, folds=FOLDS):
    rows = [
        (key(w, c, v, t, m, s, f), w, c, v, t, m, s, f)
        for w, c, v in cell_rows for t in TASKS for m in MODELS for s in seeds for f in folds
    ]
    return pd.DataFrame(rows, columns=COLUMNS)


def fits(stage):
    """Fits of one stage, in a fixed order."""
    if stage == "0":
        return _expand([(w, "complete", "") for w in (10, 50)], (PUBLISHED_SEED,), (1,))
    if stage == "1":
        return _expand(cells().itertuples(index=False, name=None), (PUBLISHED_SEED,))
    if stage == "2":
        return _expand([(50, c, v) for c, v in HEADLINE], EXTRA_SEEDS)
    if stage == "smoke":
        return _expand([(20, c, v) for c, v in SMOKE], (PUBLISHED_SEED,))
    raise ValueError(f"Unknown stage {stage}; expected one of {STAGES}")


def all_fits():
    """Every fit any stage names, once."""
    frames = [fits(stage) for stage in STAGES]
    return pd.concat(frames, ignore_index=True).drop_duplicates("key").reset_index(drop=True)


def lookup(fit_key):
    table = all_fits().set_index("key")
    if fit_key not in table.index:
        raise ValueError(f"Unknown fit {fit_key}")
    row = table.loc[fit_key]
    return {"key": fit_key, **{name: row[name] for name in COLUMNS[1:]}}


def digest(frame):
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
