"""Summarize paired false trips and own-line controls from the capacitor pilot."""

import argparse
import json
from pathlib import Path

import pandas as pd

ALGORITHMS = ("current_pickup", "learned_detector")
CONDITIONS = ("clean", "measurement_gap")


def summarize(eligibility, episodes):
    if not eligibility.sample_id.is_unique:
        raise ValueError("Eligibility audit contains duplicate episode IDs")
    selected = eligibility[eligibility.eligible & eligibility.split.eq("evaluation")]
    scenarios = selected.set_index("sample_id").scenario
    capacitor_ids = sorted(scenarios[scenarios.eq("switching_restraint")].index)
    control_ids = sorted(scenarios[scenarios.eq("required_trip")].index)
    if not capacitor_ids or not control_ids or len(capacitor_ids) + len(control_ids) != len(scenarios):
        raise ValueError("Expected capacitor and own-line validation cohorts")
    seen = pd.MultiIndex.from_frame(episodes[["sample_id", "algorithm", "condition"]])
    expected = pd.MultiIndex.from_product([scenarios.index, ALGORITHMS, CONDITIONS])
    if not seen.is_unique or set(seen) != set(expected):
        raise ValueError("Replay rows do not match the eligible episode/algorithm/condition pairs")
    if not episodes.scenario.eq(episodes.sample_id.map(scenarios)).all():
        raise ValueError("Replay scenarios do not match the eligibility audit")
    hashes = episodes.groupby(["sample_id", "condition"]).waveform_sha256
    if episodes.waveform_sha256.isna().any() or not hashes.nunique().eq(1).all():
        raise ValueError("Algorithms did not receive identical waveforms")

    reports = {}
    for algorithm in ALGORITHMS:
        by_episode = episodes[episodes.algorithm.eq(algorithm)].set_index(["condition", "sample_id"])
        clean = by_episode.loc["clean"].loc[capacitor_ids].first_trip_sample.notna()
        gap = by_episode.loc["measurement_gap"].loc[capacitor_ids].first_trip_sample.notna()
        reports[algorithm] = {
            "capacitor_episodes": len(capacitor_ids),
            "false_trips": {"clean": int(clean.sum()), "measurement_gap": int(gap.sum())},
            "paired_counts": {
                "restrained_in_both": int((~clean & ~gap).sum()),
                "false_trip_only_when_gapped": int((~clean & gap).sum()),
                "false_trip_only_when_clean": int((clean & ~gap).sum()),
                "false_trip_in_both": int((clean & gap).sum()),
            },
            "gap_only_episode_ids": clean.index[~clean & gap].tolist(),
            "clean_only_episode_ids": clean.index[clean & ~gap].tolist(),
            "own_line_controls": {
                condition: {
                    "episodes": len(control_ids),
                    "timing_outcomes": by_episode.loc[condition].loc[
                        control_ids, "decision_timing_reason"
                    ].value_counts().sort_index().to_dict(),
                }
                for condition in CONDITIONS
            },
        }
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--eligibility", type=Path, required=True)
    parser.add_argument("--episodes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = summarize(pd.read_csv(args.eligibility), pd.read_csv(args.episodes))
        with args.out.open("x") as stream:
            json.dump(report, stream, indent=2)
            stream.write("\n")
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"Capacitor summary failed: {exc}\n")


if __name__ == "__main__":
    main()
