"""Score the same first-trip evidence against two distinct requirements."""


def score_trip(episode, trip_sample, plan):
    latency_ms = None
    if not episode.should_trip:
        correctness = ("pass", "correct_restraint") if trip_sample is None else ("fail", "false_trip")
        timing = ("not_applicable", "restraint_episode")
    elif trip_sample is None:
        correctness = timing = ("fail", "missed_trip")
    else:
        delay = trip_sample - episode.onset_sample
        latency_ms = 1000 * delay / plan.sampling_frequency_hz
        if delay < 0:
            correctness = timing = ("fail", "premature_trip")
        else:
            correctness = ("pass", "required_trip")
            timing = ("pass", "on_time") if delay <= plan.deadline_samples else ("fail", "late_trip")

    return {
        "first_trip_sample": trip_sample,
        "latency_ms": latency_ms,
        "trip_correctness": correctness[0],
        "trip_correctness_reason": correctness[1],
        "decision_timing": timing[0],
        "decision_timing_reason": timing[1],
    }
