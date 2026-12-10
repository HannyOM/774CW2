"""Quality gate: decide whether a newly trained model (challenger) may replace
the one in service (champion)."""


def check_gate(challenger: dict, champion: dict | None, gate: dict) -> tuple[bool, list[str]]:
    """Return (passed, reasons for failing). Metrics are higher-is-better.

    1. Every gated metric must reach its absolute floor.
    2. If a champion exists, no gated metric may fall more than max_drop below it.
       Checking several metrics stops a model that wins on R² but misses slow
       incidents from being promoted.
    """
    reasons = []
    for metric, floor in gate["min"].items():
        if challenger[metric] < floor:
            reasons.append(f"{metric} {challenger[metric]:.3f} is below the floor {floor:.3f}")
    if champion:
        for metric, drop in gate["max_drop"].items():
            limit = champion[metric] - drop
            if challenger[metric] < limit:
                reasons.append(f"{metric} {challenger[metric]:.3f} is worse than champion "
                               f"{champion[metric]:.3f} by more than {drop:.3f}")
    return not reasons, reasons
