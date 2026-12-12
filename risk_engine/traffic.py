import math

import config


def density_level(vehicle_count):
    """Maps a raw vehicle count to a density band using config.TRAFFIC_DENSITY_THRESHOLDS.
    Fractional counts fall into the band they are closest below (4.5 is still 'Low' when Low is 0-4); negative
    counts are treated as 0; a missing/NaN count raises ValueError instead of silently reporting the worst band.
    These bands are configured for this prototype, not calibrated against measured real-world
    traffic flow — treat the label as an experimental estimate, not a traffic-engineering figure."""
    try:
        n = float(vehicle_count)
    except (TypeError, ValueError):
        raise ValueError("vehicle_count must be a number") from None
    if math.isnan(n):
        raise ValueError("vehicle_count must be a number, not NaN")
    n = max(0.0, n)
    result = None
    for label, (lo, _hi) in config.TRAFFIC_DENSITY_THRESHOLDS.items():    # bands are ordered low -> high
        if result is None or n >= lo:
            result = label
    return result
