"""Repeat the 180-column timing comparison in a serial, interleaved schedule."""

from .scatter_calibration import evaluate, fit
from .scatter_depth_validation import configurations as tuned_configurations


def configurations():
    settings = []
    for spec in tuned_configurations():
        if spec["k"] != 80:
            continue
        budgets = [120, 160, 180]
        control = dict(geometry=spec["geometry"], k=80, angle=spec["angle"], seed=spec["seed"],
                       problem="plane", method="fixed_corrected", budgets=budgets)
        experiment = {**spec, "budgets": budgets}
        # Alternate order to avoid favoring the same method in every pair.
        settings.extend((control, experiment) if spec["seed"] % 4 == 3 else (experiment, control))
    return settings
