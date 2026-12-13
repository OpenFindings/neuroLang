"""Personal BCI calibration package."""

from neurolang.calibration.model import (
    LinearProbe,
    PersonalCalibration,
    compute_feature_stats,
    fit_logistic_probe,
)
from neurolang.calibration.protocol import (
    CalibrationConfig,
    ERN_CALIBRATION_TRIALS,
    LOAD_CALIBRATION_PROMPTS,
    calibrate_from_labeled_recording,
    extract_calibration_features,
    run_calibration_session,
)

__all__ = [
    "CalibrationConfig",
    "ERN_CALIBRATION_TRIALS",
    "LOAD_CALIBRATION_PROMPTS",
    "LinearProbe",
    "PersonalCalibration",
    "calibrate_from_labeled_recording",
    "compute_feature_stats",
    "extract_calibration_features",
    "fit_logistic_probe",
    "run_calibration_session",
]
