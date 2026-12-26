import os
from glob import glob
from pathlib import Path

import numpy as np
import scipy.io as sio


ABIDE1_MAT_DIR = "./data/ABIDE1"
ABIDE1_AAL_FIELD = "bold_aal"


def healthCheckOnRoiSignal(roiSignal):
    return roiSignal.shape[1] > 128


def _subject_id_from_mat_path(path):
    stem = Path(path).stem
    parts = stem.split("_")
    for part in parts:
        if part.isdigit():
            return int(part)
    digits = "".join(char for char in stem if char.isdigit())
    return int(digits) if digits else len(stem)


def abide1Loader(atlas, targetTask, sort=True):
    if atlas != "aal":
        raise ValueError(
            "This submission only supports the ABIDE1 AAL atlas, got: {}".format(atlas)
        )
    if targetTask != "disease":
        raise ValueError(
            "This submission only supports ABIDE1 disease classification, got: {}".format(
                targetTask
            )
        )

    mat_files = sorted(glob(os.path.join(ABIDE1_MAT_DIR, "*.mat")))
    if not mat_files:
        raise FileNotFoundError(
            "No ABIDE1 .mat files were found in {}".format(ABIDE1_MAT_DIR)
        )

    signals = []
    labels = []
    subjectIds = []
    sites = []

    for mat_file in mat_files:
        data = sio.loadmat(mat_file)
        if ABIDE1_AAL_FIELD not in data:
            continue

        timeseries = data[ABIDE1_AAL_FIELD].T
        label = int(np.squeeze(data["label"]))
        site = int(np.squeeze(data["site"])) if "site" in data else -1

        if healthCheckOnRoiSignal(timeseries):
            signals.append(timeseries)
            labels.append(label)
            subjectIds.append(_subject_id_from_mat_path(mat_file))
            sites.append(site)

    return signals, labels, subjectIds, sites


def _sampleCropStart(timeLength, dynamicLength):
    maxStart = timeLength - dynamicLength
    if maxStart < 0:
        raise ValueError("Timeseries length {} is shorter than dynamicLength {}".format(timeLength, dynamicLength))
    if maxStart == 0:
        return 0
    return np.random.randint(0, maxStart + 1)


def normalize_roi_signal(subject):
    timeseries = subject
    std = np.std(timeseries, axis=1, keepdims=True)

    epsilon = 1e-8
    std = np.where(std < epsilon, 1.0, std)

    timeseries = (timeseries - np.mean(timeseries, axis=1, keepdims=True)) / std
    timeseries = np.nan_to_num(timeseries, 0)
    return timeseries
