"""Read either a complete course dataset or the bundled synthetic example."""

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
EXAMPLE = ROOT / "example"


def input_folder():
    if "CHARGING_INPUT_DIR" in os.environ:
        return Path(os.environ["CHARGING_INPUT_DIR"]).resolve()
    return ROOT / "input" if (ROOT / "input").is_dir() else EXAMPLE


def _column(frame, name, path):
    if name not in frame:
        raise ValueError(f"{path.name} needs a column named {name!r}")
    values = frame[name].to_numpy(dtype=float)
    if not values.size or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError(f"{path.name}: {name} must contain finite, non-negative values")
    return values


def distribution(folder, filename, field):
    path = folder / filename
    table = pd.read_csv(path, sep=";", decimal=",")
    values = _column(table, field, path)
    weights = _column(table, "Share of charging transactions", path)
    if weights.sum() <= 0 or not np.isfinite(weights.sum()):
        raise ValueError(f"{filename} needs a positive sum of weights")
    return values, weights / weights.sum()


@dataclass(frozen=True)
class Inputs:
    arrival_probs: np.ndarray
    energy: tuple
    connection: tuple
    winter: np.ndarray
    summer: np.ndarray


def read_inputs(folder=None):
    folder = Path(folder) if folder is not None else input_folder()
    hours, probs = distribution(folder, "arrival_hours.csv", "Arrival_hour")
    if not np.array_equal(hours, np.arange(24)):
        raise ValueError("arrival_hours.csv needs hours 0 through 23 in order")
    energy = distribution(folder, "charging_volume.csv", "Charging volume [kWh]")
    connection = distribution(folder, "connection_time.csv", "Connection time to charging station [h]")
    file = folder / "solar.xlsx"
    if file.exists():
        table = pd.read_excel(file, sheet_name="zon", engine="openpyxl")
    else:
        file = folder / "solar.csv"
        if not file.exists():
            raise FileNotFoundError(f"Expected solar.xlsx or solar.csv in {folder}")
        table = pd.read_csv(file, sep=";", decimal=",")
    if len(table) != 24:
        raise ValueError(f"{file.name} needs one row per hour, starting at midnight")
    return Inputs(
        probs,
        energy,
        connection,
        _column(table, "winterAVG", file),
        _column(table, "zomerAVG", file),
    )
