from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BTC_SYMBOL = "BTC-USD"
START_DATE = "2016-01-01"
END_DATE = "2026-01-01"
DEFAULT_TRAIN_END_DATE = "2022-12-31"
DEFAULT_SEED = 42

FEATURE_COLUMNS = [
    "return_7d",
    "return_30d",
    "volatility_30d",
    "rsi_14",
]
TARGET_COLUMN = "target"
FORWARD_RETURN_COLUMN = "forward_return_1d"


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    data_dir: Path
    cache_dir: Path
    output_dir: Path
    model_dir: Path
    plot_dir: Path
    report_dir: Path

    @classmethod
    def from_package(cls) -> "ProjectPaths":
        root = Path(__file__).resolve().parents[1]
        data_dir = root / "data"
        output_dir = root / "outputs"
        return cls(
            root=root,
            data_dir=data_dir,
            cache_dir=data_dir / "cache",
            output_dir=output_dir,
            model_dir=output_dir / "models",
            plot_dir=output_dir / "plots",
            report_dir=output_dir / "reports",
        )

    @property
    def cache_file(self) -> Path:
        return self.cache_dir / "btc_usd_2016_2025.csv"

    def ensure_runtime_directories(self) -> None:
        for directory in (
            self.cache_dir,
            self.output_dir,
            self.model_dir,
            self.plot_dir,
            self.report_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)
