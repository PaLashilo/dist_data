"""Генерация, очистка и стандартизация измерений.

Крупный набор в репозиторий не пишется. Функция ``render_control_csv``
строит маленький контрольный файл, по которому считается контрольная сумма.
Параметры масштаба оцениваются только по рабочей части, которую передали
в ``clean_and_scale``.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA_CONFIG_PATH = ROOT / "configs" / "data.yaml"
RESULTS_DIR = ROOT / "results"


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    unit: str
    meaning: str


@dataclass(frozen=True)
class ModeSpec:
    name: str
    meaning: str
    weight: float
    mean: np.ndarray
    std: np.ndarray


@dataclass(frozen=True)
class DataConfig:
    seed: int
    n_objects: int
    n_control: int
    n_features: int
    control_float_decimals: int
    object_description: str
    id_description: str
    license_text: str
    features: tuple[FeatureSpec, ...]
    noise_fraction: float
    box_margin: float
    modes: tuple[ModeSpec, ...]
    n_sigma_clip: float
    generator_description: str

    @property
    def feature_names(self) -> list[str]:
        return [feature.name for feature in self.features]


@dataclass(frozen=True)
class RawData:
    ids: np.ndarray
    values: np.ndarray
    component: np.ndarray
    is_noise: np.ndarray
    noise_low: np.ndarray
    noise_high: np.ndarray


@dataclass(frozen=True)
class CleanedData:
    """Рабочая матрица после отбраковки неконечных значений и винзоризации."""

    ids: np.ndarray
    raw_clipped: np.ndarray
    scaled: np.ndarray
    component: np.ndarray
    is_noise: np.ndarray
    scaler_mean: np.ndarray
    scaler_std: np.ndarray
    clip_low: np.ndarray
    clip_high: np.ndarray
    n_dropped: int
    n_clipped: int
    kept_mask: np.ndarray


def load_data_config(path: Path = DATA_CONFIG_PATH) -> DataConfig:
    with path.open(encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    features = tuple(
        FeatureSpec(
            name=item["name"],
            unit=str(item["unit"]),
            meaning=item["meaning"].strip(),
        )
        for item in raw["features"]
    )
    modes = []
    for item in raw["generator"]["modes"]:
        mean = np.asarray(item["mean"], dtype=np.float64)
        std = np.asarray(item["std"], dtype=np.float64)
        modes.append(
            ModeSpec(
                name=item["name"],
                meaning=item["meaning"].strip(),
                weight=float(item["weight"]),
                mean=mean,
                std=std,
            )
        )
    config = DataConfig(
        seed=int(raw["seed"]),
        n_objects=int(raw["n_objects"]),
        n_control=int(raw["n_control"]),
        n_features=int(raw["n_features"]),
        control_float_decimals=int(raw["control_float_decimals"]),
        object_description=str(raw["object_description"]).strip(),
        id_description=str(raw["id_description"]).strip(),
        license_text=str(raw["license"]).strip(),
        features=features,
        noise_fraction=float(raw["generator"]["noise_fraction"]),
        box_margin=float(raw["generator"]["box_margin"]),
        modes=tuple(modes),
        n_sigma_clip=float(raw["outliers"]["n_sigma"]),
        generator_description=str(raw["generator"]["description"]).strip(),
    )
    _validate_config(config)
    return config


def _validate_config(config: DataConfig) -> None:
    if len(config.features) != config.n_features:
        raise ValueError("число описаний признаков не равно n_features")
    if config.n_control > 10_000:
        raise ValueError("контрольный набор больше 10 000 объектов")
    if config.n_objects < 1_000_000:
        raise ValueError("рабочий набор меньше 1 000 000 объектов")
    weight_sum = float(sum(mode.weight for mode in config.modes))
    if abs(weight_sum - 1.0) > 1e-6:
        raise ValueError(f"веса режимов должны давать 1, получено {weight_sum}")
    for mode in config.modes:
        if mode.mean.shape != (config.n_features,) or mode.std.shape != (config.n_features,):
            raise ValueError(f"режим {mode.name} имеет неверную размерность")
        if np.any(mode.std <= 0):
            raise ValueError(f"у режима {mode.name} неположительный std")


def noise_box(config: DataConfig) -> tuple[np.ndarray, np.ndarray]:
    """Прямоугольник сбоев зависит только от параметров режимов."""

    means = np.stack([mode.mean for mode in config.modes])
    stds = np.stack([mode.std for mode in config.modes])
    span = config.box_margin * stds.max(axis=0)
    return means.min(axis=0) - span, means.max(axis=0) + span


def generate_raw(n: int, config: DataConfig, seed: int | None = None) -> RawData:
    """Синтетические измерения. ``seed`` по умолчанию берётся из контракта."""

    if n < 0:
        raise ValueError("n не может быть отрицательным")
    used_seed = config.seed if seed is None else seed
    rng = np.random.default_rng(used_seed)
    weights = np.asarray([mode.weight for mode in config.modes], dtype=np.float64)
    weights = weights / weights.sum()
    means = np.stack([mode.mean for mode in config.modes])
    stds = np.stack([mode.std for mode in config.modes])
    component = rng.choice(len(config.modes), size=n, p=weights)
    is_noise = rng.random(n) < config.noise_fraction
    normal = rng.standard_normal(size=(n, config.n_features))
    values = means[component] + stds[component] * normal
    low, high = noise_box(config)
    uniform = rng.uniform(low, high, size=(n, config.n_features))
    values[is_noise] = uniform[is_noise]
    ids = np.arange(n, dtype=np.int64)
    return RawData(
        ids=ids,
        values=values,
        component=component.astype(np.int64),
        is_noise=is_noise,
        noise_low=low,
        noise_high=high,
    )


def clean_and_scale(
    values: np.ndarray,
    *,
    n_sigma: float,
    ids: np.ndarray | None = None,
    component: np.ndarray | None = None,
    is_noise: np.ndarray | None = None,
) -> CleanedData:
    """Отбраковка неконечных значений, винзоризация и z-шкала.

    Все оценки (границы и среднее со std) считаются по строкам ``values``.
    Вызывающий код передаёт сюда только рабочую часть.
    """

    matrix = np.asarray(values, dtype=np.float64)
    if matrix.ndim != 2:
        raise ValueError("ожидается матрица объекты × признаки")
    n_rows, n_features = matrix.shape
    if ids is None:
        ids = np.arange(n_rows, dtype=np.int64)
    if component is None:
        component = np.full(n_rows, -1, dtype=np.int64)
    if is_noise is None:
        is_noise = np.zeros(n_rows, dtype=bool)

    finite = np.isfinite(matrix).all(axis=1)
    n_dropped = int((~finite).sum())
    kept = matrix[finite]
    if len(kept) == 0:
        raise ValueError("после удаления неконечных значений не осталось строк")

    center = kept.mean(axis=0)
    spread = kept.std(axis=0)
    spread_safe = np.where(spread == 0.0, 1.0, spread)
    clip_low = center - n_sigma * spread_safe
    clip_high = center + n_sigma * spread_safe
    outside = (kept < clip_low) | (kept > clip_high)
    n_clipped = int(outside.any(axis=1).sum())
    clipped = np.clip(kept, clip_low, clip_high)

    scaler_mean = clipped.mean(axis=0)
    scaler_std = clipped.std(axis=0)
    scaler_std = np.where(scaler_std == 0.0, 1.0, scaler_std)
    scaled = (clipped - scaler_mean) / scaler_std

    return CleanedData(
        ids=np.asarray(ids)[finite],
        raw_clipped=clipped,
        scaled=scaled,
        component=np.asarray(component)[finite],
        is_noise=np.asarray(is_noise)[finite],
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
        clip_low=clip_low,
        clip_high=clip_high,
        n_dropped=n_dropped,
        n_clipped=n_clipped,
        kept_mask=finite,
    )


def feature_statistics(matrix: np.ndarray, names: list[str]) -> dict[str, dict[str, float]]:
    data = np.asarray(matrix, dtype=np.float64)
    stats: dict[str, dict[str, float]] = {}
    for index, name in enumerate(names):
        column = data[:, index]
        stats[name] = {
            "min": float(column.min()),
            "max": float(column.max()),
            "mean": float(column.mean()),
            "std": float(column.std()),
            "p01": float(np.quantile(column, 0.01)),
            "p50": float(np.quantile(column, 0.50)),
            "p99": float(np.quantile(column, 0.99)),
        }
    return stats


def kth_neighbor_distances(
    matrix: np.ndarray,
    *,
    kth: int,
    sample_size: int,
    seed: int,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Евклидово расстояние до k-го соседа на фиксированной подвыборке."""

    data = np.asarray(matrix, dtype=np.float64)
    indices = np.flatnonzero(mask) if mask is not None else np.arange(len(data))
    if len(indices) <= kth:
        return np.asarray([], dtype=np.float64)
    rng = np.random.default_rng(seed)
    if len(indices) > sample_size:
        indices = np.sort(rng.choice(indices, size=sample_size, replace=False))
    sample = data[indices]
    square = np.sum(sample * sample, axis=1, keepdims=True)
    distance2 = square + square.T - 2.0 * sample @ sample.T
    np.maximum(distance2, 0.0, out=distance2)
    np.fill_diagonal(distance2, np.inf)
    kth_square = np.partition(distance2, kth - 1, axis=1)[:, kth - 1]
    return np.sqrt(kth_square)


def _distance_summary(distances: np.ndarray) -> dict[str, float | int]:
    if len(distances) == 0:
        return {"n": 0}
    return {
        "n": int(len(distances)),
        "p50": float(np.quantile(distances, 0.50)),
        "p90": float(np.quantile(distances, 0.90)),
        "p95": float(np.quantile(distances, 0.95)),
        "p99": float(np.quantile(distances, 0.99)),
    }


@dataclass(frozen=True)
class PreparedData:
    config: DataConfig
    cleaned: CleanedData
    profile: dict


def prepare_matrix(
    raw: RawData,
    config: DataConfig,
    *,
    n_partitions: int,
    nn_sample_size: int = 2000,
    nn_kth: int = 5,
    nn_seed: int = 7,
) -> PreparedData:
    cleaned = clean_and_scale(
        raw.values,
        n_sigma=config.n_sigma_clip,
        ids=raw.ids,
        component=raw.component,
        is_noise=raw.is_noise,
    )
    names = config.feature_names
    raw_std = cleaned.raw_clipped.std(axis=0)
    scale_ratio = float(raw_std.max() / raw_std.min()) if np.all(raw_std > 0) else float("inf")
    inlier = ~cleaned.is_noise
    all_nn = kth_neighbor_distances(
        cleaned.scaled,
        kth=nn_kth,
        sample_size=nn_sample_size,
        seed=nn_seed,
    )
    inlier_nn = kth_neighbor_distances(
        cleaned.scaled,
        kth=nn_kth,
        sample_size=nn_sample_size,
        seed=nn_seed,
        mask=inlier,
    )
    noise_nn = kth_neighbor_distances(
        cleaned.scaled,
        kth=nn_kth,
        sample_size=min(nn_sample_size, int(cleaned.is_noise.sum())),
        seed=nn_seed,
        mask=cleaned.is_noise,
    )
    mode_names = [mode.name for mode in config.modes]
    shares = {}
    for index, name in enumerate(mode_names):
        shares[name] = int(np.sum(cleaned.component == index))
    profile = {
        "n_rows": int(len(cleaned.ids)),
        "n_generated": int(len(raw.ids)),
        "n_dropped_nonfinite": cleaned.n_dropped,
        "n_clipped_outliers": cleaned.n_clipped,
        "n_features": config.n_features,
        "n_partitions": int(n_partitions),
        "n_partitions_source": "config_until_spark_confirms",
        "seed": config.seed,
        "feature_names": names,
        "id_field": "id",
        "object": config.object_description,
        "license": config.license_text,
        "generator": {
            "name": "gaussian_mixture_with_uniform_glitches",
            "noise_fraction_configured": config.noise_fraction,
            "noise_fraction_realized": float(cleaned.is_noise.mean()),
            "noise_count": int(cleaned.is_noise.sum()),
            "mode_counts_not_used_as_features": shares,
            "noise_box_low": raw.noise_low.tolist(),
            "noise_box_high": raw.noise_high.tolist(),
        },
        "processing": {
            "nonfinite": "drop",
            "outliers": f"winsorize_{config.n_sigma_clip}_sigma_on_working_set",
            "scaling": "standard_fit_on_working_set_after_winsorize",
        },
        "scaler": {
            "mean": cleaned.scaler_mean.tolist(),
            "std": cleaned.scaler_std.tolist(),
            "fit_on": "working_set_only",
        },
        "clip_bounds": {
            "low": cleaned.clip_low.tolist(),
            "high": cleaned.clip_high.tolist(),
            "n_sigma": config.n_sigma_clip,
        },
        "features_before_scaling": feature_statistics(cleaned.raw_clipped, names),
        "features_after_scaling": feature_statistics(cleaned.scaled, names),
        "raw_std_max_over_min": scale_ratio,
        "nn_distance_scaled": {
            "kth": nn_kth,
            "sample_size": nn_sample_size,
            "seed": nn_seed,
            "all": _distance_summary(all_nn),
            "inliers": _distance_summary(inlier_nn),
            "noise": _distance_summary(noise_nn),
            "note": (
                "Расстояние до k-го соседа на подвыборке стандартизованных "
                "признаков. Это описание плотности, а не параметр обучения."
            ),
        },
    }
    return PreparedData(config=config, cleaned=cleaned, profile=profile)


def render_control_csv(config: DataConfig | None = None) -> str:
    """Текст контрольного CSV. Байты этого текста дают контрольную сумму."""

    config = load_data_config() if config is None else config
    raw = generate_raw(config.n_control, config, seed=config.seed)
    decimals = config.control_float_decimals
    header = ["id", *config.feature_names]
    lines = [",".join(header)]
    for index in range(len(raw.ids)):
        cells = [str(int(raw.ids[index]))]
        cells.extend(f"{value:.{decimals}f}" for value in raw.values[index])
        lines.append(",".join(cells))
    return "\n".join(lines) + "\n"


def write_control_set(config: DataConfig | None = None) -> Path:
    config = load_data_config() if config is None else config
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    text = render_control_csv(config)
    path = RESULTS_DIR / "control_set.csv"
    path.write_text(text, encoding="utf-8")
    digest = _sha256_text(text)
    (RESULTS_DIR / "control_set.sha256").write_text(
        f"{digest}  control_set.csv\n",
        encoding="utf-8",
    )
    return path


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_profile(profile: dict, path: Path | None = None) -> Path:
    target = RESULTS_DIR / "data_profile.json" if path is None else path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(profile, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def main() -> None:
    config = load_data_config()
    path = write_control_set(config)
    digest = (RESULTS_DIR / "control_set.sha256").read_text(encoding="utf-8").split()[0]
    experiment_path = ROOT / "configs" / "experiment.yaml"
    with experiment_path.open(encoding="utf-8") as handle:
        experiment = yaml.safe_load(handle)
    print(f"контрольный набор: {path}")
    print(f"строк данных: {config.n_control}")
    print(f"sha256: {digest}")
    print(
        "полный набор из "
        f"{config.n_objects} объектов в файл не пишется; "
        "считаю профиль в памяти"
    )
    raw = generate_raw(config.n_objects, config)
    prepared = prepare_matrix(
        raw,
        config,
        n_partitions=int(experiment["num_partitions"]),
        nn_sample_size=int(experiment["nn_sample_size"]),
        nn_kth=int(experiment["nn_kth"]),
        nn_seed=int(experiment["nn_seed"]),
    )
    profile_path = write_profile(prepared.profile)
    print(
        f"профиль: {profile_path} "
        f"n={prepared.profile['n_rows']} d={prepared.profile['n_features']} "
        f"сбои={prepared.profile['generator']['noise_fraction_realized']:.4f}"
    )


if __name__ == "__main__":
    main()
