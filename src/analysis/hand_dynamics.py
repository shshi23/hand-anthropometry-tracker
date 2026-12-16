from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd


TIME_COLUMN = "camera_cfr_ns"

LANDMARK_REQUIRED_COLUMNS = {
    "camera",
    "landmark_id",
    "x_px",
    "y_px",
    TIME_COLUMN,
    "frame_detected",
}

METRICS_REQUIRED_COLUMNS = {
    "camera",
    TIME_COLUMN,
    "frame_detected",
}


def parse_arguments():
    """Разбор аргументов командной строки."""

    parser = argparse.ArgumentParser(
        description=(
            "Расчёт динамических параметров кисти: "
            "скоростей ориентиров, угловых скоростей и ROM."
        )
    )

    parser.add_argument(
        "--landmarks",
        type=Path,
        required=True,
        help="Путь к synchronized_landmarks.csv",
    )

    parser.add_argument(
        "--metrics",
        type=Path,
        required=True,
        help="Путь к hand_metrics.csv",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Директория для сохранения результатов",
    )

    parser.add_argument(
        "--max-gap-ms",
        type=float,
        default=75.0,
        help=(
            "Максимальный временной интервал между измерениями "
            "для расчёта скорости, мс. По умолчанию: 75."
        ),
    )

    return parser.parse_args()


def validate_columns(
    dataframe: pd.DataFrame,
    required_columns: set[str],
    filename: str,
):
    """Проверка наличия обязательных столбцов."""

    missing = required_columns - set(dataframe.columns)

    if missing:
        raise ValueError(
            f"В файле {filename} отсутствуют столбцы: "
            f"{', '.join(sorted(missing))}"
        )


def prepare_dataframe(
    dataframe: pd.DataFrame,
) -> pd.DataFrame:
    """Приведение временных и числовых столбцов к нужным типам."""

    dataframe = dataframe.copy()

    dataframe[TIME_COLUMN] = pd.to_numeric(
        dataframe[TIME_COLUMN],
        errors="coerce",
    )

    dataframe = dataframe.dropna(subset=[TIME_COLUMN])

    dataframe[TIME_COLUMN] = dataframe[TIME_COLUMN].astype("int64")

    if "frame_detected" in dataframe.columns:
        detected = pd.to_numeric(
            dataframe["frame_detected"],
            errors="coerce",
        )
        dataframe = dataframe[detected == 1].copy()

    return dataframe


def calculate_derivatives(
    dataframe: pd.DataFrame,
    value_columns: list[str],
    max_gap_ns: int,
) -> pd.DataFrame:
    """
    Расчёт производных по фактическим временным меткам.

    Используется центральная разность, если доступны оба соседних
    измерения. В противном случае используется односторонняя разность.

    Если временной интервал превышает max_gap_ns, производная
    для соответствующего участка не рассчитывается.
    """

    dataframe = dataframe.sort_values(TIME_COLUMN).copy()

    timestamps = dataframe[TIME_COLUMN].to_numpy(dtype=np.int64)
    values = dataframe[value_columns].apply(
        pd.to_numeric,
        errors="coerce",
    ).to_numpy(dtype=float)

    derivatives = np.full(values.shape, np.nan, dtype=float)

    count = len(dataframe)

    if count < 2:
        result = dataframe.copy()

        for column_index, column in enumerate(value_columns):
            result[f"{column}_velocity"] = derivatives[:, column_index]

        return result

    for i in range(count):

        previous_valid = False
        next_valid = False

        previous_index = i - 1
        next_index = i + 1

        if previous_index >= 0:
            dt_prev = (
                timestamps[i] - timestamps[previous_index]
            )

            previous_valid = (
                0 < dt_prev <= max_gap_ns
                and np.all(np.isfinite(values[i]))
                and np.all(np.isfinite(values[previous_index]))
            )

        if next_index < count:
            dt_next = (
                timestamps[next_index] - timestamps[i]
            )

            next_valid = (
                0 < dt_next <= max_gap_ns
                and np.all(np.isfinite(values[i]))
                and np.all(np.isfinite(values[next_index]))
            )

        if previous_valid and next_valid:
            dt = (
                timestamps[next_index]
                - timestamps[previous_index]
            ) / 1e9

            derivatives[i] = (
                values[next_index] - values[previous_index]
            ) / dt

        elif next_valid:
            dt = (
                timestamps[next_index] - timestamps[i]
            ) / 1e9

            derivatives[i] = (
                values[next_index] - values[i]
            ) / dt

        elif previous_valid:
            dt = (
                timestamps[i] - timestamps[previous_index]
            ) / 1e9

            derivatives[i] = (
                values[i] - values[previous_index]
            ) / dt

    result = dataframe.copy()

    for column_index, column in enumerate(value_columns):
        result[f"{column}_velocity"] = derivatives[:, column_index]

    return result


def calculate_landmark_velocities(
    landmarks: pd.DataFrame,
    max_gap_ns: int,
) -> pd.DataFrame:
    """Расчёт скоростей перемещения ориентиров кисти."""

    group_columns = ["camera", "landmark_id"]

    if "hand_index" in landmarks.columns:
        group_columns.append("hand_index")

    results = []

    for _, group in landmarks.groupby(
        group_columns,
        dropna=False,
        sort=False,
    ):
        calculated = calculate_derivatives(
            group,
            value_columns=["x_px", "y_px"],
            max_gap_ns=max_gap_ns,
        )

        calculated["vx_px_s"] = calculated.pop("x_px_velocity")
        calculated["vy_px_s"] = calculated.pop("y_px_velocity")

        calculated["speed_px_s"] = np.sqrt(
            calculated["vx_px_s"] ** 2
            + calculated["vy_px_s"] ** 2
        )

        results.append(calculated)

    if not results:
        return pd.DataFrame()

    result = pd.concat(results, ignore_index=True)

    preferred_columns = [
        "sync_index",
        "camera",
        "source_frame_index",
        TIME_COLUMN,
        "camera_timestamp_ns",
        "session_slot",
        "hand_index",
        "landmark_id",
        "x_px",
        "y_px",
        "vx_px_s",
        "vy_px_s",
        "speed_px_s",
    ]

    columns = [
        column
        for column in preferred_columns
        if column in result.columns
    ]

    return result[columns].sort_values(
        ["camera", "landmark_id", TIME_COLUMN]
    ).reset_index(drop=True)


def calculate_angular_dynamics(
    metrics: pd.DataFrame,
    max_gap_ns: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Расчёт угловых скоростей и диапазонов движения суставов."""

    angle_columns = [
        column
        for column in metrics.columns
        if column.endswith("_flexion_deg")
    ]

    if not angle_columns:
        raise ValueError(
            "В hand_metrics.csv не найдены столбцы углов "
            "с окончанием '_flexion_deg'."
        )

    velocity_results = []
    summary_results = []

    for camera, camera_data in metrics.groupby(
        "camera",
        sort=False,
    ):
        camera_data = camera_data.sort_values(TIME_COLUMN)

        for angle_column in angle_columns:

            valid = camera_data.dropna(
                subset=[angle_column, TIME_COLUMN]
            ).copy()

            if valid.empty:
                continue

            calculated = calculate_derivatives(
                valid,
                value_columns=[angle_column],
                max_gap_ns=max_gap_ns,
            )

            velocity_column = f"{angle_column}_velocity"

            output = pd.DataFrame({
                "camera": calculated["camera"],
                "sync_index": (
                    calculated["sync_index"]
                    if "sync_index" in calculated.columns
                    else np.nan
                ),
                "source_frame_index": (
                    calculated["source_frame_index"]
                    if "source_frame_index" in calculated.columns
                    else np.nan
                ),
                TIME_COLUMN: calculated[TIME_COLUMN],
                "camera_timestamp_ns": calculated["camera_timestamp_ns"] if "camera_timestamp_ns" in calculated.columns else np.nan,
                "session_slot": calculated["session_slot"] if "session_slot" in calculated.columns else np.nan,
                "joint_angle": angle_column,
                "angle_deg": calculated[angle_column],
                "angular_velocity_deg_s": calculated[
                    velocity_column
                ],
            })

            velocity_results.append(output)

            angles = pd.to_numeric(
                valid[angle_column],
                errors="coerce",
            ).dropna()

            if angles.empty:
                continue

            summary_results.append({
                "camera": camera,
                "joint_angle": angle_column,
                "sample_count": len(angles),
                "min_angle_deg": angles.min(),
                "max_angle_deg": angles.max(),
                "rom_deg": angles.max() - angles.min(),
                "max_abs_angular_velocity_deg_s": (
                    calculated[velocity_column].abs().max()
                ),
            })

    velocities = (
        pd.concat(velocity_results, ignore_index=True)
        if velocity_results
        else pd.DataFrame()
    )

    summary = pd.DataFrame(summary_results)

    return velocities, summary


def main():
    args = parse_arguments()

    landmarks_path = args.landmarks.expanduser()
    metrics_path = args.metrics.expanduser()
    output_dir = args.output_dir.expanduser()

    if args.max_gap_ms <= 0:
        raise ValueError("--max-gap-ms должен быть больше нуля.")

    if not landmarks_path.is_file():
        raise FileNotFoundError(
            f"Файл координат не найден: {landmarks_path}"
        )

    if not metrics_path.is_file():
        raise FileNotFoundError(
            f"Файл антропометрических параметров не найден: "
            f"{metrics_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("Загрузка исходных данных...")

    landmarks = pd.read_csv(landmarks_path)
    metrics = pd.read_csv(metrics_path)

    validate_columns(
        landmarks,
        LANDMARK_REQUIRED_COLUMNS,
        landmarks_path.name,
    )

    validate_columns(
        metrics,
        METRICS_REQUIRED_COLUMNS,
        metrics_path.name,
    )

    landmarks = prepare_dataframe(landmarks)
    metrics = prepare_dataframe(metrics)

    max_gap_ns = int(args.max_gap_ms * 1_000_000)

    print("Расчёт скоростей ориентиров...")

    landmark_velocities = calculate_landmark_velocities(
        landmarks,
        max_gap_ns,
    )

    print("Расчёт угловых скоростей и ROM...")

    angular_velocities, dynamics_summary = calculate_angular_dynamics(
        metrics,
        max_gap_ns,
    )

    landmark_output = output_dir / "landmark_velocities.csv"
    angular_output = output_dir / "joint_angular_velocities.csv"
    summary_output = output_dir / "hand_dynamics_summary.csv"

    landmark_velocities.to_csv(
        landmark_output,
        index=False,
        encoding="utf-8-sig",
    )

    angular_velocities.to_csv(
        angular_output,
        index=False,
        encoding="utf-8-sig",
    )

    dynamics_summary.to_csv(
        summary_output,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nОбработка завершена.")
    print(f"Скорости ориентиров: {landmark_output}")
    print(f"Угловые скорости: {angular_output}")
    print(f"Сводка ROM: {summary_output}")
    print(f"\nМаксимальный временной разрыв: {args.max_gap_ms} мс")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nОшибка: {error}", file=sys.stderr)
        sys.exit(1)
