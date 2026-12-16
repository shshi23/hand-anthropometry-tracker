import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path


# MediaPipe Hands: индексы основных ориентиров
FINGERS = {
    "thumb":  [1, 2, 3, 4],
    "index":  [5, 6, 7, 8],
    "middle": [9, 10, 11, 12],
    "ring":   [13, 14, 15, 16],
    "little": [17, 18, 19, 20],
}


def distance(p1, p2):
    """Евклидово расстояние между двумя точками в пикселях."""
    if p1 is None or p2 is None:
        return None

    return math.hypot(p2[0] - p1[0], p2[1] - p1[1])


def joint_angle(a, b, c):
    """
    Угол ABC в градусах.
    Точка B является вершиной угла.
    """
    if a is None or b is None or c is None:
        return None

    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])

    len1 = math.hypot(*v1)
    len2 = math.hypot(*v2)

    if len1 == 0 or len2 == 0:
        return None

    cosine = (
        v1[0] * v2[0] + v1[1] * v2[1]
    ) / (len1 * len2)

    # Защита от погрешностей вычислений
    cosine = max(-1.0, min(1.0, cosine))

    return math.degrees(math.acos(cosine))

def flexion_angle(a, b, c):
    """Угол сгибания относительно прямого положения."""
    angle = joint_angle(a, b, c)

    if angle is None:
        return None

    return 180.0 - angle

def calculate_metrics(landmarks):
    """
    Рассчитывает геометрические параметры кисти
    по словарю {landmark_id: (x_px, y_px)}.
    """

    result = {}

    def get_point(index):
        return landmarks.get(index)

    # -------------------------------------------------
    # 1. Общие размеры ладони
    # -------------------------------------------------

    result["palm_width_px"] = distance(
        get_point(5), get_point(17)
    )

    result["palm_length_px"] = distance(
        get_point(0), get_point(9)
    )

    # -------------------------------------------------
    # 2. Длины фаланг и пальцев
    # -------------------------------------------------

    # Большой палец
    thumb_ids = FINGERS["thumb"]
    p1, p2, p3, p4 = [get_point(i) for i in thumb_ids]
    
    result["thumb_metacarpal_segment_px"] = distance(p1, p2)
    result["thumb_proximal_phalanx_px"] = distance(p2, p3)
    result["thumb_distal_phalanx_px"] = distance(p3, p4)
    result["thumb_length_px"] = distance(p1, p4)
    
    # Остальные пальцы
    for finger_name, ids in list(FINGERS.items())[1:]:
        p1, p2, p3, p4 = [get_point(i) for i in ids]
    
        result[f"{finger_name}_proximal_phalanx_px"] = distance(p1, p2)
        result[f"{finger_name}_middle_phalanx_px"] = distance(p2, p3)
        result[f"{finger_name}_distal_phalanx_px"] = distance(p3, p4)
    
        result[f"{finger_name}_length_px"] = distance(p1, p4)

    # -------------------------------------------------
    # 3. Углы суставов
    # -------------------------------------------------

    # Большой палец
    result["thumb_mcp_flexion_deg"] = flexion_angle(
        get_point(1), get_point(2), get_point(3)
    )

    result["thumb_ip_flexion_deg"] = flexion_angle(
        get_point(2), get_point(3), get_point(4)
    )

    # Остальные пальцы
    for finger_name, ids in list(FINGERS.items())[1:]:
        mcp, pip, dip, tip = [get_point(i) for i in ids]

        result[f"{finger_name}_mcp_flexion_deg"] = flexion_angle(
            get_point(0), mcp, pip
        )

        result[f"{finger_name}_pip_flexion_deg"] = flexion_angle(
            mcp, pip, dip
        )

        result[f"{finger_name}_dip_flexion_deg"] = flexion_angle(
            pip, dip, tip
        )

    return result


def process_file(input_path, output_path):
    groups = defaultdict(list)

    # Чтение исходных координат
    with open(input_path, "r", newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)

        required = {
            "sync_index",
            "reference_timestamp_ns",
            "camera",
            "source_frame_index",
            "camera_timestamp_ns",
            "camera_cfr_ns",
            "session_slot",
            "delta_ms",
            "frame_detected",
            "landmark_id",
            "x_px",
            "y_px",
        }

        missing = required - set(reader.fieldnames or [])

        if missing:
            raise ValueError(
                f"В исходном CSV отсутствуют столбцы: {sorted(missing)}"
            )

        for row in reader:
            key = (int(row["sync_index"]), row["camera"])
            groups[key].append(row)

    output_rows = []

    for (sync_index, camera), rows in sorted(groups.items()):
        first = rows[0]

        landmarks = {}

        detected = first["frame_detected"] == "1"

        if detected:
            for row in rows:
                landmark_id = int(row["landmark_id"])

                x = float(row["x_px"])
                y = float(row["y_px"])

                landmarks[landmark_id] = (x, y)

        metrics = calculate_metrics(landmarks) if detected else {}

        output_row = {
            "sync_index": sync_index,
            "camera": camera,
            "source_frame_index": first["source_frame_index"],
            "reference_timestamp_ns": first["reference_timestamp_ns"],
            "camera_timestamp_ns": first["camera_timestamp_ns"],
            "camera_cfr_ns": first["camera_cfr_ns"],
            "session_slot": first["session_slot"],
            "delta_ms": first["delta_ms"],
            "frame_detected": int(detected),
            "landmarks_count": len(landmarks),
        }

        output_row.update(metrics)
        output_rows.append(output_row)

    metric_columns = [
        "palm_width_px",
        "palm_length_px",
        "thumb_metacarpal_segment_px",
        "thumb_proximal_phalanx_px",
        "thumb_distal_phalanx_px",
        "thumb_length_px",
    ]

    for finger_name in list(FINGERS)[1:]:
        metric_columns.extend([
            f"{finger_name}_proximal_phalanx_px",
            f"{finger_name}_middle_phalanx_px",
            f"{finger_name}_distal_phalanx_px",
            f"{finger_name}_length_px",
        ])

    metric_columns.extend([
        "thumb_mcp_flexion_deg",
        "thumb_ip_flexion_deg",
    ])

    for finger_name in list(FINGERS)[1:]:
        metric_columns.extend([
            f"{finger_name}_mcp_flexion_deg",
            f"{finger_name}_pip_flexion_deg",
            f"{finger_name}_dip_flexion_deg",
        ])

    fieldnames = [
        "sync_index",
        "camera",
        "source_frame_index",
        "reference_timestamp_ns",
        "camera_timestamp_ns",
        "camera_cfr_ns",
        "session_slot",
        "delta_ms",
        "frame_detected",
        "landmarks_count",
    ] + metric_columns

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()

        for row in output_rows:
            writer.writerow(row)

    print("\nProcessing completed.")
    print(f"Input groups:  {len(groups)}")
    print(f"Output rows:   {len(output_rows)}")
    print(f"Output file:   {output_path}")

    detected_count = sum(row["frame_detected"] for row in output_rows)
    print(f"Detected hands: {detected_count}")
    print(f"Missing hands:  {len(output_rows) - detected_count}")


def main():
    parser = argparse.ArgumentParser(
        description="Calculate hand anthropometric parameters."
    )

    parser.add_argument(
        "--input",
        default="data/processed/static-pose/synchronized_landmarks.csv",
        help="Path to synchronized landmarks CSV",
    )

    parser.add_argument(
        "--output",
        default="data/processed/static-pose/hand_metrics.csv",
        help="Path to output CSV",
    )

    args = parser.parse_args()

    process_file(args.input, args.output)


if __name__ == "__main__":
    main()