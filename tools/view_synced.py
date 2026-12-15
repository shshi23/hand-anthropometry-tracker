#!/usr/bin/env python3
"""
Визуальная проверка синхронизации: 4 синхронизированных видео в сетке 2x2.

Пример запуска:
    python tools/view_synced.py data/recordings/static-pose/synchronized

Ожидает в папке:
    cam_1_synced.mp4 ... cam_4_synced.mp4
    sync_manifest.csv

Управление:
    Space   пауза / продолжить
    ← / →   шаг назад / вперёд (по 1 синхронному кадру)
    r       рестарт с начала
    q / Esc выход
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

def load_manifest(path: Path):
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if not rows:
        raise RuntimeError(f"Manifest is empty: {path}")
    cam_names = sorted(
        {
            k[: -len("_frame_index")]
            for k in rows[0].keys()
            if k.endswith("_frame_index") and k != "reference_frame_index"
        }
    )
    return rows, cam_names

def open_videos(sync_dir: Path, cam_names: list[str]):
    caps = {}
    for name in cam_names:
        p = sync_dir / f"{name}_synced.mp4"
        if not p.exists():
            raise FileNotFoundError(f"Missing synchronized video: {p}")
        cap = cv2.VideoCapture(str(p))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open: {p}")
        caps[name] = cap
    return caps


def draw_tile(frame, name: str, sync_index: int, ref_ts_ns: int,
              delta_ms: float, tile_w: int, tile_h: int):
    """Рисует один кадр с подписями и возвращает тайл фиксированного размера."""
    h, w = frame.shape[:2]
    scale = min(tile_w / w, tile_h / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)

    tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
    y0 = (tile_h - nh) // 2
    x0 = (tile_w - nw) // 2
    tile[y0:y0 + nh, x0:x0 + nw] = resized

    # подписи
    cv2.rectangle(tile, (0, 0), (tile_w, 28), (0, 0, 0), -1)
    cv2.putText(tile, f"{name}  sync#{sync_index}", (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

    delta_color = (0, 255, 0) if abs(delta_ms) < 1.0 else (
        (0, 255, 255) if abs(delta_ms) < 10.0 else (0, 0, 255)
    )
    cv2.putText(tile, f"delta={delta_ms:+.3f} ms", (6, tile_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, delta_color, 1, cv2.LINE_AA)

    # таймстамп референса
    cv2.putText(tile, f"ref_ts={ref_ts_ns} ns", (tile_w - 220, tile_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

    return tile


def main() -> int:
    ap = argparse.ArgumentParser(description="View 4 synchronized videos in a 2x2 grid.")
    ap.add_argument("sync_dir", type=Path,
                    help="Folder with *_synced.mp4 and sync_manifest.csv")
    ap.add_argument("--tile-width", type=int, default=640)
    ap.add_argument("--tile-height", type=int, default=480)
    ap.add_argument("--start-index", type=int, default=0,
                    help="Start at this sync_index (default 0)")
    args = ap.parse_args()

    sync_dir = args.sync_dir.expanduser().resolve()
    manifest_path = sync_dir / "sync_manifest.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    rows, cam_names = load_manifest(manifest_path)
    if len(cam_names) != 4:
        print(f"WARNING: expected 4 cameras, found {len(cam_names)}: {cam_names}")

    caps = open_videos(sync_dir, cam_names)
    n = len(rows)
    idx = max(0, min(args.start_index, n - 1))
    paused = False

    tile_w, tile_h = args.tile_width, args.tile_height
    win = "Synchronized view  |  Space=pause  <-/->=step  r=restart  q=quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, tile_w * 2, tile_h * 2)

    # предзагрузим все кадры выбранных видео? Нет — читаем по индексу.
    # Для точного шага назад проще переоткрывать, но для 2к кадров это ок:
    # держим текущие кадры и при шаге назад перечитываем.

    def read_frame_at(cap: cv2.VideoCapture, target_index: int):
        """Последовательно читает до target_index (cap позиционируется вперёд)."""
        cur = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if cur > target_index:
            cap.set(cv2.CAP_PROP_POS_FRAMES, target_index)
        elif cur < target_index:
            for _ in range(target_index - cur):
                if not cap.grab():
                    break
        ok, frame = cap.read()
        return frame if ok else None

    def render(i: int):
        row = rows[i]
        ref_ts = int(row["reference_timestamp_ns"])
        tiles = []
        for name in cam_names:
            frame = read_frame_at(caps[name], i)
            if frame is None:
                frame = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
                cv2.putText(frame, "EOF", (tile_w // 2 - 20, tile_h // 2),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            delta = float(row[f"{name}_delta_ms"]) if f"{name}_delta_ms" in row else 0.0
            tiles.append(draw_tile(frame, name, i, ref_ts, delta, tile_w, tile_h))

        # сетка 2x2
        grid = np.zeros((tile_h * 2, tile_w * 2, 3), dtype=np.uint8)
        grid[0:tile_h, 0:tile_w] = tiles[0]
        grid[0:tile_h, tile_w:tile_w * 2] = tiles[1]
        grid[tile_h:tile_h * 2, 0:tile_w] = tiles[2]
        grid[tile_h:tile_h * 2, tile_w:tile_w * 2] = tiles[3]

        # верхняя плашка с общим состоянием
        cv2.rectangle(grid, (0, 0), (tile_w * 2, 22), (30, 30, 30), -1)
        status = "PAUSED" if paused else "PLAY"
        cv2.putText(grid, f"{status}  sync_index={i}/{n - 1}  "
                          f"ref_cam={row['reference_camera']}  "
                          f"ref_frame={row['reference_frame_index']}",
                    (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 255, 255) if paused else (0, 255, 0), 1, cv2.LINE_AA)
        return grid

    while True:
        grid = render(idx)
        cv2.imshow(win, grid)
        key = cv2.waitKey(0 if paused else 30) & 0xFF

        if key == ord("q") or key == 27:  # q / Esc
            break
        elif key == ord(" "):
            paused = not paused
        elif key == ord("r"):
            for c in caps.values():
                c.set(cv2.CAP_PROP_POS_FRAMES, 0)
            idx = 0
        elif key == 81 or key == 2424832:  # ← (Linux/Windows)
            idx = max(0, idx - 1)
            paused = True
        elif key == 83 or key == 2555904:  # → (Linux/Windows)
            idx = min(n - 1, idx + 1)
            paused = True

        if not paused and key == 255:  # нет нажатия — играем дальше
            idx += 1
            if idx >= n:
                idx = n - 1
                paused = True

    for c in caps.values():
        c.release()
    cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)