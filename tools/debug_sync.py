"""
Диагностический прогон по реальным данным.
Запуск:
    python tools/debug_sync.py ../data/recordings/static-pose
Печатает результат каждой функции по шагам.
"""
import json
import statistics
import sys
from pathlib import Path

# импортируем модуль как есть
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from video_synchronizer import (
    discover_cameras,
    match_to_reference,
    write_manifest,
    write_synchronized_video,
)


def main(input_dir: str):
    input_dir = Path(input_dir).expanduser().resolve()
    print(f"=== 1. discover_cameras({input_dir}) ===")
    cams = discover_cameras(input_dir)
    for c in cams:
        print(f"  {c.name}: frames={c.frame_count}, fps={c.fps:.3f}, "
              f"{c.width}x{c.height}, "
              f"ts[0]={c.timestamps_ns[0]}, ts[-1]={c.timestamps_ns[-1]}")

    ref = cams[0]
    print(f"\n=== 2. reference = {ref.name} ===")

    tolerance_ns = int(20 * 1_000_000)
    print(f"\n=== 3. match_to_reference (tolerance={tolerance_ns/1e6} ms) ===")
    matches_by_cam = {ref.name: list(range(ref.frame_count))}
    for c in cams[1:]:
        m = match_to_reference(ref.timestamps_ns, c.timestamps_ns, tolerance_ns)
        matches_by_cam[c.name] = m
        n_ok = sum(x is not None for x in m)
        print(f"  {c.name}: matched {n_ok}/{len(m)} reference frames")
        print(f"    first 10 matches: {m[:10]}")

    complete = [i for i in range(ref.frame_count)
                if all(matches_by_cam[c.name][i] is not None for c in cams)]
    print(f"\n=== 4. complete synchronized sets: {len(complete)} ===")
    print(f"  first 10 reference indices: {complete[:10]}")

    out_dir = input_dir / "synchronized"
    out_dir.mkdir(exist_ok=True)

    print(f"\n=== 5. write_manifest -> {out_dir/'sync_manifest.csv'} ===")
    write_manifest(out_dir / "sync_manifest.csv", ref, cams,
                   matches_by_cam, complete)
    print("  ok")

    # длительность
    deltas = [ref.timestamps_ns[i+1] - ref.timestamps_ns[i]
              for i in range(len(ref.timestamps_ns)-1)]
    fps = 1_000_000_000 / statistics.median(deltas) if deltas else 30.0
    print(f"\n=== 6. output_fps = {fps:.3f} ===")

    print(f"\n=== 7. write_synchronized_video ===")
    for c in cams:
        if c.name == ref.name:
            sel = complete
        else:
            sel = [matches_by_cam[c.name][i] for i in complete]
            sel = [int(x) for x in sel if x is not None]
        out_v = out_dir / f"{c.name}_synced.mp4"
        w = write_synchronized_video(c, sel, out_v, fps)
        print(f"  {c.name}: wrote {w} frames -> {out_v}")

    print("\n=== DONE ===")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("usage: python tools/debug_sync.py <input_dir>")
        sys.exit(1)
    main(sys.argv[1])