from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def database_path() -> Path:
    path = project_root() / "data" / "database" / "hand_tracker.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


class DatabaseManager:
    """SQLite-хранилище численных результатов; видео и CSV остаются на диске."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else database_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def connect(self):
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    @contextmanager
    def connection(self):
        con = self.connect()
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    def initialize(self):
        with self.connection() as con:
            con.executescript("""
                CREATE TABLE IF NOT EXISTS sessions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_key TEXT NOT NULL UNIQUE,
                    source_path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    imported_at TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'processed',
                    camera_count INTEGER NOT NULL DEFAULT 4,
                    frame_count INTEGER,
                    fps REAL,
                    duration_seconds REAL,
                    trajectory_count INTEGER NOT NULL DEFAULT 0,
                    metric_count INTEGER NOT NULL DEFAULT 0,
                    dynamics_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS trajectories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    camera TEXT NOT NULL,
                    sync_index INTEGER NOT NULL,
                    timestamp_ns INTEGER,
                    landmark_id INTEGER NOT NULL,
                    x_px REAL,
                    y_px REAL,
                    z_normalized REAL,
                    x_normalized REAL,
                    y_normalized REAL,
                    payload_json TEXT NOT NULL,
                    UNIQUE(session_id, camera, sync_index, landmark_id)
                );
                CREATE INDEX IF NOT EXISTS idx_trajectories_lookup
                    ON trajectories(session_id, camera, landmark_id, sync_index);
                CREATE TABLE IF NOT EXISTS measurements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id INTEGER NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
                    record_type TEXT NOT NULL,
                    camera TEXT NOT NULL,
                    sync_index INTEGER,
                    timestamp_ns INTEGER,
                    parameter_name TEXT,
                    value REAL,
                    unit TEXT,
                    landmark_id INTEGER,
                    joint_angle TEXT,
                    payload_json TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_measurements_lookup
                    ON measurements(session_id, record_type, camera, sync_index);
            """)

    @staticmethod
    def _json(row: dict) -> str:
        cleaned = {}
        for key, value in row.items():
            try:
                missing = pd.isna(value)
                if bool(missing):
                    value = None
            except (TypeError, ValueError):
                pass
            if hasattr(value, "item"):
                try:
                    value = value.item()
                except (ValueError, TypeError):
                    pass
            if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
                value = None
            cleaned[str(key)] = value
        return json.dumps(cleaned, ensure_ascii=False, allow_nan=False, default=str)

    @staticmethod
    def _number(value):
        try:
            if pd.isna(value):
                return None
            return float(value)
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _int(value):
        number = DatabaseManager._number(value)
        return int(number) if number is not None else None

    def import_session(self, session_key: str, source_path: Path, processed_path: Path):
        merged = processed_path / "merged" / "synchronized_landmarks.csv"
        metrics = processed_path / "metrics" / "hand_metrics.csv"
        velocities = processed_path / "dynamics" / "landmark_velocities.csv"
        angular = processed_path / "dynamics" / "joint_angular_velocities.csv"
        summary = processed_path / "dynamics" / "hand_dynamics_summary.csv"
        required = [merged, metrics, velocities, angular]
        missing = [str(p) for p in required if not p.is_file()]
        if missing:
            raise FileNotFoundError("Не найдены результаты для регистрации в БД: " + ", ".join(missing))

        landmark_df = pd.read_csv(merged)
        metric_df = pd.read_csv(metrics)
        velocity_df = pd.read_csv(velocities)
        angular_df = pd.read_csv(angular)
        summary_df = pd.read_csv(summary) if summary.is_file() else pd.DataFrame()

        sync_report_path = processed_path / "synchronized" / "sync_report.json"
        report = {}
        if sync_report_path.is_file():
            report = json.loads(sync_report_path.read_text(encoding="utf-8"))
        frame_count = self._int(report.get("reference_frame_count"))
        fps = None
        if not metric_df.empty and "fps" in metric_df.columns:
            fps = self._number(metric_df["fps"].dropna().iloc[0]) if metric_df["fps"].notna().any() else None
        if fps is None:
            fps = 60.0
        duration = (frame_count - 1) / fps if frame_count and frame_count > 1 else None
        source_stat = source_path.stat()
        created_at = datetime.fromtimestamp(source_stat.st_mtime, timezone.utc).isoformat()
        imported_at = datetime.now(timezone.utc).isoformat()
        cameras = sorted(set(landmark_df.get("camera", pd.Series(dtype=str)).dropna().astype(str)))

        with self.connection() as con:
            con.execute("DELETE FROM sessions WHERE session_key = ?", (session_key,))
            cursor = con.execute(
                """INSERT INTO sessions
                (session_key, source_path, created_at, imported_at, status, camera_count,
                 frame_count, fps, duration_seconds, trajectory_count, metric_count, dynamics_count)
                VALUES (?, ?, ?, ?, 'processed', ?, ?, ?, ?, ?, ?, ?)""",
                (session_key, str(source_path), created_at, imported_at,
                 len(cameras) or 4, frame_count, fps, duration,
                 len(landmark_df), len(metric_df), len(velocity_df) + len(angular_df))
            )
            session_id = cursor.lastrowid

            trajectory_rows = []
            for row in landmark_df.to_dict(orient="records"):
                trajectory_rows.append((
                    session_id, str(row.get("camera", "")), self._int(row.get("sync_index")),
                    self._int(row.get("reference_timestamp_ns", row.get("camera_timestamp_ns"))),
                    self._int(row.get("landmark_id")), self._number(row.get("x_px")),
                    self._number(row.get("y_px")), self._number(row.get("z_normalized")),
                    self._number(row.get("x_normalized")), self._number(row.get("y_normalized")),
                    self._json(row)
                ))
            con.executemany(
                """INSERT INTO trajectories
                (session_id,camera,sync_index,timestamp_ns,landmark_id,x_px,y_px,
                 z_normalized,x_normalized,y_normalized,payload_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""", trajectory_rows
            )

            measurement_rows = []
            for record_type, frame in (("metric", metric_df), ("velocity", velocity_df),
                                       ("angular_velocity", angular_df),
                                       ("dynamics_summary", summary_df)):
                for row in frame.to_dict(orient="records"):
                    camera = str(row.get("camera", "all"))
                    sync_index = self._int(row.get("sync_index"))
                    timestamp = self._int(row.get("camera_cfr_ns", row.get("reference_timestamp_ns")))
                    excluded = {"camera", "sync_index", "camera_cfr_ns", "reference_timestamp_ns",
                                "landmark_id", "joint_angle"}
                    for name, raw_value in row.items():
                        value = self._number(raw_value)
                        if value is None or name in excluded:
                            continue
                        unit = ("px/s" if "speed" in name and "angular" not in name else
                                "deg/s" if "angular_velocity" in name else
                                "px" if name.endswith("_px") else
                                "deg" if name.endswith("_deg") else None)
                        measurement_rows.append((
                            session_id, record_type, camera, sync_index, timestamp,
                            str(name), value, unit, self._int(row.get("landmark_id")),
                            str(row.get("joint_angle")) if row.get("joint_angle") is not None else None,
                            self._json(row)
                        ))
            con.executemany(
                """INSERT INTO measurements
                (session_id,record_type,camera,sync_index,timestamp_ns,parameter_name,
                 value,unit,landmark_id,joint_angle,payload_json)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""", measurement_rows
            )
        return {
            "session_id": session_id,
            "trajectory_count": len(trajectory_rows),
            "metric_count": len(metric_df),
            "dynamics_count": len(velocity_df) + len(angular_df)
        }

    def list_sessions(self):
        with self.connection() as con:
            return con.execute("SELECT * FROM sessions ORDER BY imported_at DESC").fetchall()

    def get_session(self, session_id: int):
        with self.connection() as con:
            session = con.execute("SELECT * FROM sessions WHERE id=?", (session_id,)).fetchone()
            if session is None:
                return None
            counts = con.execute(
                """SELECT camera, COUNT(*) AS points,
                   COUNT(DISTINCT landmark_id) AS landmarks
                   FROM trajectories WHERE session_id=? GROUP BY camera ORDER BY camera""",
                (session_id,)
            ).fetchall()
            types = con.execute(
                """SELECT camera, record_type, COUNT(*) AS records
                   FROM measurements
                   WHERE session_id=? AND record_type != 'dynamics_summary'
                   GROUP BY camera, record_type
                   ORDER BY camera, record_type""",
                (session_id,)
            ).fetchall()
            return session, counts, types

    def export_session_csv(self, session_id: int, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        with self.connection() as con:
            session = con.execute("SELECT session_key FROM sessions WHERE id=?", (session_id,)).fetchone()
            if session is None:
                raise ValueError("Сессия не найдена")
            key = session["session_key"]
            for table in ("trajectories", "measurements"):
                frame = pd.read_sql_query(f"SELECT * FROM {table} WHERE session_id=?", con, params=(session_id,))
                frame.to_csv(directory / f"{key}_{table}.csv", index=False, encoding="utf-8-sig")

    def delete_session(self, session_id: int):
        with self.connection() as con:
            con.execute("DELETE FROM sessions WHERE id=?", (session_id,))
