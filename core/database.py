"""
CrowdGuard AI — SQLite & PostgreSQL Database Engine
Handles persistence for:
  - Cameras metadata & status
  - Security alerts & stampede hazard incident logs
  - Time-series crowd density & telemetry history
  - System runtime settings & admin profiles
"""

import os
import sqlite3
import datetime
from typing import List, Dict, Any, Optional

DB_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "crowdvision.db")

class Database:
    def __init__(self, db_path: str = DB_FILE):
        self.db_path = db_path
        self._init_db()

    def get_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        # Enable WAL mode for high-concurrency read/writes
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self):
        """Creates tables and populates default seed data if not present."""
        with self.get_connection() as conn:
            cursor = conn.cursor()

            # 1. Cameras Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS cameras (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    cam_id TEXT UNIQUE NOT NULL,
                    name TEXT NOT NULL,
                    location TEXT NOT NULL,
                    stream_source TEXT NOT NULL,
                    status TEXT DEFAULT 'Online',
                    resolution TEXT DEFAULT '1920x1080',
                    fps INTEGER DEFAULT 30,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 2. Alerts Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS alerts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    camera_name TEXT NOT NULL,
                    alert_type TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    message TEXT NOT NULL,
                    people_count INTEGER DEFAULT 0,
                    density_level TEXT DEFAULT 'Low',
                    risk_score REAL DEFAULT 0.0,
                    snapshot_path TEXT,
                    is_acknowledged BOOLEAN DEFAULT 0
                );
            """)

            # 3. Telemetry History (Time-series logs)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS telemetry_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    camera_name TEXT NOT NULL,
                    people_count INTEGER DEFAULT 0,
                    density_level TEXT DEFAULT 'Low',
                    peak_density REAL DEFAULT 0.0,
                    risk_score REAL DEFAULT 0.0,
                    hazard_level TEXT DEFAULT 'Normal',
                    mean_speed REAL DEFAULT 0.0,
                    running_count INTEGER DEFAULT 0
                );
            """)

            # 4. System Settings Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS system_settings (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    description TEXT,
                    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # 5. Users Table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE NOT NULL,
                    role TEXT DEFAULT 'Admin',
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                );
            """)

            # ── Seed Default Records if Empty ──
            # Seed Cameras
            cursor.execute("SELECT COUNT(*) FROM cameras;")
            if cursor.fetchone()[0] == 0:
                cameras_data = [
                    ("0", "Main Entrance", "Terminal 1 Gate A", "0", "Online", "1920x1080", 30),
                    ("demo", "Platform 2", "Platform Level 2", "demo", "Online", "1920x1080", 30),
                    ("1", "East Gate", "Concourse East", "1", "Online", "1920x1080", 30),
                    ("rtsp", "North Exit", "North Turnstiles", "rtsp://localhost:554/live", "Online", "1920x1080", 30),
                ]
                cursor.executemany("""
                    INSERT INTO cameras (cam_id, name, location, stream_source, status, resolution, fps)
                    VALUES (?, ?, ?, ?, ?, ?, ?);
                """, cameras_data)

            # Seed Historical Alerts (matching Dashboard)
            cursor.execute("SELECT COUNT(*) FROM alerts;")
            if cursor.fetchone()[0] == 0:
                alerts_data = [
                    ("Main Entrance (Cam 01)", "High Density", "CRITICAL", "High crowd density detected", 186, "High", 76.5, "/static/img/snap1.jpg"),
                    ("East Gate (Cam 03)", "Unusual Movement", "WARNING", "Unusual movement pattern", 142, "Medium", 58.0, "/static/img/snap2.jpg"),
                    ("Platform 2 (Cam 02)", "Congestion", "WARNING", "Crowd flow increased", 168, "High", 62.4, "/static/img/snap3.jpg"),
                    ("North Exit (Cam 04)", "Normal", "INFO", "Normal conditions restored", 84, "Low", 14.0, ""),
                ]
                cursor.executemany("""
                    INSERT INTO alerts (camera_name, alert_type, severity, message, people_count, density_level, risk_score, snapshot_path)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """, alerts_data)

            # Seed Settings
            cursor.execute("SELECT COUNT(*) FROM system_settings;")
            if cursor.fetchone()[0] == 0:
                settings_data = [
                    ("conf_threshold", "0.50", "YOLOv8 confidence detection threshold"),
                    ("iou_threshold", "0.30", "ByteTrack IoU association threshold"),
                    ("crowd_density_high", "150", "Threshold count for high crowd density alert"),
                    ("risk_warning_threshold", "50.0", "Threshold composite risk score for warning"),
                    ("risk_critical_threshold", "75.0", "Threshold composite risk score for critical alarm"),
                ]
                cursor.executemany("""
                    INSERT INTO system_settings (key, value, description)
                    VALUES (?, ?, ?);
                """, settings_data)

            # Seed Admin User
            cursor.execute("SELECT COUNT(*) FROM users;")
            if cursor.fetchone()[0] == 0:
                cursor.execute("""
                    INSERT INTO users (username, role)
                    VALUES ('Tanay Singh', 'Admin');
                """)

            conn.commit()

    # ── Database Operations ──
    def get_cameras(self) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM cameras ORDER BY id ASC;")
            return [dict(row) for row in cursor.fetchall()]

    def update_camera_status(self, cam_id: str, status: str):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("UPDATE cameras SET status = ? WHERE cam_id = ?;", (status, cam_id))
            conn.commit()

    def add_alert(self, camera_name: str, alert_type: str, severity: str, message: str,
                  people_count: int, density_level: str, risk_score: float, snapshot_path: str = "") -> int:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO alerts (camera_name, alert_type, severity, message, people_count, density_level, risk_score, snapshot_path)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """, (camera_name, alert_type, severity, message, people_count, density_level, risk_score, snapshot_path))
            conn.commit()
            return cursor.lastrowid

    def get_recent_alerts(self, limit: int = 20) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM alerts ORDER BY timestamp DESC LIMIT ?;", (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def log_telemetry(self, camera_name: str, count: int, density_level: str, peak_density: float,
                      risk: float, hazard_level: str, speed: float, running: int):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO telemetry_history (camera_name, people_count, density_level, peak_density, risk_score, hazard_level, mean_speed, running_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """, (camera_name, count, density_level, peak_density, risk, hazard_level, speed, running))
            conn.commit()

    def get_recent_telemetry(self, camera_name: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            if camera_name:
                cursor.execute("SELECT * FROM telemetry_history WHERE camera_name = ? ORDER BY timestamp DESC LIMIT ?;", (camera_name, limit))
            else:
                cursor.execute("SELECT * FROM telemetry_history ORDER BY timestamp DESC LIMIT ?;", (limit,))
            return [dict(row) for row in cursor.fetchall()]

    def get_settings(self) -> Dict[str, str]:
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT key, value FROM system_settings;")
            return {row["key"]: row["value"] for row in cursor.fetchall()}

    def update_setting(self, key: str, value: str):
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                INSERT INTO system_settings (key, value, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value, updated_at = CURRENT_TIMESTAMP;
            """, (key, value))
            conn.commit()

# Global Singleton instance
db = Database()
