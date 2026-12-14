import csv
import sqlite3

from core.attendance_db import AttendanceDatabase


def test_video_time_is_stored_updated_and_exported(tmp_path):
    db = AttendanceDatabase(str(tmp_path / "a.db"))
    sid = db.set_session_id("s1")
    db.insert_record("1", "A", "x.jpg", 0.9, first_seen_video_sec=12.5)
    db.update_last_seen_time(sid, "1", last_seen_video_sec=70.0)
    db.update_last_seen_time(sid, "1")  # no video time given: keeps the last one
    assert db.finalize_duration(sid) == 1
    conn = sqlite3.connect(db.db_path)
    row = conn.execute(
        "SELECT first_seen_video_sec, last_seen_video_sec, duration_seconds " "FROM attendance"
    ).fetchone()
    conn.close()
    assert row == (12.5, 70.0, 57)  # duration from video time, not from the wall clock

    out = tmp_path / "a.csv"
    assert db.export_csv(str(out), sid)
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert rows[0]["Video Time In (s)"] == "12.5" and rows[0]["Video Time Out (s)"] == "70.0"


def test_without_video_time_behaves_as_before(tmp_path):
    db = AttendanceDatabase(str(tmp_path / "b.db"))
    sid = db.set_session_id("s2")
    db.insert_record("1", "A", "x.jpg", 0.9, first_seen_time="2025-01-01 10:00:00.000")
    db.update_last_seen_time(sid, "1", "2025-01-01 10:01:30.000")
    db.finalize_duration(sid)
    assert db.get_session_records(sid)[0][3] == 90
    assert len(db.get_session_records(sid)[0]) == 8


def test_old_database_gets_the_new_columns(tmp_path):
    path = str(tmp_path / "old.db")
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE attendance (id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT "
        "NOT NULL, first_seen_time TEXT NOT NULL, last_seen_time TEXT, duration_seconds "
        "INTEGER DEFAULT 0, student_id TEXT NOT NULL, student_name TEXT NOT NULL, "
        "image_path TEXT, confidence REAL, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)"
    )
    conn.commit()
    conn.close()
    db = AttendanceDatabase(path)
    db.set_session_id("s")
    assert db.insert_record("1", "A", first_seen_video_sec=1.0) > 0
