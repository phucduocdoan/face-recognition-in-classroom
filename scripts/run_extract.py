"""Runs extract.py over downloads/manifest.csv, resume-safe.

Order: 2025-07-15 evening (class_1), then 2025-06-16 held-out, then the other sessions.
Skips undecodable files, duplicates and ScreenRecording. Roll-call clips are kept (flagged
roll_call in index.csv); pass --skip_roll_call to drop them.
Per clip: downloads/logs/<session>/<camera>__<start_time>.{csv,npy,json}.
Writes downloads/logs/run_log.csv (seconds, status) and downloads/logs/index.csv.
"""
import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DL = ROOT / 'downloads'
LOGS = DL / 'logs'
INDEX_COLS = ['log_dir', 'camera', 'session', 'date', 'time_of_day', 'camera_serial', 'camera_name',
              'class_label', 'roll_call', 'width', 'height', 'fps', 'duration_s', 'video_path']


def rank(row):
    if row['class_label'] == 'class_1':
        return 0
    return 1 if row['class_label'] == 'held_out_negative_16jun' else 2


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--skip_roll_call', action='store_true')
    args = p.parse_args()

    with open(DL / 'manifest.csv', newline='') as f:
        rows = list(csv.DictReader(f))
    rows = [r for r in rows if r['decodable'].lower() == 'true' and not r['duplicate_of']
            and 'ScreenRecording' not in r['path'] and r['class_label'] != 'screen_recording'
            and not (args.skip_roll_call and r['roll_call'].lower() == 'true')]
    rows.sort(key=lambda r: (rank(r), r['date'], r['start_time']))  # stable
    if args.limit:
        rows = rows[:args.limit]
    LOGS.mkdir(parents=True, exist_ok=True)

    index_path, run_path = LOGS / 'index.csv', LOGS / 'run_log.csv'
    done_index = set()
    if index_path.exists():
        with open(index_path, newline='') as f:
            done_index = {(r['log_dir'], r['camera']) for r in csv.DictReader(f)}
    index_f = open(index_path, 'a', newline='')
    index_w = csv.DictWriter(index_f, INDEX_COLS)
    if not done_index:
        index_w.writeheader()
    new_run = not run_path.exists()
    run_f = open(run_path, 'a', newline='')
    run_w = csv.writer(run_f)
    if new_run:
        run_w.writerow(['video_path', 'camera', 'status', 'seconds', 'error'])

    for i, r in enumerate(rows, 1):
        session = r['session'].replace(' ', '_')
        out_dir = LOGS / session
        cam = r['camera_name'] if r['camera_name'] not in ('', 'unknown') else (r['camera_serial'] or 'UNK')
        camera = f"{cam}__{r['start_time'].replace(':', '')}"
        video = DL / 'drive_videos' / r['path']
        entry = {'log_dir': str(out_dir.relative_to(ROOT)), 'camera': camera, 'session': r['session'],
                 'date': r['date'], 'time_of_day': r['start_time'], 'camera_serial': r['camera_serial'],
                 'camera_name': r['camera_name'], 'class_label': r['class_label'],
                 'roll_call': r['roll_call'], 'width': r['width'], 'height': r['height'],
                 'fps': r['fps'], 'duration_s': r['duration_s'], 'video_path': str(video.relative_to(ROOT))}
        status, error, sec = 'skipped', '', 0.0
        if not (out_dir / f'{camera}.json').exists():
            t0 = time.time()
            cmd = [sys.executable, 'extract.py', '--video', str(video), '--camera', camera,
                   '--out_dir', str(out_dir), '--face_detector_model_path', 'yolo_face/yolov10m-face.pt',
                   '--embedder', 'buffalo_l']
            res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
            sec = time.time() - t0
            status = 'ok' if res.returncode == 0 and (out_dir / f'{camera}.json').exists() else 'error'
            if status == 'error':
                error = ' | '.join(res.stderr.strip().splitlines()[-3:])
        if status != 'error' and (entry['log_dir'], camera) not in done_index:
            index_w.writerow(entry)
            index_f.flush()
        run_w.writerow([entry['video_path'], camera, status, f'{sec:.1f}', error])
        run_f.flush()
        print(f'[{i}/{len(rows)}] {camera} {status} {sec:.0f}s', flush=True)


if __name__ == '__main__':
    main()
