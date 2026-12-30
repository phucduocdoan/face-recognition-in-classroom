"""Per-stage speed benchmark of the online pipeline (R1.14).

Runs the same objects and settings as main.py (FaceDetector with ByteTrack on every frame; on every
5th frame SCRFD alignment, ArcFace embedding, FAISS search and the decision) on video clips and times
each stage. Not timed: drawing, video writing, attendance database, crop saving. Nothing about
identities is written; outputs are per-frame timings, face counts and a JSON summary.

--mode single: the clips one after another in one process, --reps times.
--mode streams: one process per clip, started together (N concurrent streams on one GPU).
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

STAGES = ['decode', 'detect', 'track', 'align', 'embed', 'search', 'decide']
COLUMNS = ['rep', 'clip', 'frame', 'recog', 'faces', 'aligned'] + STAGES + ['total']


class Timer:
    """Wraps a callable and accumulates the seconds spent in it."""

    def __init__(self, func):
        self.func, self.seconds = func, 0.0

    def __call__(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return self.func(*args, **kwargs)
        finally:
            self.seconds += time.perf_counter() - start

    def take(self):
        seconds, self.seconds = self.seconds, 0.0
        return seconds


def tracker_timer(detector):
    """Times ByteTrack's update inside model.track(); the tracker exists after the first call."""
    trackers = getattr(getattr(detector.model, 'predictor', None), 'trackers', None)
    if not trackers:
        return None
    if not isinstance(trackers[0].update, Timer):
        trackers[0].update = Timer(trackers[0].update)
    return trackers[0].update


def run_clip(cap, detector, aligner, embedder, recognizer, box_arrays, n_frames, fps, every=5):
    """Yields one dict of stage times (ms) per frame; recognizer.face_index.query_batch is timed apart."""
    search = Timer(recognizer.face_index.query_batch)
    recognizer.face_index.query_batch = search
    try:
        for frame_no in range(1, n_frames + 1):
            ms = dict.fromkeys(STAGES, 0.0)
            t0 = time.perf_counter()
            ok, frame = cap.read()
            if not ok:
                return
            t1 = time.perf_counter()
            boxes, _ = detector.detect(frame)
            xyxy, track_ids, _ = box_arrays(boxes)
            t2 = time.perf_counter()
            tracker = tracker_timer(detector)
            tracked = tracker.take() if tracker else 0.0
            ms['decode'] = (t1 - t0) * 1000
            ms['track'] = tracked * 1000
            ms['detect'] = (t2 - t1 - tracked) * 1000
            recog = frame_no % every == 0
            n_aligned = 0
            if recog and len(xyxy):
                pairs = [aligner.align(frame, box) for box in xyxy]
                t3 = time.perf_counter()
                faces = [face for face, _ in pairs]
                is_aligned = np.array([a for _, a in pairs])
                embeddings, keep, _ = embedder.extract_embeddings(faces)
                t4 = time.perf_counter()
                if keep.any():
                    recognizer.recognize(embeddings[keep], track_ids[keep], frame_no / fps,
                                         aligned=is_aligned[keep])
                t5 = time.perf_counter()
                searched = search.take()
                n_aligned = int(is_aligned.sum())
                ms['align'] = (t3 - t2) * 1000
                ms['embed'] = (t4 - t3) * 1000
                ms['search'] = searched * 1000
                ms['decide'] = (t5 - t4 - searched) * 1000
            total = (time.perf_counter() - t0) * 1000
            yield dict(frame=frame_no, recog=int(recog), faces=len(xyxy), aligned=n_aligned,
                       total=total, **ms)
    finally:
        recognizer.face_index.query_batch = search.func


def summarize(rows, warmup):
    """Statistics over the frames after the first `warmup` frames of every clip."""
    rows = [r for r in rows if int(r['frame']) > warmup]
    if not rows:
        raise ValueError('no frames left after warm-up')
    col = lambda name, sel: np.array([float(r[name]) for r in sel])
    recog = [r for r in rows if int(r['recog']) and int(r['faces'])]
    stages = {}
    for s in STAGES + ['total']:
        v = col(s, rows)
        on = col(s, recog) if s in ('align', 'embed', 'search', 'decide') else v
        stages[s] = dict(mean_ms_per_frame=float(v.mean()), p95_ms_per_frame=float(np.percentile(v, 95)),
                         mean_ms_when_run=float(on.mean()) if len(on) else 0.0,
                         p95_ms_when_run=float(np.percentile(on, 95)) if len(on) else 0.0)
    total = col('total', rows)
    reps = {}
    for r in rows:
        reps.setdefault(r['rep'], []).append(float(r['total']))
    per_rep = [1000 / np.mean(v) for _, v in sorted(reps.items())]
    faces_recog = col('faces', recog).sum() if recog else 0
    return dict(
        frames=len(rows), recognition_frames_with_faces=len(recog),
        mean_faces_per_frame=float(col('faces', rows).mean()),
        aligned_share=float(col('aligned', recog).sum() / faces_recog) if faces_recog else None,
        align_ms_per_face=float(col('align', recog).sum() / faces_recog) if faces_recog else None,
        embed_ms_per_face=float(col('embed', recog).sum() / faces_recog) if faces_recog else None,
        fps=float(1000 / total.mean()), fps_at_p95_latency=float(1000 / np.percentile(total, 95)),
        fps_per_rep=[float(f) for f in per_rep], stages=stages)


def smi(query, kind='gpu'):
    out = subprocess.run(['nvidia-smi', f'--query-{kind}={query}', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True)
    return [line.strip() for line in out.stdout.splitlines() if line.strip()]


def own_pids():
    """This process and its descendants."""
    pids, todo = set(), [os.getpid()]
    while todo:
        pid = todo.pop()
        pids.add(pid)
        for task in Path(f'/proc/{pid}/task').glob('*/children'):
            todo += [int(c) for c in task.read_text().split()]
    return pids


class GpuWatch(threading.Thread):
    """Samples the GPU every 2 s and records compute processes that are not ours."""

    def __init__(self):
        super().__init__(daemon=True)
        self.done, self.samples = threading.Event(), []

    def run(self):
        while not self.done.wait(2):
            mine = own_pids()
            foreign = [a for a in smi('pid,used_memory', 'compute-apps') if int(a.split(',')[0]) not in mine]
            util, mem = smi('utilization.gpu,memory.used')[0].split(',')
            self.samples.append((int(util), int(mem), len(foreign)))

    def summary(self):
        if not self.samples:
            return {}
        a = np.array(self.samples)
        return dict(samples=len(a), mean_util_pct=float(a[:, 0].mean()), max_memory_mib=int(a[:, 1].max()),
                    samples_with_foreign_gpu_process=int((a[:, 2] > 0).sum()))


def hardware():
    cpu = next(l.split(':', 1)[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name'))
    return dict(gpu_driver_memory=smi('name,driver_version,memory.total'), cpu=cpu,
                logical_cpus=os.cpu_count(), kernel=platform.release(), python=platform.python_version())


def gpu_state():
    return dict(util_memory=smi('utilization.gpu,memory.used'),
                compute_processes=len(smi('pid', 'compute-apps')), load_average=list(os.getloadavg()))


def versions():
    import cv2, faiss, onnxruntime, torch, ultralytics
    return dict(torch=torch.__version__, cuda=torch.version.cuda, onnxruntime=onnxruntime.__version__,
                ultralytics=ultralytics.__version__, faiss=faiss.__version__, opencv=cv2.__version__,
                faiss_threads=faiss.omp_get_max_threads(), torch_threads=torch.get_num_threads(),
                opencv_threads=cv2.getNumThreads())


def worker(args, clips, reps, ready=None, go=None):
    """Loads the models and times the clips; returns (rows, index size)."""
    import cv2
    from config.settings import config_from_preset
    from core.aligner import FaceAligner
    from core.detector import FaceDetector, box_arrays
    from core.embedder import FaceEmbedder
    from core.recognizer import FaceRecognizer

    config = config_from_preset(args.preset)
    aligner = FaceAligner(device='cuda')
    embedder = FaceEmbedder('buffalo_l', config.norm_threshold, 'cuda')
    for model in (aligner.model, embedder.model):
        session = getattr(model, 'session', None)
        if session and session.get_providers()[0] != 'CUDAExecutionProvider':
            raise RuntimeError('onnxruntime is not on the GPU')

    def build():
        detector = FaceDetector(args.detector, 'cuda', config.det_conf)
        recognizer = FaceRecognizer(args.index, args.labels, None, config.tau, config.delta, config.rho,
                                    config.top_k, config.n_min, config.min_gap, rule=config.rule,
                                    d_min=config.d_min, skip_unaligned=config.skip_unaligned)
        return detector, recognizer

    rows, size = [], None
    if ready:
        # Model warm-up before the common start, so that no stream is still loading while others run.
        detector, recognizer = build()
        cap = cv2.VideoCapture(clips[0])
        list(run_clip(cap, detector, aligner, embedder, recognizer, box_arrays, 25, 25.0))
        cap.release()
        Path(ready).touch()
        while not Path(go).exists():
            time.sleep(0.05)
    for rep in range(1, reps + 1):
        for i, path in enumerate(clips):
            detector, recognizer = build()  # fresh tracker and counters per clip
            size = recognizer.face_index.index.ntotal
            cap = cv2.VideoCapture(path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            meta = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            name = f'clip{getattr(args, "clip_id", i) + 1}_{meta[0]}x{meta[1]}'
            for row in run_clip(cap, detector, aligner, embedder, recognizer, box_arrays,
                                args.warmup + args.frames, fps, config.frame_skip_recognition):
                rows.append(dict(rep=rep, clip=name, **row))
            cap.release()
            print(f'rep {rep} {name} done', flush=True)
    return rows, size


def write_rows(path, rows):
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, COLUMNS)
        writer.writeheader()
        writer.writerows({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()} for r in rows)


def run_streams(args, out):
    """One process per clip; all start on the same signal. Returns the frame rows."""
    rows = []
    for rep in range(1, args.reps + 1):
        go = out / f'go_{rep}'
        go.unlink(missing_ok=True)
        procs, parts, ready = [], [], []
        for i, clip in enumerate(args.clips):
            part, flag = out / f'part_{rep}_{i}.csv', out / f'ready_{rep}_{i}'
            flag.unlink(missing_ok=True)
            cmd = [sys.executable, __file__, *sys.argv[1:], '--clips', clip, '--clip_id', str(i),
                   '--part', str(part), '--ready', str(flag), '--go', str(go)]
            procs.append(subprocess.Popen(cmd, stdout=subprocess.DEVNULL))
            parts.append(part)
            ready.append(flag)
        while not all(f.exists() for f in ready):
            if any(p.poll() not in (None, 0) for p in procs):
                for p in procs:
                    p.kill()
                raise RuntimeError('a stream failed while loading')
            time.sleep(0.2)
        go.touch()
        if any([p.wait() for p in procs]):
            raise RuntimeError('a stream failed')
        for part in parts:
            with open(part) as f:
                got = [dict(r, rep=rep) for r in csv.DictReader(f)]
            rows += got
            part.unlink()
        for f in [*ready, go]:
            f.unlink()
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--clips', nargs='+', required=True)
    parser.add_argument('--out_dir', required=True)
    parser.add_argument('--index', required=True)
    parser.add_argument('--labels', required=True)
    parser.add_argument('--detector', default='yolo_face/yolov10m-face.pt')
    parser.add_argument('--preset', default='paper_b2')
    parser.add_argument('--mode', choices=['single', 'streams'], default='single')
    parser.add_argument('--frames', type=int, default=1000, help='timed frames per clip')
    parser.add_argument('--warmup', type=int, default=100, help='leading frames per clip, not reported')
    parser.add_argument('--reps', type=int, default=3)
    parser.add_argument('--tag', default='run')
    parser.add_argument('--clip_id', type=int, default=argparse.SUPPRESS, help=argparse.SUPPRESS)
    parser.add_argument('--part', help=argparse.SUPPRESS)
    parser.add_argument('--ready', help=argparse.SUPPRESS)
    parser.add_argument('--go', help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.part:  # one stream of --mode streams
        rows, _ = worker(args, args.clips, 1, args.ready, args.go)
        write_rows(args.part, rows)
        return

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    info = dict(tag=args.tag, mode=args.mode, streams=len(args.clips) if args.mode == 'streams' else 1,
                argv=sys.argv[1:], started=time.strftime('%Y-%m-%d %H:%M:%S'), hardware=hardware(),
                start=gpu_state())
    watch = GpuWatch()
    watch.start()
    began = time.time()
    if args.mode == 'single':
        rows, info['index_vectors'] = worker(args, args.clips, args.reps)
    else:
        rows = run_streams(args, out)
    watch.done.set()
    watch.join()
    info.update(wall_seconds=round(time.time() - began, 1), end=gpu_state(), gpu_watch=watch.summary(),
                versions=versions(), warmup_frames=args.warmup, timed_frames_per_clip=args.frames,
                reps=args.reps, all=summarize(rows, args.warmup),
                by_clip={c: summarize([r for r in rows if r['clip'] == c], args.warmup)
                         for c in sorted({r['clip'] for r in rows})})
    write_rows(out / f'frames_{args.tag}.csv', rows)
    (out / f'summary_{args.tag}.json').write_text(json.dumps(info, indent=2))
    a = info['all']
    print(f"{args.tag}: FPS {a['fps']:.1f} per stream, p95-latency FPS {a['fps_at_p95_latency']:.1f}, "
          f"per rep {[round(f, 1) for f in a['fps_per_rep']]}, watch {info['gpu_watch']}")
    for stage, s in a['stages'].items():
        print(f"  {stage:7s} mean {s['mean_ms_per_frame']:7.2f} p95 {s['p95_ms_per_frame']:7.2f} ms/frame")


if __name__ == '__main__':
    main()
