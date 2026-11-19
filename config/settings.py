import argparse
from dataclasses import dataclass


@dataclass
class RecognitionConfig:
    """
    Configuration for the face recognition pipeline (symbols as in the paper).

    Attributes
    ----------
    frame_skip_tracking : int
        Detection and tracking run on one frame in every frame_skip_tracking.
    frame_skip_recognition : int
        Recognition runs on one frame in every frame_skip_recognition.
    det_conf : float
        Detector confidence threshold.
    align : bool
        Align faces to the ArcFace template with 5 landmarks before embedding.
    norm_threshold : float
        Embeddings with a smaller L2 norm are dropped (0 keeps all).
    tau : float
        Minimum cosine similarity of the best identity.
    delta : float
        Minimum margin between the best and the second-best identity.
    rho : float
        Minimum share of the top-K neighbors held by the best identity.
    top_k : int
        Number of neighbors K retrieved from FAISS.
    n_min : int
        Accepted recognitions needed to confirm a student present.
    min_gap : float
        Seconds between two recognitions for both to count toward n_min.
    legacy : bool
        Run the pipeline of the first paper version (branch main) to reproduce its numbers:
        resized box fed as RGB, majority vote, attendance at the first recognition. tau, rho
        and delta then act as its sim_threshold, majority_ratio and sim_margin_update;
        align, n_min and min_gap are ignored. That version ran with
        --frame_skip_recognition 12 --top_k 100 --rho 0.7.
    """

    frame_skip_tracking: int = 1
    frame_skip_recognition: int = 5
    det_conf: float = 0.25
    align: bool = True
    norm_threshold: float = 0.0
    tau: float = 0.6
    delta: float = 0.1
    rho: float = 0.8
    top_k: int = 200
    n_min: int = 3
    min_gap: float = 2.0
    legacy: bool = False


def add_recognition_args(parser: argparse.ArgumentParser):
    """Adds every RecognitionConfig field as a CLI option with the same default."""
    defaults = RecognitionConfig()
    parser.add_argument('--frame_skip_tracking', type=int, default=defaults.frame_skip_tracking,
                        help='Detect and track on one frame in every N')
    parser.add_argument('--frame_skip_recognition', type=int, default=defaults.frame_skip_recognition,
                        help='Recognize on one frame in every N')
    parser.add_argument('--det_conf', type=float, default=defaults.det_conf,
                        help='Detector confidence threshold')
    parser.add_argument('--no_align', dest='align', action='store_false',
                        help='Resize the detector box instead of 5-point alignment (ablation)')
    parser.add_argument('--norm_threshold', type=float, default=defaults.norm_threshold,
                        help='Drop embeddings with a smaller L2 norm (0 keeps all)')
    parser.add_argument('--tau', type=float, default=defaults.tau,
                        help='Minimum cosine similarity of the best identity')
    parser.add_argument('--delta', type=float, default=defaults.delta,
                        help='Minimum margin between best and second-best identity')
    parser.add_argument('--rho', type=float, default=defaults.rho,
                        help='Minimum share of the top-K neighbors held by the best identity')
    parser.add_argument('--top_k', type=int, default=defaults.top_k,
                        help='Number of FAISS neighbors K')
    parser.add_argument('--n_min', type=int, default=defaults.n_min,
                        help='Accepted recognitions needed to confirm a student (set on the calibration day)')
    parser.add_argument('--min_gap', type=float, default=defaults.min_gap,
                        help='Seconds between recognitions that both count (set on the calibration day)')
    parser.add_argument('--legacy', action='store_true',
                        help='Pipeline of the first paper version, see RecognitionConfig.legacy')


def recognition_config_from_args(args) -> RecognitionConfig:
    return RecognitionConfig(**{name: getattr(args, name)
                                for name in RecognitionConfig.__dataclass_fields__})


def parse_args():
    parser = argparse.ArgumentParser(description="Face Recognition Processor Configuration")

    # System-level paths and runtime
    parser.add_argument('--input_video_path', type=str, required=True,
                        help='Path to the input video')
    parser.add_argument('--output_video_path', type=str, required=True,
                        help='Path to the output video')
    parser.add_argument('--face_detector_model_path', type=str, required=True,
                        help='Path to the face detector model (e.g., yolov8-face.pt)')
    parser.add_argument('--embedder', type=str, default='buffalo_l',
                        help='insightface model-pack name or path to an ArcFace .onnx file')
    parser.add_argument('--face_index_path', type=str, required=True,
                        help='Path to the face index file (e.g., .index or .faiss)')
    parser.add_argument('--face_label_path', type=str, required=True,
                        help='Path to the face label file (e.g., .pkl)')
    parser.add_argument('--id_to_name_path', type=str, required=True,
                        help='Path to the ID-to-name dictionary in JSON format')
    parser.add_argument('--device', type=str, default=None,
                        help='Device to run inference on ("cuda" or "cpu"; default: cuda if available)')
    parser.add_argument('--half', action='store_true',
                        help='Run the detector in FP16 (CUDA only)')
    parser.add_argument('--show', action='store_true',
                        help='Show the annotated video in a window')

    add_recognition_args(parser)
    return parser.parse_args()
