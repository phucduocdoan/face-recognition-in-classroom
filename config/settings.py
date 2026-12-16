import argparse
from dataclasses import dataclass, replace
from typing import Dict

from core.decision import VOTE_NORMS

# Frozen operating points of the paper (notes/paper_notes.md, section 1.7, Table 6; K = 200 from
# section 1.3 item 5; B3 D_min = 1 s and B4 N_min = 1, g = 0 from the Table 6 footnote).
# analysis/replay.py imports this table. Online, a preset also sets n_min = 1 and min_gap = 0
# unless it names them, so B0-B2 confirm on the first accepted face as in the paper.
PRESETS: Dict[str, dict] = {
    "paper_b0": dict(rule="B0", tau=0.74, delta=0.0, rho=0.0, top_k=200),
    "paper_b1": dict(rule="B1", tau=0.70, delta=0.16, rho=0.0, top_k=200),
    "paper_b2": dict(rule="B2", tau=0.62, delta=0.20, rho=0.8, top_k=200),
    "paper_b3": dict(rule="B3", tau=0.62, delta=0.20, rho=0.8, top_k=200, d_min=1.0),
    "paper_b4": dict(rule="B4", tau=0.62, delta=0.20, rho=0.8, top_k=200, n_min=1, min_gap=0.0),
    # Secondary rule of the confirmatory protocol (docs/confirmatory_protocol.md section 10): the B2 decision with
    # the plain vote, confirmed by 3 accepted faces (no minimum gap). The primary rule is conf_b4_n3_vn.
    "conf_b4_n3": dict(rule="B4", tau=0.62, delta=0.20, rho=0.8, top_k=200, n_min=3, min_gap=0.0),
    # conf_b4_n3_vn is the PRIMARY rule of the confirmatory protocol (section 10), conf_b2_vn a secondary: the vote
    # normalised by the candidate's gallery size, count / min(K, vectors of the candidate), so that a
    # student with fewer than rho * K vectors can still be confirmed. Never mixed with the rules above
    # (vote_norm is a column of every replay, audit and statistics table).
    "conf_b4_n3_vn": dict(rule="B4", tau=0.62, delta=0.20, rho=0.8, top_k=200, n_min=3, min_gap=0.0,
                          vote_norm="candidate"),
    "conf_b2_vn": dict(rule="B2", tau=0.62, delta=0.20, rho=0.8, top_k=200, vote_norm="candidate"),
}
ONLINE_PRESET_DEFAULTS = dict(n_min=1, min_gap=0.0)
# Vote normalisations the online recognizer (core/recognizer.py) implements; the offline replay has both.
ONLINE_VOTE_NORMS = ("k",)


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
    rule : str
        Confirmation rule. "B3" confirms a student after d_min seconds on screen, with labels
        carried along tracks (core.confirmation.confirm_by_track_time). Any other value
        (B0, B1, B2, B4) counts accepted recognitions with n_min and min_gap; B0-B2 only differ
        from B4 in their tau, delta, rho and n_min = 1, min_gap = 0, which a preset sets.
    d_min : float
        Seconds on screen that confirm a student under rule B3.
    vote_norm : str
        "k" (default, the paper): the vote is count / K. "candidate": count / min(K, vectors of the
        candidate identity in the gallery). Offline replay only; the online recognizer refuses it.
    skip_unaligned : bool
        Faces without 5 landmarks are not recognized (the paper). False resizes the box and
        recognizes it anyway (the old fallback). Has no effect with align off or legacy.
    legacy : bool
        Run the pipeline of the first paper version (branch main) to reproduce its numbers:
        resized box fed as RGB, majority vote, attendance at the first recognition. tau, rho
        and delta then act as its sim_threshold, majority_ratio and sim_margin_update;
        align, n_min and min_gap are ignored. That version ran with
        --frame_skip_recognition 12 --top_k 100 --rho 0.7.

    Defaults are the pre-calibration values of the paper (tau 0.6, delta 0.1, rho 0.8, K 200,
    n_min 3, min_gap 2 s, rule B4), not the frozen operating point. The frozen points are the
    PRESETS (paper_b0 ... paper_b4); apply one with config_from_preset or --preset, e.g.
    paper_b2 = tau 0.62, delta 0.20, rho 0.8, K 200, n_min 1, min_gap 0. Without a preset
    nothing changes; options given on the command line override the preset.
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
    rule: str = "B4"
    d_min: float = 1.0
    vote_norm: str = "k"
    skip_unaligned: bool = True
    legacy: bool = False


def config_from_preset(name: str, **overrides) -> RecognitionConfig:
    """RecognitionConfig of a paper preset; overrides replace single fields."""
    values = {**ONLINE_PRESET_DEFAULTS, **PRESETS[name], **overrides}
    return _check_online(replace(RecognitionConfig(), **values))


def _check_online(config: RecognitionConfig) -> RecognitionConfig:
    """The online recognizer only has the vote count / K: refuse the others instead of ignoring them."""
    if config.vote_norm not in VOTE_NORMS:
        raise ValueError(f"vote_norm must be one of {VOTE_NORMS}, not {config.vote_norm!r}")
    if config.vote_norm not in ONLINE_VOTE_NORMS:
        raise ValueError(f"vote_norm {config.vote_norm!r} is implemented in the offline replay only "
                         "(analysis/replay.py); the online recognizer would silently use count / K")
    return config


class _Explicit(argparse.Action):
    """Stores the value like 'store' and remembers that the user gave the option."""

    def __call__(self, parser, namespace, values, option_string=None):
        if self.nargs == 0:
            values = self.const
        setattr(namespace, self.dest, values)
        namespace.explicit = getattr(namespace, "explicit", set()) | {self.dest}


def add_recognition_args(parser: argparse.ArgumentParser):
    """Adds every RecognitionConfig field as a CLI option with the same default, and --preset."""
    defaults = RecognitionConfig()
    add = lambda *flags, **kw: parser.add_argument(*flags, action=_Explicit, **kw)
    parser.add_argument('--preset', choices=sorted(PRESETS), default=None,
                        help='Frozen operating point of the paper; explicit options override it')
    add('--frame_skip_tracking', type=int, default=defaults.frame_skip_tracking,
        help='Detect and track on one frame in every N')
    add('--frame_skip_recognition', type=int, default=defaults.frame_skip_recognition,
        help='Recognize on one frame in every N')
    add('--det_conf', type=float, default=defaults.det_conf,
        help='Detector confidence threshold')
    add('--no_align', dest='align', nargs=0, const=False, default=defaults.align,
        help='Resize the detector box instead of 5-point alignment (ablation)')
    add('--norm_threshold', type=float, default=defaults.norm_threshold,
        help='Drop embeddings with a smaller L2 norm (0 keeps all)')
    add('--tau', type=float, default=defaults.tau,
        help='Minimum cosine similarity of the best identity')
    add('--delta', type=float, default=defaults.delta,
        help='Minimum margin between best and second-best identity')
    add('--rho', type=float, default=defaults.rho,
        help='Minimum share of the top-K neighbors held by the best identity')
    add('--top_k', type=int, default=defaults.top_k, help='Number of FAISS neighbors K')
    add('--n_min', type=int, default=defaults.n_min,
        help='Accepted recognitions needed to confirm a student (set on the calibration day)')
    add('--min_gap', type=float, default=defaults.min_gap,
        help='Seconds between recognitions that both count (set on the calibration day)')
    add('--rule', choices=['B0', 'B1', 'B2', 'B3', 'B4'], default=defaults.rule,
        help='Confirmation rule; B3 = d_min seconds on screen, others count recognitions')
    add('--d_min', type=float, default=defaults.d_min,
        help='Seconds on screen that confirm a student under --rule B3')
    add('--vote_norm', choices=VOTE_NORMS, default=defaults.vote_norm,
        help='Vote ratio: k = count / K (paper), candidate = count / min(K, vectors of the candidate)')
    add('--keep_unaligned', dest='skip_unaligned', nargs=0, const=False,
        default=defaults.skip_unaligned,
        help='Recognize faces without landmarks too (the paper skips them)')
    add('--legacy', nargs=0, const=True, default=defaults.legacy,
        help='Pipeline of the first paper version, see RecognitionConfig.legacy')


def recognition_config_from_args(args) -> RecognitionConfig:
    """Defaults, then the preset, then the options the user gave explicitly."""
    values = {name: getattr(args, name) for name in RecognitionConfig.__dataclass_fields__}
    preset = getattr(args, 'preset', None)
    if preset is None:
        return _check_online(RecognitionConfig(**values))
    explicit = getattr(args, 'explicit', set())
    values.update({k: v for k, v in {**ONLINE_PRESET_DEFAULTS, **PRESETS[preset]}.items()
                   if k not in explicit})
    return _check_online(RecognitionConfig(**values))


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
