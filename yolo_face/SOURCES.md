# yolo_face checkpoints: provenance

Upstream: https://github.com/akanametov/yolo-face (description "YOLO Face in PyTorch"), license GPL-3.0 (GitHub license API, spdx GPL-3.0).
Release: tag `1.0.0` ("Release v1.0.0", created 2023-01-28; later model assets were added to the same release). Downloaded 2026-12-14 with `curl -L`.
Sizes match the GitHub release API asset sizes. Weights are *.pt (gitignored, do not commit).

| file | URL | bytes | sha256 |
|---|---|---|---|
| yolov8m-face.pt | https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov8m-face.pt | 52028566 | 219f490a97d5722972e1660725fa7cfab54e46c944b833debc28c2302aa1be93 |
| yolov10m-face.pt (main detector) | https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov10m-face.pt | 33460407 | 493f0d776c108766c966010dfbf15806df01ab492bf04c0257e436926093d390 |
| yolov11m-face.pt | https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov11m-face.pt | 40499429 | 6ccbe920c1fac95ed84de570519e89fbe24d326d466a7aae297960b3ecc6c661 |
| yolov12m-face.pt | https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov12m-face.pt | 40746983 | a55f2842ef97b09ec4e6fb166ff6fb27af8515e9dd93bda878b4eab98abb2bc2 |

All four m-size variants exist upstream under these exact names. (The release also has n/s/l variants, yolov12m-face.onnx, yolo26, yolov9-c, yolov6.)

## Smoke test (2026-12-14)
ultralytics 8.4.53, imgsz=640, conf=0.25, GPU. Faces found in 3 preview frames (000_10, 087_90, 181_90):
v8m 13/18/10, v10m 13/20/9, v11m 13/19/13, v12m 12/22/11.

## Citation
The upstream README has no BibTeX of its own for yolo-face. It is the Ultralytics YOLOv8 README (badge: Zenodo DOI badge, https://zenodo.org/badge/latestdoi/264818686) and states GPL-3.0 for the code, with an Ultralytics Enterprise License as alternative. Suggested citation, to be checked by the authors before use:

```bibtex
@misc{akanametov_yoloface,
  author       = {Akanametov, Akan},
  title        = {{YOLO Face}: face detection models in PyTorch},
  year         = {2023},
  howpublished = {\url{https://github.com/akanametov/yolo-face}},
  note         = {Release 1.0.0, file yolov10m-face.pt, sha256 493f0d77...d390}
}
@software{ultralytics_yolov8,
  author  = {Jocher, Glenn and Chaurasia, Ayush and Qiu, Jing},
  title   = {Ultralytics {YOLO}},
  url     = {https://github.com/ultralytics/ultralytics},
  version = {8.4.53},
  license = {AGPL-3.0}
}
```
