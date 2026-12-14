# Decisions

Newest first within each area. One line each: the decision, why, date.

## Paper strategy

- Strategy A: keep 15/07 evening (class_1) as the exploratory/pilot study and add new evaluations with a protocol frozen before results are seen. Answers R1.1/R2.1. (2026-12-14)
- Use unlabeled sessions first: (1) large open-set negative benchmark with the class_1 gallery against all other classes, (3) per-camera/time quality stats, (2) track-pair verification benchmark for embedder baselines; (4) a light positive test on 17/07 evening only by verifying system outputs, not labeling every track. (2026-12-14)

## Data

- 17/07 evening is a different class from 15/07 evening; label it with anonymous IDs if used. (2026-12-14)
- `_diem_danh` clips are roll calls; ignore them for now. (2026-12-14)
- Only 15/07 evening has face labels (downloads/drive_videos_2/extracted, 17 IDs, 110,492 crops). (2026-12-14)
