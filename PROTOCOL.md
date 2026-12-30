# Evaluation plan

The unit of evaluation is a **previously unseen picture of an enrolled
subject**. Each probe is given to the classifier independently. It sees
only the pixels, never a file name, original index, other predictions,
or the number of remaining examples per person.

- Dataset: 40 subjects x 10 images from the AT&T / Olivetti collection.
- Primary: first 5 images per subject for enrollment, last 5 for test.
  Development can use leave-one-out within the first 5 only.
- Secondary: 10 fixed folds, holding out position 1, 2, ..., 10 in turn.
  Rebuild every model from the other 9 positions within its own fold.
  This is a cross-validation sensitivity check, not a second independent test.
- Report all predefined methods, including a raw pixel nearest-neighbor
  reference. Report correct / total, rank-1 and rank-5 on the primary
  split. Make no claim about unknown people or unconstrained photos.
- For timing, keep the classifier hot, use one process, request one BLAS
  thread and include the entire path from a uint8 crop to an identity.
  Separate batch-one p50/p95 from throughput at batch 64. Exclude file I/O,
  data loading, face detection and alignment. Report enrollment separately.
- Freeze the final algorithm before scoring the held-out probes. No fitting,
  feature selection, threshold choice or tuning on those probes. Keep the
  images and trained parameters off GitHub.

## Frozen methods

The pixel baseline uses Euclidean 1-NN. Tiny uses 16x16 intensity
features, half-width symmetric storage and 81 quantization levels.
Fast uses capped, signed finite differences on a 26x26 grid pooled to
8x8. Dual adds a 42x42 grid pooled to 10x10. The three penalties are
0.1, 0.015 and 0.003 respectively. Train on the original, four two-pixel
translations and their mirrors. As a diagnostic, also report primary
rank-1 when probes alone are shifted two pixels to the right, replicating
the boundary. All variants and this perturbation were chosen before
scoring the test set.
