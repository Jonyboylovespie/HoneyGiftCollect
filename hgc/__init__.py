"""HoneyGiftCollect - walks to and collects Bee Swarm Simulator tokens."""
import os as _os

# Keep everything single-threaded: the per-frame work is tiny, and multi-threaded
# BLAS / OpenCV pools burn far more CPU spinning than they save.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    _os.environ.setdefault(_v, "1")

try:
    import cv2 as _cv2

    _cv2.setNumThreads(1)
except ImportError:  # pragma: no cover
    pass
