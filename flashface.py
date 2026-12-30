"""Closed-set identification of aligned 64x64 grayscale crops, on CPU."""

import numpy as np


def _images(x):
    x = np.asarray(x)
    if x.dtype != np.uint8 or x.ndim not in (2, 3) or x.shape[-2:] != (64, 64):
        raise ValueError("Expected uint8 pixels of shape (64,64) or (N,64,64)")
    if not x.size:
        raise ValueError("Supply at least one crop")
    return x.reshape(-1, 64, 64)


def _resize(src, dst):
    # Separable triangular windows at half-pixel centers.
    t = (np.arange(src) + 0.5) * dst / src - 0.5
    p = np.maximum(0, 1 - abs(t - np.arange(dst)[:, None]))
    return (p / p.sum(axis=1, keepdims=True)).astype("f")


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-7)


def _edges(x, resize, pool):
    # Horizontal, vertical and diagonal finite differences. Keep both signs.
    z = resize @ x @ resize.T
    h = z[:, 2:, 1:-1] - z[:, :-2, 1:-1]
    v = z[:, 1:-1, 2:] - z[:, 1:-1, :-2]
    s = np.empty((len(z), 8, *h.shape[1:]), dtype="f")
    s[:, 0], s[:, 1] = h, v
    s[:, 2], s[:, 3] = (h + v) * 0.70710678, (h - v) * 0.70710678
    np.negative(s[:, :4], out=s[:, 4:])
    np.clip(s, 0, 20, out=s)
    pooled = pool @ s @ pool.T
    return np.sqrt(pooled, out=pooled).reshape(len(x), -1)


def _augment(x):
    # Replicate boundary pixels. No roll-around at image borders.
    i = np.arange(64)
    for axis, offset in [(1, 0), (1, 2), (1, -2), (2, 2), (2, -2)]:
        moved = np.take(x, np.clip(i + offset, 0, 63), axis=axis)
        yield moved
        yield moved[:, :, ::-1].copy()


def _ridge(f, y, penalty):
    # Solve on the smaller side of the design matrix. No iterative training.
    if f.shape[1] <= f.shape[0]:
        gram = f.T @ f
        gram.flat[::len(gram) + 1] += penalty
        return np.linalg.solve(gram, f.T @ y)
    gram = f @ f.T
    gram.flat[::len(gram) + 1] += penalty
    return f.T @ np.linalg.solve(gram, y)


class FlashFace:
    """Use fit(crops, labels, mode) to enroll. predict always returns an array."""

    widths = {"tiny": 128, "fast": 512, "dual": 1312}

    def __init__(self, mode, labels, weights):
        if mode not in self.widths:
            raise ValueError("Choose tiny, fast or dual")
        if labels.ndim != 1 or labels.dtype.kind not in "iuUS" or len(labels) < 2:
            raise ValueError("Expected at least two integer or string identities")
        if weights.shape != (self.widths[mode], len(labels)):
            raise ValueError("Incompatible model dimensions")
        if mode == "tiny":
            if weights.dtype != np.int8 or weights.min() < -40 or weights.max() > 40:
                raise ValueError("Invalid quantized parameters")
        elif weights.dtype != np.float32 or not np.isfinite(weights).all():
            raise ValueError("Invalid floating point parameters")
        self.mode, self.labels, self.weights = mode, labels, weights
        self._setup()
        if mode == "tiny":
            # Restore bilateral symmetry and absorb image centering into weights.
            w = weights.reshape(16, 8, -1).astype("f")
            w = np.concatenate((w, w[:, ::-1]), axis=1).reshape(256, -1)
            self._matrix = w - w.mean(0)
        else:
            self._matrix = weights

    def _setup(self):
        if self.mode == "tiny":
            self.down = _resize(64, 16)
        else:
            self.coarse = _resize(64, 26), _resize(24, 8)
            if self.mode == "dual":
                self.fine = _resize(64, 42), _resize(40, 10)

    def _features(self, x):
        if self.mode == "tiny":
            return (self.down @ x @ self.down.T).reshape(len(x), 256)
        coarse = _edges(x, *self.coarse)
        if self.mode == "fast":
            return coarse
        fine = _edges(x, *self.fine)
        return np.concatenate((_unit(coarse), _unit(fine)), axis=1)

    @classmethod
    def fit(cls, crops, labels, mode="fast"):
        x, y = _images(crops), np.asarray(labels)
        if y.shape != (len(x),) or y.dtype.kind not in "iuUS":
            raise ValueError("Supply one string or integer label per crop")
        ids, indices = np.unique(y, return_inverse=True)
        if len(ids) < 2 or mode not in cls.widths:
            raise ValueError("Use at least two identities and a valid mode")
        encoder = cls.__new__(cls)
        encoder.mode = mode
        encoder._setup()
        f = np.vstack([encoder._features(view) for view in _augment(x)])
        if mode == "tiny":
            f -= f.mean(axis=1, keepdims=True)
        f = _unit(f)
        target = np.eye(len(ids), dtype="f")[indices.ravel()]
        penalty = {"tiny": 0.1, "fast": 0.015, "dual": 0.003}[mode]
        w = _ridge(f, np.tile(target, (len(f) // len(y), 1)), penalty)
        if mode == "tiny":
            w = w.reshape(16, 16, -1)
            half = (w[:, :8] + w[:, :7:-1]).reshape(128, -1)
            scale = 40 / max(float(np.max(abs(half))), 1e-7)
            w = np.rint(half * scale).astype(np.int8)
        return cls(mode, ids, np.ascontiguousarray(w))

    def scores(self, crops):
        """Relative scores in labels order. These are not probabilities."""
        # The final per-row L2 divisor is positive and cannot change the winner.
        return self._features(_images(crops)) @ self._matrix

    def predict(self, crops):
        return self.labels[self.scores(crops).argmax(axis=1)]

    def save(self, path):
        np.savez(path, mode=self.mode, labels=self.labels, weights=self.weights)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as a:
            return cls(str(a["mode"]), a["labels"], a["weights"])

    def source(self):
        """Return a self-contained printable ASCII program for tiny, indexed IDs."""
        if self.mode != "tiny" or not np.array_equal(self.labels, np.arange(len(self.labels))):
            raise ValueError("Use tiny with consecutive labels starting at zero")
        # Map 81 levels to printable bytes, skipping the backslash.
        codes = self.weights.astype(np.int16) + 80
        payload = (codes + (codes >= 92)).astype("u1").tobytes().decode("ascii")
        return (
            "import numpy as n;"
            "t=(n.arange(64)+.5)/4-.5;"
            "d=n.maximum(0,1-abs(t-n.arange(16)[:,None]));"
            "d=(d/d.sum(1,keepdims=True)).astype('f');"
            "w=n.frombuffer(b'" + payload + "','B').astype('f');"
            "w=(w-(w>92)-80).reshape(16,8,-1);"
            "w=n.concatenate((w,w[:,::-1]),1).reshape(256,-1);"
            "w-=w.mean(0);"
            "predict=lambda x:((d@x@d.T).reshape(-1,256)@w).argmax(1)"
        )
