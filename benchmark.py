"""Accuracy and targets for the external Python timeit runner."""

import numpy as np

from flashface import FlashFace


MODES = ("pixel", "tiny", "fast", "dual")


def data(path="olivettiFaces.mat"):
    # Only the pinned big-endian MATLAB 5 file; see README for SHA-256.
    with open(path, "rb") as stream:
        head = stream.read(192)
        if (head[126:128] != b"MI" or head[176:181] != b"faces" or
                np.frombuffer(head, ">u4", 2, 160).tolist() != [4096, 400] or
                np.frombuffer(head, ">u4", 2, 184).tolist() != [2, 400 * 4096]):
            raise ValueError("Unexpected file format; verify SHA-256")
        buf = np.fromfile(stream, np.uint8, 400 * 4096)
    return buf.reshape(40, 10, 64, 64).swapaxes(-1, -2).copy()


def split(images, test):
    test = np.asarray(test)
    if test.shape != (10,) or test.dtype != bool or test.all() or not test.any():
        raise ValueError("Expected a nontrivial boolean mask over the ten positions")
    def subset(mask):
        x = np.ascontiguousarray(images[:, mask]).reshape(-1, 64, 64)
        return x, np.repeat(np.arange(len(images)), mask.sum())
    return *subset(~test), *subset(test)


class Pixel:
    """Squared Euclidean 1-NN. Fold the gallery norms into a bias."""

    def __init__(self, x, y):
        self.labels, counts = np.unique(y, return_counts=True)
        assert np.all(counts == counts[0])
        self.weights = x[np.argsort(y)].reshape(len(x), -1).astype("f")
        self.bias = -0.5 * np.einsum("ij,ij->i", self.weights, self.weights)

    def scores(self, x):
        sims = x.reshape(-1, 4096) @ self.weights.T + self.bias
        return sims.reshape(len(sims), len(self.labels), -1).max(2)

    def predict(self, x):
        return self.labels[self.scores(x).argmax(1)]


def enroll(mode, x, y):
    if mode == "pixel":
        return Pixel(x, y)
    return FlashFace.fit(x, y, mode)


def trial(images, test, mode, primary=False):
    x, y, probes, actual = split(images, test)
    model = enroll(mode, x, y)
    scores = model.scores(probes)
    rank = model.labels[np.argsort(-scores, axis=1, kind="stable")]
    count = int((rank[:, 0] == actual).sum())
    if primary:
        predictions = model.predict(probes)
        np.testing.assert_array_equal(predictions, rank[:, 0])
        np.testing.assert_array_equal(predictions, [model.predict(p)[0] for p in probes])
        if mode == "tiny":
            source = model.source()
            assert all(32 <= ord(c) <= 126 for c in source)
            # Only run code generated from this process's own model.
            namespace = {}
            exec(source, namespace)
            np.testing.assert_array_equal(namespace["predict"](probes), predictions)
            print("tiny standalone bytes including weights", len(source.encode("ascii")))
        hits = int((rank[:, :5] == actual[:, None]).any(1).sum())
        # Additional out-of-alignment check. Replicate the left edge.
        shifted = np.take(probes, np.maximum(0, np.arange(64) - 2), axis=2)
        stress = int((model.predict(shifted) == actual).sum())
        size = model.weights.nbytes + (model.bias.nbytes if mode == "pixel" else 0)
        print(f"{mode:6} top1={count}/200 top5={hits}/200 right2={stress}/200 "
              f"parameter_bytes={size} label_bytes={model.labels.nbytes}", flush=True)
    return count


def evaluate():
    images = data()
    pos = np.arange(10)
    print("Primary: 5 gallery and 5 probe images per identity")
    for mode in MODES:
        trial(images, pos >= 5, mode, True)
    print("Secondary: 9 gallery and 1 probe image per identity, 10 folds")
    for mode in MODES:
        counts = [trial(images, pos == k, mode) for k in pos]
        print(f"{mode:6} top1={sum(counts)}/400 folds={counts}", flush=True)


# timeit repeats its setup statement before each measurement. Keep the same
# stream between repetitions so all probe positions appear equally often.
_runners = {}


def prepare(mode, batch):
    """Return a persistent callable. Batch 0 means time enrollment."""
    key = (mode, batch)
    if key not in _runners:
        _runners[key] = _runner(mode, batch)
    return _runners[key]


def _runner(mode, batch):
    x, y, p, _ = split(data(), np.arange(10) >= 5)
    model = enroll(mode, x, y)
    if batch == 0:
        return lambda: enroll(mode, x, y)
    if batch not in (1, 64):
        raise ValueError("Use 0, 1 or 64")
    if batch == 1:
        inputs = list(p)
    else:
        # Wrap in the same order, 50 batches cover each probe 16 times.
        inputs = list(np.tile(p, (16, 1, 1)).reshape(-1, batch, 64, 64))
    for sample in inputs:
        model.predict(sample)
    def cycle():
        while True:
            yield from inputs
    stream = cycle()
    return lambda: model.predict(next(stream))


def summarize(mode, batch):
    """Read timeit -n 1 -vvv -u usec raw times from stdin."""
    line = input()
    if not line.startswith("raw times: "):
        raise ValueError("Missing timeit raw timings")
    tokens = line[11:].split(", ")
    if not all(t.endswith(" usec") for t in tokens):
        raise ValueError("Run timeit with -u usec")
    samples = np.array([float(t.split()[0]) for t in tokens])
    p50, p95 = np.percentile(samples, [50, 95])
    print(f"{mode:6} batch={batch:2} n={len(samples):4} "
          f"p50_us={p50:.3f} p95_us={p95:.3f} "
          f"crops_per_s={1e6 * batch / p50:.0f}")
    # Preserve the measurements in a portable numeric CSV for auditing.
    np.savetxt(f"{mode}-{batch}.csv", samples, fmt="%.8g", header="us", comments="")


if __name__ == "__main__":
    evaluate()
