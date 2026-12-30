"""Deterministic synthetic tests. Run with python test_flashface.py."""

import numpy as np

from flashface import FlashFace
from benchmark import split


def rejects(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Input was unexpectedly accepted")


def test():
    rng = np.random.default_rng(12)
    x = rng.integers(0, 35, size=(9, 64, 64), dtype="u1")
    for i in range(3):
        x[i::3, 8 + 15*i:18 + 15*i, 8:56] += 170
    y = np.arange(9) % 3
    for mode in FlashFace.widths:
        model = FlashFace.fit(x, y, mode)
        p = model.predict(x)
        np.testing.assert_array_equal(p, y)
        np.testing.assert_array_equal(p, [model.predict(row)[0] for row in x])
        np.testing.assert_array_equal(model.predict(x[::-1]), p[::-1])
        assert np.isfinite(model.scores(np.zeros_like(x))).all()
        if mode == "tiny":
            code = model.source()
            assert code.isascii() and code.isprintable()
            ctx = {}
            exec(code, ctx)
            np.testing.assert_array_equal(ctx["predict"](x), p)
        else:
            rejects(model.source)
        rejects(lambda: model.predict(x[:, :, :63]))
        rejects(lambda: model.predict(x.astype("f")))
        rejects(lambda: model.predict(x[:0]))
    names = np.array(["a", "c", "b"])[y]
    named = FlashFace.fit(x, names, "tiny")
    np.testing.assert_array_equal(named.predict(x), names)
    rejects(named.source)
    rejects(lambda: FlashFace.fit(x, y[:-1]))
    rejects(lambda: FlashFace.fit(x, y*0))
    rejects(lambda: FlashFace.fit(x, y, "other"))
    indices = np.broadcast_to(np.arange(400).reshape(40, 10, 1, 1), (40, 10, 64, 64))
    pos = np.arange(10)
    for mask in [pos >= 5] + [pos == i for i in pos]:
        tx, ty, px, py = split(indices, mask)
        a, b = tx[:, 0, 0], px[:, 0, 0]
        assert not np.intersect1d(a, b).size
        assert np.union1d(a, b).size == 400
        np.testing.assert_array_equal(ty, a // 10)
        np.testing.assert_array_equal(py, b // 10)
    print("OK: modes, labels, standalone export, batch parity, bad inputs, splits")


if __name__ == "__main__":
    test()
