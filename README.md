# FlashFace NumPy

**40 identities, 200 held-out portraits.** Fast got **199/200** correct at
**20.42 microseconds** median per crop. Dual got **200/200** at **54.08
microseconds**. Tiny fits an entire trained 40-way classifier into **5,436
printable ASCII bytes** and got **187/200**.

This is closed-set identification on **Olivetti**, starting with an aligned
64x64 grayscale crop. Every person is enrolled. The task is to choose a
gallery ID. There is no full-photo detector, face alignment or unknown-person
rejection. Only Python and NumPy are needed. No neural nets, pretrained
embeddings or gradient descent.

## Results

Apple M5 Pro (18-core), macOS 26.5.1 arm64, CPython 3.12.14, NumPy 2.3.5
with Accelerate. CPU only. Single process with BLAS thread limits requested
at 1. The primary split enrolls the first five images of each person and
reserves the last five, for 200 gallery images and 200 probes.

| Method | Rank-1 | p50 / crop | p95 / crop | Crops/s (64) | Enroll 200 | Parameters |
| :-- | --: | --: | --: | --: | --: | --: |
| Pixel 1-NN | 87.5% | 11.17 us | 15.09 us | 292,464 | 0.48 ms | 3,277,600 B |
| Tiny | 93.5% | 6.88 us | 8.17 us | 598,019 | 7.77 ms | 5,120 B |
| Fast | 99.5% | 20.42 us | 58.59 us | 126,649 | 24.72 ms | 81,920 B |
| Dual | 100.0% | 54.08 us | 78.59 us | 30,240 | 79.85 ms | 209,920 B |

**Choosing a mode.** Start with Fast for the latency/accuracy tradeoff.
Dual recovered the one remaining error and tolerated a small crop offset
better. Tiny has the lowest latency and the smallest parameter payload, with
13 errors. Here, "us" means microseconds.

| Method | Rank-1 | Rank-5 | Shifted right 2 px, rank-1 | 10-fold rank-1 |
| :-- | --: | --: | --: | --: |
| Pixel 1-NN | 175/200 | 187/200 | 166/200 | 380/400 |
| Tiny | 187/200 | 198/200 | 174/200 | 390/400 |
| Fast | 199/200 | 200/200 | 195/200 | 400/400 |
| Dual | 200/200 | 200/200 | 200/200 | 400/400 |

- **Evaluation.** Model selection used only the first five images per
  identity. Each development fold withheld one of those five before any
  augmentation. The final 5+5 evaluation uses no test-set fitting or
  normalization. Repeating it one crop at a time after permuting the
  enrollment order, probe order and class IDs gave the same three totals.
  The two-pixel test changes only probes and replicates the left border.
  Secondary ten-fold scores use nine photos per identity to predict the
  tenth, refitting each fold. These folds reuse the dataset and include
  development images, so they are not independent confirmation.
- **Timing.** The timed path starts at an in-memory uint8 array and ends
  at an identity, including feature extraction and matching. Single-image
  p50/p95 use 4,000 warm calls cycling over all 200 probes. Throughput is
  64 divided by the median duration of 250 batches of 64, also rotating.
  Each enrollment number is the median of 21 fits. Disk access, decoding,
  detection and alignment are excluded. Scheduling produced outliers
  (e.g. Fast's slowest single call took 208.5 us). These are measurements
  on one machine, not latency guarantees.
- **Size.** Parameters are stored weight bytes, including the bias for
  Pixel. Integer label arrays add 320 bytes. The saved NumPy archives for
  Tiny, Fast and Dual are 6,208 / 83,008 / 211,008 bytes respectively.
  The shared library source is 6,631 bytes. Only the standalone Tiny number
  combines executable source and parameters. Fixed resize tables and Tiny's
  expanded in-memory matrix are generated at load time.

[Protocol](PROTOCOL.md) / [Counts, fold results and timing summary](results.txt) /
[All 17,084 timing samples in microseconds](timings.csv). In the timing
files batch 0 denotes enrollment, where crops/s is unused.

## Reproduce

Use Python 3.12 with NumPy. The recognizer imports only NumPy. The tests
and benchmark import this local code. An external Python `timeit` process
provides the clock. No model downloads or SciPy required.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy==2.3.5

curl -fL https://ndownloader.figshare.com/files/5976027 -o olivettiFaces.mat
echo "b612fb967f2dc77c9c62d3e1266e0c73d5fca46a4b8906c18e454d41af987794  olivettiFaces.mat" | shasum -a 256 -c -
```

Check that the last line says `OK` before continuing. The
[PMTK3 mirror](https://github.com/probml/pmtk3/blob/master/bigData/olivettiFaces/olivettiFaces.mat)
provided the byte-identical file for the published run.
[scikit-learn's loader](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_olivetti_faces.py)
documents the checksum, image orientation and grouping. The reader here
handles just that file's first matrix. Each column is one 64x64 crop in
MATLAB order. Pixels stay uint8 throughout loading.

```sh
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python test_flashface.py
python benchmark.py
```

For timing, use the same environment and working directory. This command
writes one CSV per run and prints percentiles. The loop just starts the
Python clock and formats its output. Each timed statement calls the model
once. Use the median and p95 of all samples, ignoring timeit's best-of line.

```sh
for mode in pixel tiny fast dual; do
  for batch in 0 1 64; do
    case $batch in
      0) n=21 ;;
      1) n=4000 ;;
      64) n=250 ;;
    esac
    python -m timeit -n 1 -r "$n" -vvv -u usec -s "from benchmark import prepare; run=prepare('$mode',$batch)" 'run()' | python -c "from benchmark import summarize; summarize('$mode',$batch)"
  done
done
```

## Try it

With the verified data file in the current directory:

```python
import numpy as np
from flashface import FlashFace
from benchmark import data, split

x, ids, probes, truth = split(data(), np.arange(10) >= 5)
model = FlashFace.fit(x, ids, mode="fast")
print(model.predict(probes[0]))  # one-element array
print((model.predict(probes) == truth).mean())
model.save("local.npz")
restored = FlashFace.load("local.npz")
np.testing.assert_array_equal(restored.predict(probes), model.predict(probes))
```

For your own gallery, supply a uint8 `(N,64,64)` array and a length-N
array of integer or string identities. Match the framing and illumination
of your probes. Enroll at least two people. Use the same person ID for all
their crops. A single probe can also have shape `(64,64)`. Scores are
relative, with columns in `model.labels` order. Refit to add an identity.

### One-line, weights-included edition

Train with zero-based consecutive integer IDs. This produces a complete,
standalone program with no external gallery. Its input is an aligned
uint8 NumPy array. It is a separate size/accuracy tradeoff from Fast and Dual.

```python
tiny = FlashFace.fit(x, ids, "tiny")
src = tiny.source()
assert src.isascii() and src.isprintable()
print(len(src))  # 5436 bytes for the 40-way task, no trailing newline
with open("embedded.py", "w", encoding="ascii") as out:
    out.write(src)
from embedded import predict
np.testing.assert_array_equal(predict(probes), tiny.predict(probes))
```

Treat the generated source and saved weights as sensitive gallery data.
Keep both local. Use images only with appropriate permission.

## How it works

1. **Encode edges.** Fast downsamples with separable triangular windows.
   Two finite differences give vertical and horizontal contrast. Their
   sum and difference give the diagonals. Split each direction by sign,
   cap responses at 20, pool spatially, then take square roots. This
   yields 8 x 8 x 8 = 512 features. These differences operate on pixels.
2. **Combine scales.** Dual normalizes that descriptor and a second,
   finer 8 x 10 x 10 descriptor separately before concatenating them.
   The extra scale preserves finer details but costs more per call.
3. **Solve once.** At enrollment, add mirrors and four translated views
   with their mirrors. Unit-normalize rows of the feature matrix F.
   Solve ridge regression against one-hot IDs Y with a direct linear
   solve on the smaller of the sample and feature dimensions, e.g.
   `(F.T @ F + lambda * I) W = F.T @ Y`. There is no neural network
   and no gradient descent. Augmented examples stay out of inference.
4. **Score in one matrix product.** Return the label of the largest
   component of `features @ W`. The common final normalization divisor
   can be dropped for argmax. One column per identity keeps inference
   independent of the number of photos per person.

**Tiny** takes a different shortcut. It uses centered 16x16 intensities.
Mirror augmentation makes the linear filters symmetric, so it stores
only eight columns per row. Round to 81 levels and encode each in a
printable ASCII byte. At load time expand the other half and subtract
the column means from the filters. This folds brightness centering into
the weights. The full standalone cost is 5,120 bytes of parameters plus
316 bytes of Python. Class IDs are implicit in column order.

## Scope and credits

This is a small, controlled, closed-set study. A perfect score here says
little about unseen people, arbitrary camera angles, lighting, demographic
performance, spoofing or a gallery with thousands of identities. The
classifier will assign a known label even to an unknown person. Do not
use these results as evidence for authentication or access control.

Data credit: [AT&T Laboratories Cambridge, The Database of Faces](https://cam-orl.co.uk/facedatabase.html/),
64x64 version via Sam Roweis. Images and fitted classifiers are excluded.
Inspired by [Miles Cranmer's tiny MNIST experiment](https://x.com/MilesCranmer)
and [Jiayi Weng's Heuristic Learning essay](https://trinkle23897.github.io/beating-neural-nets/).
The original challenge counted the classifier and its weights together.
MNIST accuracy and closed-set face identification accuracy are different tasks.
