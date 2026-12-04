# Running a case

## From the repository root

Run every example from the root of the repository; it writes its output to
`example/<case>/out/`, which it creates:

```bash
./build/example/shock_tube_multi
```

## Options

Options are given as `--name=value`. Each case lists its options at the top of
its source file, `example/<case>/<case>.cpp`, for example:

```bash
./build/example/shock_tube_multi --model=6 --evolve=acti
```

An option the case does not know stops the run with an error, so a typo never
goes unnoticed. Options that most cases share:

| Option | Meaning |
|---|---|
| `--level=<n>` | the finest mesh level: a cell there is `2^n` times smaller than the domain |
| `--evolve=<name>` | the time integrator: `muscl_hancock`, `acti`, `ssprk2` |

The output file names carry every option that differs from its default, so
runs with different settings never overwrite each other.

## Looking at the results

| Output | Open with |
|---|---|
| `.htg` (2-D and 3-D adaptive meshes) | ParaView: *File → Open*, then *Apply* |
| `.vtu` (surfaces, unstructured data) | ParaView |
| `.csv` (one-dimensional cases) | any plotting tool, e.g. Python with pandas |

A series of frames `<name>_0000.htg`, `<name>_0001.htg`, ... opens in
ParaView as one time series.
