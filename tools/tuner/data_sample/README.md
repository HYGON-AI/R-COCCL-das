# data_sample

Optional lightweight probe/tuner sample (`dp_grad_16mb.f32`: 16 MiB of float32
gradient data, 4,194,304 elements). It is intentionally not committed to this
repository; when a sample file is placed here, `coccl_tuner` and `coccl_probe`
use it as the default file-backed sample. Ranks tile it cyclically with a
per-rank offset so any payload size can be loaded from this small file.

Without a sample file the probe/tuner falls back to the built-in calibrated
synthetic distribution, which works out of the box.
