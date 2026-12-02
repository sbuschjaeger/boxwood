# How-to guides

Short recipes, one task each. They assume you know the basics from the [tutorials](../tutorials/index.md).

- [Fit on data larger than memory](large-data.md): memory-mapped arrays, and streams with `update`.
- [Save and load a model](save-load.md): pickle, joblib and the binary format.
- [Use boxwood from C++](cpp.md): link the library, build a `Batch`, predict.
- [Run on a microcontroller](microcontroller.md): boxwood as a PlatformIO library, the model as bytes, on an ESP32.
- [Run on a GPU](gpu.md): the CUDA backend for prediction and refinement.
- [Export to scikit-learn](export.md): the trees as a scikit-learn model, for tools that read those.
- [Benchmark against CatBoost](benchmark.md): reproduce the speed tables.
