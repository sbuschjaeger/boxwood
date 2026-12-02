// The Python extension module boxwood._boxwood. It only moves data across the
// language boundary: arrays in, arrays out, errors as boxwood.Error (a subclass
// of ValueError). All numeric work happens in the C++ library.

// nanobind includes Python.h, which must come before every standard header: it defines feature macros
// (_POSIX_C_SOURCE, _XOPEN_SOURCE) that the C library headers would otherwise define first.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "boxwood/ensemble.hpp"
#include "boxwood/refinable.hpp"

namespace nb = nanobind;
using namespace boxwood;

namespace {

/// The input matrix: n observations of n_numeric float32 features, C-contiguous, in host memory or (for the CUDA
/// backend) in CUDA device memory.
using Input = nb::ndarray<const float, nb::ndim<2>, nb::c_contig>;

/// Puts `v` into a 2-D numpy array that owns the buffer: a capsule deletes the
/// heap copy of the vector once the array and all its views are gone.
template <class T>
nb::ndarray<T, nb::numpy, nb::ndim<2>, nb::device::cpu> owned(std::vector<T>&& v, size_t n, size_t cols) {
  auto* buf = new std::vector<T>(std::move(v));
  if (buf->empty()) buf->resize(1);  // keep the DLPack data pointer non-null
  nb::capsule owner(buf, [](void* p) noexcept { delete static_cast<std::vector<T>*>(p); });
  return nb::ndarray<T, nb::numpy, nb::ndim<2>, nb::device::cpu>(buf->data(), {n, cols}, owner);
}

const char* task_name(Task t) {
  return t == Task::regression ? "regression" : t == Task::binary ? "binary" : "multiclass";
}

const char* source_name(uint8_t source) { return source == 0 ? "numeric" : source == 1 ? "onehot" : "ctr"; }

const char* leaf_type_name(LeafType t) { return t == LeafType::int8 ? "int8" : "float32"; }

/// The categorical columns as Python passes them, dictionary-encoded: per
/// categorical feature a pair (n uint32 codes, the list of distinct strings);
/// empty for a numeric model.
using Codes = nb::ndarray<const uint32_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
using CatColumns = std::vector<std::pair<Codes, std::vector<std::string>>>;

/// string_views over a CatColumns, plus the spans a Batch needs. The views own the
/// references and must outlive the Batch that reads the spans.
struct CatSpans {
  std::vector<std::vector<std::string_view>> views;
  std::vector<std::span<const std::string_view>> spans;
  std::vector<std::span<const uint32_t>> codes;
};

CatSpans make_cat_spans(const CatColumns& cat) {
  CatSpans cs;
  cs.views.resize(cat.size());
  for (size_t f = 0; f < cat.size(); ++f) {
    const auto& [codes, values] = cat[f];
    for (const std::string& s : values) cs.views[f].emplace_back(s);
    cs.spans.emplace_back(cs.views[f]);
    cs.codes.emplace_back(codes.data(), codes.size());
  }
  return cs;
}

/// The Batch of numeric observations `x` and the categorical columns `cat`.
Batch make_batch(const Input& x, const CatSpans& cat) {
  const size_t n = x.shape(0);
  const bool on_device = x.device_type() == nb::device::cuda::value;
  if (!on_device && x.device_type() != nb::device::cpu::value) {
    throw nb::value_error("X must be in host memory or in CUDA device memory");
  }
  Batch b{std::span<const float>(x.data(), n * x.shape(1)), n, cat.spans};
  b.categorical_codes = cat.codes;
  b.numeric_on_device = on_device;
  return b;
}

/// A 1-D float64 array (targets, weights).
using Vec = nb::ndarray<const double, nb::ndim<1>, nb::c_contig>;

/// A Batch over arrays that the caller keeps alive.
Batch make_batch(const Input& x, const CatSpans& cat, const Vec& y, const Vec& w) {
  Batch b = make_batch(x, cat);
  b.y = std::span<const double>(y.data(), y.size());
  b.weight = std::span<const double>(w.data(), w.size());
  return b;
}

/// The FitResult as a dict.
nb::dict result_dict(const FitResult& r) {
  nb::dict d;
  d["objective_start"] = r.objective_start;
  d["objective"] = r.objective;
  d["holdout_loss_start"] = r.holdout_loss_start;
  d["holdout_loss"] = r.holdout_loss;
  d["sigma"] = r.sigma;
  d["iterations"] = r.iterations;
  d["converged"] = r.converged;
  return d;
}

/// Calls f(Optimizer&) with the optimizer object `obj` (a TreeNewton, GradientDescent or Adam) and, for Adam,
/// moves the new state back into `obj`.
template <class F>
auto with_optimizer(nb::handle obj, F f) {
  if (nb::isinstance<Adam>(obj)) {
    Adam& adam = nb::cast<Adam&>(obj);
    Optimizer o = std::move(adam);
    struct MoveBack {  // also when f throws
      Adam& adam;
      Optimizer& o;
      ~MoveBack() { adam = std::get<Adam>(std::move(o)); }
    } move_back{adam, o};
    return f(o);
  }
  if (nb::isinstance<GradientDescent>(obj)) {
    Optimizer o = nb::cast<GradientDescent>(obj);
    return f(o);
  }
  if (nb::isinstance<TreeNewton>(obj)) {
    Optimizer o = TreeNewton{};
    return f(o);
  }
  throw nb::type_error("optimizer must be a TreeNewton, GradientDescent or Adam");
}

/// Runs `method` of `self` on the observations `x` with the GIL released, into a fresh
/// n x `cols` buffer, and returns it as a numpy array that owns the buffer.
/// The categorical strings are turned into string_views before the release.
template <class T>
nb::ndarray<T, nb::numpy, nb::ndim<2>, nb::device::cpu> compute(
    const ObliviousTreeEnsemble& self, void (ObliviousTreeEnsemble::*method)(const Batch&, std::span<T>) const,
    const Input& x, const CatColumns& cat, size_t cols) {
  const size_t n = x.shape(0);
  std::vector<T> out(n * cols);
  const CatSpans cs = make_cat_spans(cat);
  const Batch batch = make_batch(x, cs);
  {
    nb::gil_scoped_release release;
    (self.*method)(batch, std::span<T>(out));
  }
  return owned(std::move(out), n, cols);
}

}  // namespace

NB_MODULE(_boxwood, m) {
  m.doc() = "boxwood's native core; use the boxwood package instead";

  nb::exception<boxwood::Error>(m, "Error", PyExc_ValueError);

  m.def("backends", &boxwood::available_backends,
        "Names of the backends available here: the CPU backends fastest first, then \"cuda\" if boxwood was "
        "built with CUDA and there is a CUDA device.");
  m.def("bit_exact", &boxwood::bit_exact,
        "False if boxwood was built with BOXWOOD_FMA=ON: results then differ by rounding between "
        "platforms and backends.");

  nb::class_<ObliviousTreeEnsemble>(m, "Ensemble")
      .def_static("from_catboost_json", &ObliviousTreeEnsemble::from_catboost_json, nb::arg("json"))
      .def_static(
          "from_bytes",
          [](nb::bytes data) {
            return ObliviousTreeEnsemble::from_bytes(
                std::span<const std::byte>(static_cast<const std::byte*>(data.data()), data.size()));
          },
          nb::arg("data"))
      .def("to_bytes",
           [](const ObliviousTreeEnsemble& self) {
             const std::vector<std::byte> v = self.to_bytes();
             return nb::bytes(v.data(), v.size());
           })
      .def(
          "predict_margin",
          [](const ObliviousTreeEnsemble& self, Input x, CatColumns categorical) {
            return compute(self, &ObliviousTreeEnsemble::predict_margin, x, categorical, self.n_outputs());
          },
          nb::arg("X"), nb::arg("categorical"))
      .def(
          "predict",
          [](const ObliviousTreeEnsemble& self, Input x, CatColumns categorical) {
            return compute(self, &ObliviousTreeEnsemble::predict, x, categorical, self.n_outputs());
          },
          nb::arg("X"), nb::arg("categorical"))
      .def(
          "leaf_index",
          [](const ObliviousTreeEnsemble& self, Input x, CatColumns categorical) {
            return compute(self, &ObliviousTreeEnsemble::leaf_index, x, categorical, self.n_trees());
          },
          nb::arg("X"), nb::arg("categorical"))
      .def("set_backend", &ObliviousTreeEnsemble::set_backend, nb::arg("name"))
      .def("set_threads", &ObliviousTreeEnsemble::set_threads, nb::arg("n"))
      .def(
          "set_leaf_type",
          [](ObliviousTreeEnsemble& self, std::string_view name) {
            if (name == "int8") {
              self.set_leaf_type(LeafType::int8);
            } else if (name == "float32") {
              self.set_leaf_type(LeafType::float32);
            } else {
              throw nb::value_error("leaf type must be \"int8\" or \"float32\"");
            }
          },
          nb::arg("name"))
      .def("info",
           [](const ObliviousTreeEnsemble& self) {
             const Info i = self.info();
             nb::dict d;
             d["task"] = nb::str(task_name(i.task));
             d["n_outputs"] = i.n_outputs;
             d["n_numeric"] = i.n_numeric;
             d["n_categorical"] = i.n_categorical;
             d["n_trees"] = i.n_trees;
             d["n_splits"] = i.n_splits;
             d["tree_bytes"] = i.tree_bytes;
             d["leaf_type"] = nb::str(leaf_type_name(i.leaf_type));
             d["numeric_flat_index"] = nb::cast(i.numeric_flat_index);
             d["categorical_flat_index"] = nb::cast(i.categorical_flat_index);
             return d;
           })
      .def(
          "splits",
          [](const ObliviousTreeEnsemble& self, uint32_t tree) {
            nb::list out;
            for (const ObliviousTreeEnsemble::Split& s : self.splits(tree)) {
              out.append(nb::make_tuple(source_name(s.source), s.index, s.kind == 1 ? "eq" : "gt", s.arg));
            }
            return out;
          },
          nb::arg("tree"))
      .def("leaves", &ObliviousTreeEnsemble::leaves, nb::arg("tree"))
      .def("bias", &ObliviousTreeEnsemble::bias)
      .def("numeric_borders",
           [](const ObliviousTreeEnsemble& self) {
             nb::list out;
             for (const ObliviousTreeEnsemble::NumericBorders& b : self.numeric_borders()) {
               out.append(nb::make_tuple(b.column, nb::cast(b.borders), b.nan_high));
             }
             return out;
           })
      .def("__copy__", [](const ObliviousTreeEnsemble& self) { return ObliviousTreeEnsemble(self); });

  nb::class_<TreeNewton>(m, "TreeNewton").def(nb::init<>());
  nb::class_<GradientDescent>(m, "GradientDescent")
      .def(nb::init<>())
      .def_rw("learning_rate", &GradientDescent::learning_rate);
  nb::class_<Adam>(m, "Adam")
      .def(nb::init<>())
      .def_rw("learning_rate", &Adam::learning_rate)
      .def_rw("t", &Adam::t)
      .def_rw("m", &Adam::m)
      .def_rw("v", &Adam::v);

  nb::class_<RefinableEnsemble, ObliviousTreeEnsemble>(m, "RefinableEnsemble")
      .def(nb::init<ObliviousTreeEnsemble>(), nb::arg("model"))
      .def("__copy__", [](const RefinableEnsemble& self) { return RefinableEnsemble(self); })
      .def_prop_ro("sigma", &RefinableEnsemble::sigma)
      .def(
          "fit",
          [](RefinableEnsemble& self, Input x, CatColumns categorical, Vec y, Vec weight, Input x_hold,
             CatColumns categorical_hold, Vec y_hold, Vec weight_hold, nb::handle optimizer, double lam, int max_iter,
             double tol, bool use_holdout, int patience, std::optional<double> sigma) {
            const CatSpans cat = make_cat_spans(categorical);
            const CatSpans hcat = make_cat_spans(categorical_hold);
            const Batch data = make_batch(x, cat, y, weight);
            const Batch hold = make_batch(x_hold, hcat, y_hold, weight_hold);
            const StopRule stop{max_iter, tol, use_holdout, patience};
            const FitResult r = with_optimizer(optimizer, [&](Optimizer& o) {
              nb::gil_scoped_release release;
              return self.fit(data, hold, o, lam, stop, sigma);
            });
            return result_dict(r);
          },
          nb::arg("X"), nb::arg("categorical"), nb::arg("y"), nb::arg("weight"), nb::arg("X_hold"),
          nb::arg("categorical_hold"), nb::arg("y_hold"), nb::arg("weight_hold"), nb::arg("optimizer"), nb::arg("lam"),
          nb::arg("max_iter"), nb::arg("tol"), nb::arg("use_holdout"), nb::arg("patience"), nb::arg("sigma").none())
      .def(
          "update",
          [](RefinableEnsemble& self, Input x, CatColumns categorical, Vec y, Vec weight, nb::handle optimizer,
             double lam, int steps, std::optional<double> sigma) {
            const CatSpans cat = make_cat_spans(categorical);
            const Batch data = make_batch(x, cat, y, weight);
            const FitResult r = with_optimizer(optimizer, [&](Optimizer& o) {
              nb::gil_scoped_release release;
              return self.update(data, o, lam, steps, sigma);
            });
            return result_dict(r);
          },
          nb::arg("X"), nb::arg("categorical"), nb::arg("y"), nb::arg("weight"), nb::arg("optimizer"), nb::arg("lam"),
          nb::arg("steps"), nb::arg("sigma").none())
      .def(
          "prune",
          [](RefinableEnsemble& self, Input x, CatColumns categorical, Vec y, Vec weight, double lam,
             std::optional<uint64_t> split_budget, std::optional<uint64_t> max_bytes, int max_iter, double tol,
             std::optional<double> sigma) {
            const CatSpans cat = make_cat_spans(categorical);
            const Batch data = make_batch(x, cat, y, weight);
            const StopRule stop{max_iter, tol, false, 1};
            nb::gil_scoped_release release;
            return self.prune(data, lam, Budget{split_budget, max_bytes}, stop, sigma);
          },
          nb::arg("X"), nb::arg("categorical"), nb::arg("y"), nb::arg("weight"), nb::arg("lam"),
          nb::arg("split_budget").none(), nb::arg("max_bytes").none(), nb::arg("max_iter"), nb::arg("tol"),
          nb::arg("sigma").none());
}
