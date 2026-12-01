// Load the three example models from C++ and predict their test observations.
//
// For each task: import the CatBoost JSON model, read test.csv, predict the margins with a
// workspace made up front (so the prediction allocates nothing), and compare them bit for bit with
// boxwood's reference expected.csv. Then predict the same observations dictionary-encoded, save the
// model with to_bytes, load it with from_bytes and check that both predict the same, and predict one
// observation at a time, as a server answering single requests would. Last, check that a wrong shape
// and damaged bytes throw boxwood::Error. Exits with 1 if a check fails. The docs include the
// sections between the --8<-- markers.
//
//   serve <examples/models>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

#include "boxwood/ensemble.hpp"

namespace {

std::string read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    std::fprintf(stderr, "cannot read %s\n", path.c_str());
    std::exit(1);
  }
  std::stringstream text;
  text << file.rdbuf();
  return text.str();
}

// The fields of one CSV line. The example files have no quoted fields.
std::vector<std::string> split_line(const std::string& line) {
  std::vector<std::string> fields;
  std::stringstream in(line);
  std::string field;
  while (std::getline(in, field, ',')) fields.push_back(field);
  if (!line.empty() && line.back() == ',') fields.emplace_back();  // a trailing empty field
  return fields;
}

// A CSV file as rows of fields, without the header.
std::vector<std::vector<std::string>> read_csv(const std::string& path) {
  std::stringstream in(read_file(path));
  std::string line;
  std::getline(in, line);  // the header
  std::vector<std::vector<std::string>> rows;
  while (std::getline(in, line)) rows.push_back(split_line(line));
  return rows;
}

// The observations of test.csv in the layout of a boxwood::Batch. The columns of the file are in
// CatBoost's column order, so info.numeric_flat_index and info.categorical_flat_index say which
// column holds which feature. A Batch points into this struct, so it must outlive the Batch.
struct Observations {
  size_t n = 0;
  std::vector<float> numeric;                        // n x n_numeric, row-major
  std::vector<std::vector<std::string>> categories;  // one column per categorical feature
  std::vector<std::vector<std::string_view>> views;  // the same strings as string_views
};

Observations read_observations(const std::string& path, const boxwood::Info& info) {
  const auto rows = read_csv(path);
  Observations obs;
  obs.n = rows.size();
  obs.categories.resize(info.n_categorical);
  for (const auto& row : rows) {
    // strtof reads the nine significant digits back to the same float32; an empty field is a
    // missing value (NaN), and "inf" / "-inf" are infinite.
    for (const uint32_t column : info.numeric_flat_index) {
      const std::string& field = row[column];
      obs.numeric.push_back(field.empty() ? NAN : std::strtof(field.c_str(), nullptr));
    }
    for (uint32_t c = 0; c < info.n_categorical; ++c) obs.categories[c].push_back(row[info.categorical_flat_index[c]]);
  }
  for (const auto& column : obs.categories) obs.views.emplace_back(column.begin(), column.end());
  return obs;
}

// expected.csv: n x n_outputs float64 margins with seventeen digits, which strtod reads back exactly.
std::vector<double> read_expected(const std::string& path) {
  std::vector<double> margins;
  for (const auto& row : read_csv(path)) {
    for (const auto& field : row) margins.push_back(std::strtod(field.c_str(), nullptr));
  }
  return margins;
}

// The observations of `obs` dictionary-encoded, the faster input for categorical features: per
// feature, the distinct values (the dictionary) and the index of every observation's value in it.
// Each distinct value is then hashed once per call, not once per observation.
struct Encoded {
  std::vector<std::vector<std::string_view>> dictionaries;
  std::vector<std::vector<uint32_t>> codes;
};

Encoded encode(const Observations& obs) {
  Encoded encoded;
  for (const auto& column : obs.views) {
    std::map<std::string_view, uint32_t> index;
    auto& dictionary = encoded.dictionaries.emplace_back();
    auto& codes = encoded.codes.emplace_back();
    for (const std::string_view value : column) {
      const auto [it, inserted] = index.try_emplace(value, static_cast<uint32_t>(dictionary.size()));
      if (inserted) dictionary.push_back(value);
      codes.push_back(it->second);
    }
  }
  return encoded;
}

bool check_task(const std::string& models, const std::string& task) {
  const std::string dir = models + "/" + task + "/";
  // --8<-- [start:load]
  // A model saved by CatBoost with save_model(path, format="json").
  auto model = boxwood::ObliviousTreeEnsemble::from_catboost_json(read_file(dir + "model.json"));
  const boxwood::Info info = model.info();
  // --8<-- [end:load]
  const Observations obs = read_observations(dir + "test.csv", info);
  const std::vector<double> expected = read_expected(dir + "expected.csv");

  // --8<-- [start:predict]
  // numeric: n x n_numeric float32 values, observation-major, NaN = missing; categorical: one span of
  // n strings per categorical feature, in CatBoost's order. The Batch points at that memory.
  boxwood::Batch batch{obs.numeric, obs.n};
  for (const auto& column : obs.views) batch.categorical.emplace_back(column);

  // A workspace made up front: the prediction then allocates nothing.
  boxwood::Workspace workspace = model.make_workspace();
  std::vector<double> margin(obs.n * info.n_outputs);  // n x n_outputs, observation-major
  model.predict_margin(batch, margin, workspace);
  // --8<-- [end:predict]
  if (margin != expected) {
    std::printf("%s: margins differ from expected.csv\n", task.c_str());
    return false;
  }

  // --8<-- [start:encoded]
  const Encoded encoded = encode(obs);
  boxwood::Batch encoded_batch{obs.numeric, obs.n};
  for (uint32_t c = 0; c < info.n_categorical; ++c) {
    encoded_batch.categorical.emplace_back(encoded.dictionaries[c]);  // the dictionary of feature c
    encoded_batch.categorical_codes.emplace_back(encoded.codes[c]);   // n indices into it
  }
  std::vector<double> again(margin.size());
  model.predict_margin(encoded_batch, again, workspace);  // the same bits as the strings
  // --8<-- [end:encoded]
  if (again != expected) {
    std::printf("%s: the dictionary-encoded batch predicts differently\n", task.c_str());
    return false;
  }

  // --8<-- [start:bytes]
  // The bytes of to_bytes are the deployable model: from_bytes needs no JSON parser.
  const std::vector<std::byte> bytes = model.to_bytes();
  const auto loaded = boxwood::ObliviousTreeEnsemble::from_bytes(bytes);
  loaded.predict_margin(batch, again, workspace);  // floats are copied raw: the same bits
  // --8<-- [end:bytes]
  if (again != expected) {
    std::printf("%s: the model loaded from to_bytes predicts differently\n", task.c_str());
    return false;
  }

  // --8<-- [start:single]
  // One observation per call, as a server answering single requests: the Batch of observation i
  // points at its numeric row and at one category string per feature.
  std::vector<double> one(info.n_outputs);
  std::vector<std::string_view> row_categories(info.n_categorical);
  boxwood::Batch single{{}, 1};
  for (uint32_t c = 0; c < info.n_categorical; ++c) single.categorical.emplace_back(&row_categories[c], 1);
  const auto start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < obs.n; ++i) {
    single.numeric = std::span(obs.numeric).subspan(i * info.n_numeric, info.n_numeric);
    for (uint32_t c = 0; c < info.n_categorical; ++c) row_categories[c] = obs.views[c][i];
    model.predict(single, one, workspace);  // the task's link: identity, sigmoid or softmax
  }
  // --8<-- [end:single]
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();

  std::printf("%-10s %u trees, %u output(s): bit-exact on %zu rows, %zu bytes, one row %.1f us\n", task.c_str(),
              info.n_trees, info.n_outputs, obs.n, bytes.size(), us / static_cast<double>(obs.n));
  return true;
}

// Every check of the API throws boxwood::Error (a std::runtime_error): a batch of the wrong shape,
// damaged bytes. The kernels never check and never throw.
bool check_errors(const std::string& models) {
  const auto model = boxwood::ObliviousTreeEnsemble::from_catboost_json(read_file(models + "/regression/model.json"));
  int caught = 0;
  // --8<-- [start:errors]
  std::vector<float> numeric(2 * model.info().n_numeric, 0.5f);
  std::vector<double> margin(3);
  try {
    model.predict_margin(boxwood::Batch{numeric, 3}, margin);  // 3 observations, but 2 rows of values
  } catch (const boxwood::Error& error) {
    std::printf("error: %s\n", error.what());
    ++caught;
  }
  std::vector<std::byte> bytes = model.to_bytes();
  bytes.resize(bytes.size() / 2);  // truncated
  try {
    boxwood::ObliviousTreeEnsemble::from_bytes(bytes);
  } catch (const boxwood::Error& error) {
    std::printf("error: %s\n", error.what());
    ++caught;
  }
  // --8<-- [end:errors]
  return caught == 2;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <examples/models>\n", argv[0]);
    return 2;
  }
  bool ok = true;
  for (const char* task : {"regression", "binary", "multiclass"}) {
    try {
      ok = check_task(argv[1], task) && ok;
    } catch (const boxwood::Error& error) {
      std::printf("%s: %s\n", task, error.what());
      ok = false;
    }
  }
  ok = check_errors(argv[1]) && ok;
  std::printf(ok ? "all checks passed\n" : "a check failed\n");
  return ok ? 0 : 1;
}
