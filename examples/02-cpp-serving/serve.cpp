// Load the three example models from C++ and predict their test observations.
//
// For each task: import the CatBoost JSON model, read test.csv, predict the margins with a
// workspace made up front (so the prediction allocates nothing), and compare them bit for bit with
// boxwood's reference expected.csv. Then save the model with to_bytes, load it with from_bytes and
// check that it predicts the same, and predict one observation at a time, as a server answering
// single requests would. Exits with 1 if a check fails.
//
//   serve <examples/models>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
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
// column holds which feature. The Batch points into this struct, so it must outlive the Batch.
struct Observations {
  size_t n = 0;
  std::vector<float> numeric;                        // n x n_numeric, row-major
  std::vector<std::vector<std::string>> categories;  // one column per categorical feature
  std::vector<std::vector<std::string_view>> views;  // the same strings as string_views

  boxwood::Batch batch() const {
    boxwood::Batch batch{numeric, n};
    for (const auto& column : views) batch.categorical.emplace_back(column);
    return batch;
  }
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

bool check_task(const std::string& models, const std::string& task) {
  const std::string dir = models + "/" + task + "/";
  auto model = boxwood::ObliviousTreeEnsemble::from_catboost_json(read_file(dir + "model.json"));
  const boxwood::Info info = model.info();
  const Observations obs = read_observations(dir + "test.csv", info);
  const std::vector<double> expected = read_expected(dir + "expected.csv");
  const boxwood::Batch batch = obs.batch();

  // All observations at once, with a workspace: after make_workspace the call allocates nothing.
  boxwood::Workspace workspace = model.make_workspace();
  std::vector<double> margin(obs.n * info.n_outputs);
  model.predict_margin(batch, margin, workspace);
  if (margin != expected) {
    std::printf("%s: margins differ from expected.csv\n", task.c_str());
    return false;
  }

  // The bytes of to_bytes are the deployable model: from_bytes needs no JSON parser.
  const std::vector<std::byte> bytes = model.to_bytes();
  const auto loaded = boxwood::ObliviousTreeEnsemble::from_bytes(bytes);
  std::vector<double> again(margin.size());
  loaded.predict_margin(batch, again, workspace);
  if (again != expected) {
    std::printf("%s: the model loaded from to_bytes predicts differently\n", task.c_str());
    return false;
  }

  // One observation per call, as a server answering single requests. The Batch of observation i
  // points at its numeric row and at one category string per feature.
  std::vector<double> one(info.n_outputs);
  std::vector<std::string_view> row_categories(info.n_categorical);
  const auto start = std::chrono::steady_clock::now();
  for (size_t i = 0; i < obs.n; ++i) {
    boxwood::Batch single{std::span<const float>(obs.numeric).subspan(i * info.n_numeric, info.n_numeric), 1};
    for (uint32_t c = 0; c < info.n_categorical; ++c) {
      row_categories[c] = obs.views[c][i];
      single.categorical.emplace_back(std::span<const std::string_view>(&row_categories[c], 1));
    }
    model.predict(single, one, workspace);  // the task's link: identity, sigmoid or softmax
  }
  const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();

  std::printf("%-10s %u trees, %u output(s): bit-exact on %zu rows, %zu bytes, one row %.1f us\n", task.c_str(),
              info.n_trees, info.n_outputs, obs.n, bytes.size(), us / static_cast<double>(obs.n));
  return true;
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
    } catch (const boxwood::Error& error) {  // every check of the API throws boxwood::Error
      std::printf("%s: %s\n", task, error.what());
      ok = false;
    }
  }
  std::printf(ok ? "all checks passed\n" : "a check failed\n");
  return ok ? 0 : 1;
}
