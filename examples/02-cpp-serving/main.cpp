// Serve a CatBoost model with boxwood from C++.
//
// The program walks through the steps of serving a model: import it from CatBoost's JSON file, put
// observations into a boxwood::Batch, predict, time batches and single observations, and save the
// model as bytes for deployment. It uses the binary classifier of examples/models.
//
//   main examples/models/binary
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "boxwood/ensemble.hpp"

namespace {

std::string read_file(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) throw std::runtime_error("cannot read " + path);
  std::stringstream text;
  text << file.rdbuf();
  return text.str();
}

// The observations of test.csv. Each line holds six numbers (x0..x5), two strings (color, city)
// and the target y, which we skip. An empty number is a missing value.
struct Observations {
  size_t n = 0;
  std::vector<float> numeric;      // n rows of 6 values, one row after the other
  std::vector<std::string> color;  // n values
  std::vector<std::string> city;   // n values
};

Observations read_observations(const std::string& path) {
  Observations obs;
  std::stringstream lines(read_file(path));
  std::string line;
  std::getline(lines, line);  // skip the header
  while (std::getline(lines, line)) {
    std::stringstream fields(line);
    std::string field;
    for (int column = 0; column < 6; ++column) {
      std::getline(fields, field, ',');
      obs.numeric.push_back(field.empty() ? NAN : std::strtof(field.c_str(), nullptr));
    }
    std::getline(fields, obs.color.emplace_back(), ',');
    std::getline(fields, obs.city.emplace_back(), ',');
    ++obs.n;
  }
  return obs;
}

double microseconds_since(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 2) {
    std::fprintf(stderr, "usage: %s <examples/models/binary>\n", argv[0]);
    return 2;
  }
  const std::string dir = std::string(argv[1]) + "/";
  // Every check of the API (a damaged file, a batch of the wrong shape) throws boxwood::Error.
  try {
    // 1. Import the model, saved by CatBoost with model.save_model(path, format="json").
    const auto model = boxwood::ObliviousTreeEnsemble::from_catboost_json(read_file(dir + "model.json"));
    const boxwood::Info info = model.info();
    std::printf("1. imported a model with %u trees, %u numeric and %u categorical features\n", info.n_trees,
                info.n_numeric, info.n_categorical);

    // 2. Put the observations into a Batch.
    // A Batch does not own data, it points at it: the numeric values as one float array with a row
    // of n_numeric values per observation, and one array of strings per categorical feature. The
    // features come in the order of the training data (x0..x5, then color and city).
    const Observations obs = read_observations(dir + "test.csv");
    const std::vector<std::string_view> color(obs.color.begin(), obs.color.end());
    const std::vector<std::string_view> city(obs.city.begin(), obs.city.end());
    boxwood::Batch batch{obs.numeric, obs.n};
    batch.categorical = {color, city};
    std::printf("2. read %zu observations\n", obs.n);

    // 3. Predict.
    // predict() writes the probabilities of a classifier, predict_margin() the raw sum of the trees;
    // both one row of n_outputs values per observation. A Workspace holds the scratch memory of a
    // prediction: made once and reused, the predictions allocate nothing.
    boxwood::Workspace workspace = model.make_workspace();
    std::vector<double> probability(obs.n * info.n_outputs);
    model.predict(batch, probability, workspace);
    std::printf("3. the first three probabilities: %.3f %.3f %.3f\n", probability[0], probability[1], probability[2]);

    // 4. Time it: the whole batch at once, then one observation per call, as a server answering
    // single requests. For one observation the Batch points at its row and at one string per feature.
    auto start = std::chrono::steady_clock::now();
    model.predict(batch, probability, workspace);
    std::printf("4. %zu observations in one call: %.1f us\n", obs.n, microseconds_since(start));

    std::vector<double> one(info.n_outputs);
    std::string_view one_color, one_city;
    boxwood::Batch single{{}, 1};
    single.categorical = {std::span(&one_color, 1), std::span(&one_city, 1)};
    start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < obs.n; ++i) {
      single.numeric = std::span(obs.numeric).subspan(i * info.n_numeric, info.n_numeric);
      one_color = color[i];
      one_city = city[i];
      model.predict(single, one, workspace);
    }
    std::printf("   one observation per call: %.1f us each\n", microseconds_since(start) / static_cast<double>(obs.n));

    // 5. Save and load.
    // to_bytes() is the compact binary form of the model; from_bytes() loads it without a JSON
    // parser, which is how a model ships to a device (see the ESP32 example).
    const std::vector<std::byte> bytes = model.to_bytes();
    const auto loaded = boxwood::ObliviousTreeEnsemble::from_bytes(bytes);
    std::vector<double> again(probability.size());
    loaded.predict(batch, again, workspace);
    std::printf("5. saved %zu bytes; the loaded model predicts the same: %s\n", bytes.size(),
                again == probability ? "yes" : "no");
  } catch (const std::exception& error) {
    std::fprintf(stderr, "error: %s\n", error.what());
    return 1;
  }
  return 0;
}
