// Predict the three example models on an ESP32 and compare with the host, bit for bit.
//
// models.h (written by prepare.py) holds each model as the bytes of to_bytes, its test
// observations and the margins boxwood computed for them on the host. The firmware loads every
// model with from_bytes, predicts all observations with the scalar backend and compares the
// margins with the host's as IEEE-754 bits; then it times one observation per call. It prints one
// line per task and "PASS" or "FAIL" on the serial port (run_qemu.py waits for that line). The docs
// include the section between the --8<-- markers.
#include <Arduino.h>

#include <cstring>
#include <span>
#include <vector>

#include "boxwood/ensemble.hpp"
#include "models.h"

namespace {

bool check_task(const models::Task& task) {
  // --8<-- [start:predict]
  const auto model = boxwood::ObliviousTreeEnsemble::from_bytes(std::as_bytes(std::span(task.model, task.model_size)));
  boxwood::Workspace workspace = model.make_workspace();  // so the predictions allocate nothing

  boxwood::Batch batch{std::span(task.numeric, task.n_rows * task.n_numeric), task.n_rows};
  for (uint32_t c = 0; c < task.n_categorical; ++c) {
    batch.categorical.emplace_back(task.categorical + c * task.n_rows, task.n_rows);
  }
  std::vector<double> margin(task.n_rows * task.n_outputs);
  model.predict_margin(batch, margin, workspace);
  // --8<-- [end:predict]
  // memcmp compares the bits: the same doubles, including the sign of a zero.
  size_t mismatches = 0;
  for (size_t i = 0; i < task.n_rows; ++i) {
    const size_t offset = i * task.n_outputs;
    if (std::memcmp(&margin[offset], &task.expected[offset], task.n_outputs * sizeof(double)) != 0) ++mismatches;
  }

  // One observation per call, as a device that predicts each new reading.
  std::vector<double> one(task.n_outputs);
  std::vector<std::string_view> row_categories(task.n_categorical);
  boxwood::Batch single{{}, 1};
  for (uint32_t c = 0; c < task.n_categorical; ++c) single.categorical.emplace_back(&row_categories[c], 1);
  const uint32_t start = micros();
  for (size_t i = 0; i < task.n_rows; ++i) {
    single.numeric = std::span(task.numeric + i * task.n_numeric, task.n_numeric);
    for (uint32_t c = 0; c < task.n_categorical; ++c) row_categories[c] = task.categorical[c * task.n_rows + i];
    model.predict(single, one, workspace);
  }
  const uint32_t elapsed = micros() - start;

  Serial.printf("%-10s %u trees: %u of %u rows bit-exact, %u bytes, one row %u us\n", task.name, model.n_trees(),
                static_cast<unsigned>(task.n_rows - mismatches), static_cast<unsigned>(task.n_rows),
                static_cast<unsigned>(task.model_size), static_cast<unsigned>(elapsed / task.n_rows));
  return mismatches == 0;
}

}  // namespace

void setup() {
  Serial.begin(115200);
  Serial.println("boxwood on ESP32: the example models with the scalar backend");
  bool ok = true;
  for (const models::Task& task : models::tasks) {
    try {
      ok = check_task(task) && ok;
    } catch (const boxwood::Error& error) {  // a damaged model or a wrong shape
      Serial.printf("%s: %s\n", task.name, error.what());
      ok = false;
    }
  }
  Serial.println(ok ? "PASS" : "FAIL");
}

void loop() { delay(1000); }
