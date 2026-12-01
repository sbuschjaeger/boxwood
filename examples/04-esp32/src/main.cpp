// Predict with a boxwood model on an ESP32.
//
// The firmware loads the binary model from the bytes prepare.py compiled into model.h, predicts the
// test observations, compares the margins with the ones boxwood computed on the host, and times one
// prediction. It prints the results on the serial port and ends with PASS if every margin is
// exactly the host's, FAIL otherwise (run_qemu.py waits for that line).
#include <Arduino.h>

#include <cstring>
#include <span>
#include <vector>

#include "boxwood/ensemble.hpp"
#include "model.h"

void setup() {
  Serial.begin(115200);
  Serial.println("boxwood on an ESP32");
  try {
    // 1. Load the model. from_bytes() reads the output of to_bytes(); it needs no JSON parser.
    const auto model = boxwood::ObliviousTreeEnsemble::from_bytes(std::as_bytes(std::span(model_bytes)));
    Serial.printf("1. loaded a model with %u trees from %u bytes\n", model.n_trees(),
                  static_cast<unsigned>(sizeof model_bytes));

    // 2. Predict all observations, as on the host: a Batch points at the numeric values (six per
    // row) and at one array of strings per categorical feature. The Workspace holds the scratch
    // memory, so the prediction allocates nothing.
    boxwood::Batch batch{std::span(numeric), n_rows};
    batch.categorical = {std::span(color), std::span(city)};
    boxwood::Workspace workspace = model.make_workspace();
    std::vector<double> margin(n_rows);
    model.predict_margin(batch, margin, workspace);

    // 3. Compare with the host. memcmp compares the bits of the doubles: the ESP32 must compute
    // exactly the same numbers as the PC, not merely close ones.
    size_t same = 0;
    for (size_t i = 0; i < n_rows; ++i) same += std::memcmp(&margin[i], &host_margin[i], sizeof(double)) == 0;
    Serial.printf("2. predicted %u observations\n3. %u of them exactly as on the host\n", static_cast<unsigned>(n_rows),
                  static_cast<unsigned>(same));

    // 4. Time one observation, as a device that predicts each new sensor reading.
    std::string_view one_color = color[0], one_city = city[0];
    boxwood::Batch one{std::span(numeric, 6), 1};
    one.categorical = {std::span(&one_color, 1), std::span(&one_city, 1)};
    double one_margin = 0;
    const uint32_t start = micros();
    for (int repeat = 0; repeat < 100; ++repeat) model.predict_margin(one, std::span(&one_margin, 1), workspace);
    Serial.printf("4. one observation: %u us\n", static_cast<unsigned>((micros() - start) / 100));

    Serial.println(same == n_rows ? "PASS" : "FAIL");
  } catch (const boxwood::Error& error) {  // a damaged model or a batch of the wrong shape
    Serial.printf("error: %s\nFAIL\n", error.what());
  }
}

void loop() { delay(1000); }
