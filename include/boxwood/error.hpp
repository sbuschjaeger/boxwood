#pragma once

#include <stdexcept>
#include <string>

namespace boxwood {

/// The only error type the library throws.
class Error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

}  // namespace boxwood

/// The only way to report an error. Evaluates the condition and does nothing if it is true,
/// else throws an error. It builds msg only if condition is false, which makes error
/// reporting, e.g. inside the JSON parser much faster.
/// Only to be used at the API boundary (import, from_bytes, input shapes)
/// kernels and hot loops never check and never throw.
/// `msg` must convert to std::string.
#define BW_CHECK(cond, msg) ((cond) ? void() : throw ::boxwood::Error(msg))
