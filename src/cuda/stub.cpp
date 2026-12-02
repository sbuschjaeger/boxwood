// The CUDA backend of a build without CUDA (BOXWOOD_CUDA=OFF): no device, and
// nothing that needs one can be reached (set_backend("cuda") fails first).

#include "boxwood/error.hpp"
#include "cuda/device.hpp"

namespace boxwood {
namespace cuda {

namespace {
[[noreturn]] void no_cuda() { throw Error("boxwood was built without CUDA (BOXWOOD_CUDA=OFF)"); }
}  // namespace

class DeviceModel {};
struct DeviceFit::Impl {};

bool available() { return false; }
std::shared_ptr<const DeviceModel> upload_model(const OteView&) { no_cuda(); }
uint8_t* host_codes(size_t) { no_cuda(); }
void accumulate(const DeviceModel&, const uint8_t*, size_t, const double*, double*) { no_cuda(); }
void leaf_index(const DeviceModel&, const uint8_t*, size_t, uint8_t*) { no_cuda(); }

DeviceFit::DeviceFit(Task, uint32_t, uint32_t, const uint32_t*, size_t, const uint8_t*, const double*, const double*,
                     size_t, const uint8_t*, const double*, const double*) {
  no_cuda();
}
DeviceFit::~DeviceFit() = default;
void DeviceFit::start(const double*) { no_cuda(); }
double DeviceFit::trial_loss(uint32_t, const double*, double) { no_cuda(); }
void DeviceFit::accept(uint32_t, const double*, double) { no_cuda(); }
void DeviceFit::block_sums(uint32_t, double*, double*) { no_cuda(); }
double DeviceFit::pass(const double*, double*, double*) { no_cuda(); }
double DeviceFit::holdout_loss_sum(const double*) { no_cuda(); }

}  // namespace cuda
}  // namespace boxwood
