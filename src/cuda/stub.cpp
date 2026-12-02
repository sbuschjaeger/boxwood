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
int32_t* host_hashes(size_t) { no_cuda(); }
void accumulate(const DeviceModel&, const Chunk&, const double*, double*) { no_cuda(); }
void leaf_index(const DeviceModel&, const Chunk&, uint8_t*) { no_cuda(); }

DeviceFit::DeviceFit(Task, uint32_t, uint32_t, const uint32_t*, size_t, const uint8_t*, const double*, const double*,
                     size_t, const uint8_t*, const double*, const double*) {
  no_cuda();
}
DeviceFit::~DeviceFit() = default;
double DeviceFit::newton_start(const double*, const double*, double, bool, double, double) { no_cuda(); }
double DeviceFit::newton_sweep(double*) { no_cuda(); }
double DeviceFit::pass(const double*, double*, double*) { no_cuda(); }
double DeviceFit::holdout_loss_sum(const double*) { no_cuda(); }

}  // namespace cuda
}  // namespace boxwood
