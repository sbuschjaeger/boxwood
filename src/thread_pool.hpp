#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace boxwood {

/// Worker threads that live between calls, so a call on several threads starts
/// no thread and allocates nothing.
class ThreadPool {
 public:
  /// A task: runs part `part` of a call; ctx is the call's context. Must not throw.
  using Task = void (*)(void* ctx, unsigned part);

  /// Starts `n_workers` threads.
  explicit ThreadPool(unsigned n_workers);
  /// Stops and joins the workers.
  ~ThreadPool();
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  /// Runs task(ctx, part) for part = 0 .. n_parts - 1, n_parts at most the
  /// number of workers + 1: part 0 on the calling thread, the others on the
  /// workers, and returns when all parts are done. If another call is running
  /// on this pool, runs all parts on the calling thread, one after the other.
  void run(unsigned n_parts, Task task, void* ctx);

 private:
  /// The loop of worker `id` (1 .. n_workers): waits for a call and runs its
  /// part `id`, if the call has one.
  void work(unsigned id);

  std::mutex busy_;  // held by the running call
  std::mutex m_;     // guards the call state below
  std::condition_variable start_;
  std::condition_variable done_;
  uint64_t call_ = 0;  // counts the calls, so a worker sees a new one
  unsigned n_parts_ = 0;
  unsigned remaining_ = 0;  // parts of the workers not yet done
  Task task_ = nullptr;
  void* ctx_ = nullptr;
  bool stop_ = false;
  std::vector<std::jthread> workers_;  // last: destroyed (joined) first
};

}  // namespace boxwood
