#include "thread_pool.hpp"

namespace boxwood {

ThreadPool::ThreadPool(unsigned n_workers) {
  workers_.reserve(n_workers);
  for (unsigned id = 1; id <= n_workers; ++id) workers_.emplace_back([this, id] { work(id); });
}

ThreadPool::~ThreadPool() {
  {
    const std::lock_guard<std::mutex> lock(m_);
    stop_ = true;
  }
  start_.notify_all();
}

void ThreadPool::run(unsigned n_parts, Task task, void* ctx) {
  std::unique_lock<std::mutex> busy(busy_, std::try_to_lock);
  if (!busy.owns_lock()) {
    for (unsigned part = 0; part < n_parts; ++part) task(ctx, part);
    return;
  }
  {
    const std::lock_guard<std::mutex> lock(m_);
    task_ = task;
    ctx_ = ctx;
    n_parts_ = n_parts;
    remaining_ = n_parts - 1;
    ++call_;
  }
  start_.notify_all();
  task(ctx, 0);
  std::unique_lock<std::mutex> lock(m_);
  done_.wait(lock, [this] { return remaining_ == 0; });
}

void ThreadPool::work(unsigned id) {
  uint64_t seen = 0;
  std::unique_lock<std::mutex> lock(m_);
  while (true) {
    start_.wait(lock, [&] { return stop_ || call_ != seen; });
    if (stop_) return;
    seen = call_;
    if (id >= n_parts_) continue;
    const Task task = task_;
    void* ctx = ctx_;
    lock.unlock();
    task(ctx, id);
    lock.lock();
    if (--remaining_ == 0) done_.notify_one();
  }
}

}  // namespace boxwood
