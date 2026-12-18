// A thread-safe first-in-first-out queue with a fixed capacity, for passing work between threads.
//
// A full queue makes push() wait. This is the back-pressure of the pipeline: a fast stage cannot
// run ahead of a slow one and fill the memory with frames. close() ends the queue: waiting threads
// wake up, further pushes fail, and pops return what is left, then std::nullopt.
#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <utility>

namespace edge_inspect {

template <typename T>
class BoundedQueue {
 public:
  explicit BoundedQueue(std::size_t capacity) : capacity_(capacity) {
    if (capacity == 0) {
      throw std::invalid_argument("BoundedQueue: capacity must be at least 1");
    }
  }

  // The mutex and condition variables cannot be moved, and threads hold references to the queue.
  BoundedQueue(const BoundedQueue&) = delete;
  BoundedQueue& operator=(const BoundedQueue&) = delete;
  BoundedQueue(BoundedQueue&&) = delete;
  BoundedQueue& operator=(BoundedQueue&&) = delete;
  ~BoundedQueue() = default;

  // Waits while the queue is full. Returns false (and drops the item) if the queue is closed.
  bool push(T item) {
    std::unique_lock<std::mutex> lock(mutex_);
    // wait() releases the mutex while sleeping and re-checks the condition after every wake-up,
    // so spurious wake-ups are harmless.
    not_full_.wait(lock, [this] { return closed_ || items_.size() < capacity_; });
    if (closed_) {
      return false;
    }
    items_.push_back(std::move(item));
    lock.unlock();  // the woken thread can take the mutex at once
    not_empty_.notify_one();
    return true;
  }

  // Waits for an item. std::nullopt once the queue is closed and empty.
  std::optional<T> pop() {
    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_.wait(lock, [this] { return closed_ || !items_.empty(); });
    return take(lock);
  }

  // Like pop(), but never waits: std::nullopt if the queue is empty right now.
  std::optional<T> try_pop() {
    std::unique_lock<std::mutex> lock(mutex_);
    return take(lock);
  }

  // No more pushes. Wakes every waiting thread. Calling it again does nothing.
  void close() {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      closed_ = true;
    }
    not_empty_.notify_all();
    not_full_.notify_all();
  }

  [[nodiscard]] std::size_t size() const {
    const std::lock_guard<std::mutex> lock(mutex_);
    return items_.size();
  }
  [[nodiscard]] std::size_t capacity() const noexcept { return capacity_; }

 private:
  std::optional<T> take(std::unique_lock<std::mutex>& lock) {
    if (items_.empty()) {
      return std::nullopt;
    }
    std::optional<T> item(std::move(items_.front()));
    items_.pop_front();
    lock.unlock();
    not_full_.notify_one();  // a producer may be waiting for this free slot
    return item;
  }

  const std::size_t capacity_;
  mutable std::mutex mutex_;  // mutable: size() is const but must lock
  std::condition_variable not_empty_;
  std::condition_variable not_full_;
  std::deque<T> items_;
  bool closed_ = false;
};

}  // namespace edge_inspect
