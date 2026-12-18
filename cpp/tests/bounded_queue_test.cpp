// BoundedQueue: order, capacity (back-pressure), closing, and many threads at once.
#include "edge_inspect/bounded_queue.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <optional>
#include <stdexcept>
#include <thread>
#include <vector>

namespace edge_inspect {
namespace {

using namespace std::chrono_literals;

TEST(BoundedQueue, FirstInFirstOut) {
  BoundedQueue<int> queue(3);
  EXPECT_TRUE(queue.push(1));
  EXPECT_TRUE(queue.push(2));
  EXPECT_TRUE(queue.push(3));
  EXPECT_EQ(queue.size(), 3U);
  EXPECT_EQ(queue.pop(), 1);
  EXPECT_EQ(queue.try_pop(), 2);
  EXPECT_EQ(queue.pop(), 3);
  EXPECT_EQ(queue.try_pop(), std::nullopt);  // empty: does not wait
}

TEST(BoundedQueue, RejectsZeroCapacity) {
  EXPECT_THROW(BoundedQueue<int>(0), std::invalid_argument);
}

TEST(BoundedQueue, PushWaitsWhileFull) {
  BoundedQueue<int> queue(1);
  ASSERT_TRUE(queue.push(1));
  std::atomic<bool> pushed{false};
  std::thread producer([&] {
    queue.push(2);  // must wait: the queue is full
    pushed = true;
  });
  std::this_thread::sleep_for(50ms);
  EXPECT_FALSE(pushed);       // still waiting
  EXPECT_EQ(queue.pop(), 1);  // frees the slot
  producer.join();
  EXPECT_TRUE(pushed);
  EXPECT_EQ(queue.pop(), 2);
}

TEST(BoundedQueue, CloseWakesWaitingPop) {
  BoundedQueue<int> queue(2);
  std::optional<int> result = 0;
  std::thread consumer([&] { result = queue.pop(); });  // waits: the queue is empty
  std::this_thread::sleep_for(20ms);
  queue.close();
  consumer.join();
  EXPECT_EQ(result, std::nullopt);
}

TEST(BoundedQueue, CloseWakesWaitingPushAndRejectsIt) {
  BoundedQueue<int> queue(1);
  ASSERT_TRUE(queue.push(1));
  std::atomic<int> result{-1};
  std::thread producer([&] { result = queue.push(2) ? 1 : 0; });
  std::this_thread::sleep_for(20ms);
  queue.close();
  producer.join();
  EXPECT_EQ(result, 0);
}

TEST(BoundedQueue, ClosedQueueDrainsThenEnds) {
  BoundedQueue<int> queue(4);
  queue.push(1);
  queue.push(2);
  queue.close();
  queue.close();  // a second call does nothing
  EXPECT_FALSE(queue.push(3));
  EXPECT_EQ(queue.pop(), 1);
  EXPECT_EQ(queue.pop(), 2);
  EXPECT_EQ(queue.pop(), std::nullopt);
}

TEST(BoundedQueue, ManyProducersAndConsumers) {
  constexpr int kProducers = 4;
  constexpr int kPerProducer = 2000;
  BoundedQueue<int> queue(8);
  std::atomic<long long> sum{0};
  std::atomic<int> count{0};

  std::vector<std::thread> consumers;
  for (int c = 0; c < 3; ++c) {
    consumers.emplace_back([&] {
      while (const std::optional<int> v = queue.pop()) {
        sum += *v;
        ++count;
      }
    });
  }
  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&queue, p] {
      for (int i = 1; i <= kPerProducer; ++i) {
        queue.push(p * kPerProducer + i);
      }
    });
  }
  for (std::thread& t : producers) {
    t.join();
  }
  queue.close();  // consumers finish what is left, then stop
  for (std::thread& t : consumers) {
    t.join();
  }
  const long long n = static_cast<long long>(kProducers) * kPerProducer;
  EXPECT_EQ(count, n);
  EXPECT_EQ(sum, n * (n + 1) / 2);  // every value 1..n exactly once
}

}  // namespace
}  // namespace edge_inspect
