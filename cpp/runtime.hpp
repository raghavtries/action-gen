// action runtime with spsc plan queues and pd tracking
#pragma once
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>

constexpr int kAct = 4;
constexpr int kMaxPlan = 16;
constexpr int kBuf = 256;
constexpr int kTicks = 5;

extern "C" {
struct Plan {
  int32_t source;
  int32_t seq;
  int32_t ref_seq;
  int32_t n;
  int64_t start;
  double obs_t;
  float a[kMaxPlan][kAct];
};

struct Stats {
  int64_t teacher_in, student_in, stale, rejected, truncated, clamped, holds;
  double max_jump;
};
}

template <typename T, size_t N>
class Spsc {
  static_assert((N & (N - 1)) == 0);
  std::array<T, N> buf_;
  alignas(64) std::atomic<size_t> head_{0};
  alignas(64) std::atomic<size_t> tail_{0};

 public:
  bool push(const T& v) {
    size_t h = head_.load(std::memory_order_relaxed);
    if (h - tail_.load(std::memory_order_acquire) == N) return false;
    buf_[h & (N - 1)] = v;
    head_.store(h + 1, std::memory_order_release);
    return true;
  }
  bool pop(T& v) {
    size_t t = tail_.load(std::memory_order_relaxed);
    if (t == head_.load(std::memory_order_acquire)) return false;
    v = buf_[t & (N - 1)];
    tail_.store(t + 1, std::memory_order_release);
    return true;
  }
};

class Runtime {
 public:
  Runtime(int committed, int max_spec, float max_corr, const double* kp, const double* kd);
  bool push(const Plan& p);
  int tick(const double* q, const double* dq, double* tau, double* target, double* obs_t);
  int committed(float* out, int n) const;
  int peek(float* out, int n) const;
  int64_t step() const { return step_; }
  int64_t remaining() const { return valid_end_ - step_; }
  int32_t seq() const { return seq_; }
  void reset(const double* q);
  Stats stats{};

 private:
  void drain();
  void apply_teacher(const Plan& p);
  void apply_student(const Plan& p);
  float* at(int64_t k) { return buf_[k % kBuf].data(); }
  const float* at(int64_t k) const { return buf_[k % kBuf].data(); }

  Spsc<Plan, 8> teacher_q_, student_q_;
  std::array<std::array<float, kAct>, kBuf> buf_{};
  std::array<double, kBuf> obs_t_{};
  int committed_, max_spec_;
  float max_corr_;
  double kp_[kAct], kd_[kAct], hold_[kAct]{};
  std::atomic<int64_t> step_{0}, valid_end_{0};
  int tick_ = 0, spec_used_ = 0;
  std::atomic<int32_t> seq_{-1};
  bool holding_ = false;
};
