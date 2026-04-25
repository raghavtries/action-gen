// splice teacher and student plans then interpolate and pd at 100hz
#include "runtime.hpp"

#include <algorithm>
#include <cmath>

Runtime::Runtime(int committed, int max_spec, float max_corr, const double* kp, const double* kd)
    : committed_(committed), max_spec_(max_spec), max_corr_(max_corr) {
  for (int i = 0; i < kAct; ++i) kp_[i] = kp[i], kd_[i] = kd[i];
}

void Runtime::reset(const double* q) {
  Plan p;
  while (teacher_q_.pop(p)) {}
  while (student_q_.pop(p)) {}
  step_ = valid_end_ = 0;
  tick_ = spec_used_ = 0;
  seq_ = -1;
  holding_ = true;
  for (int i = 0; i < kAct; ++i) hold_[i] = q[i];
  stats = Stats{};
}

bool Runtime::push(const Plan& p) { return p.source == 0 ? teacher_q_.push(p) : student_q_.push(p); }

void Runtime::apply_teacher(const Plan& p) {
  int64_t from = std::max(p.start, step_ + (valid_end_ > step_ ? committed_ : 0));
  int64_t end = p.start + p.n;
  if (end <= from) {
    ++stats.stale;
    return;
  }
  if (from < valid_end_) {
    double j = 0;
    for (int i = 0; i < kAct; ++i) j = std::max(j, double(std::fabs(p.a[from - p.start][i] - at(from)[i])));
    stats.max_jump = std::max(stats.max_jump, j);
  }
  for (int64_t k = from; k < end; ++k) {
    std::copy(p.a[k - p.start], p.a[k - p.start] + kAct, at(k));
    obs_t_[k % kBuf] = p.obs_t;
  }
  valid_end_ = end;
  seq_ = p.seq;
  spec_used_ = 0;
  holding_ = false;
  ++stats.teacher_in;
}

void Runtime::apply_student(const Plan& p) {
  bool standalone = p.ref_seq < 0;
  if (!standalone && p.ref_seq != seq_) {
    ++stats.rejected;
    return;
  }
  int64_t from = std::max(p.start, step_ + committed_);
  int64_t end = p.start + p.n;
  if (!standalone) end = std::min(end, from + int64_t(max_spec_ - spec_used_));
  if (end < p.start + p.n) ++stats.truncated;
  if (end <= from) {
    ++stats.stale;
    return;
  }
  for (int64_t k = from; k < end; ++k) {
    for (int i = 0; i < kAct; ++i) {
      float v = p.a[k - p.start][i];
      if (!standalone && k < valid_end_) {
        float c = std::clamp(v - at(k)[i], -max_corr_, max_corr_);
        if (c != v - at(k)[i]) ++stats.clamped;
        v = at(k)[i] + c;
      }
      at(k)[i] = v;
    }
    obs_t_[k % kBuf] = p.obs_t;
  }
  spec_used_ += int(end - from);
  valid_end_ = std::max(valid_end_.load(), end);
  holding_ = false;
  ++stats.student_in;
}

void Runtime::drain() {
  Plan p;
  while (teacher_q_.pop(p)) apply_teacher(p);
  while (student_q_.pop(p)) apply_student(p);
}

int Runtime::tick(const double* q, const double* dq, double* tau, double* target, double* obs_t) {
  drain();
  bool ok = step_ + 1 < valid_end_;
  if (!ok && !holding_) {
    for (int i = 0; i < kAct; ++i) hold_[i] = step_ < valid_end_ ? at(step_)[i] : q[i];
    holding_ = true;
    ++stats.holds;
  }
  double s = double(tick_) / kTicks;
  for (int i = 0; i < kAct; ++i) {
    target[i] = ok ? (1 - s) * at(step_)[i] + s * at(step_ + 1)[i] : hold_[i];
    tau[i] = kp_[i] * (target[i] - q[i]) - kd_[i] * dq[i];
  }
  *obs_t = ok ? obs_t_[step_ % kBuf] : -1;
  if (++tick_ == kTicks) {
    tick_ = 0;
    ++step_;
  }
  return ok ? 0 : 1;
}

int Runtime::committed(float* out, int n) const {
  int c = int(std::clamp<int64_t>(valid_end_ - step_, 0, std::min(n, committed_)));
  for (int k = 0; k < c; ++k) std::copy(at(step_ + k), at(step_ + k) + kAct, out + k * kAct);
  return c;
}

int Runtime::peek(float* out, int n) const {
  int c = int(std::clamp<int64_t>(valid_end_ - step_, 0, n));
  for (int k = 0; k < c; ++k) std::copy(at(step_ + k), at(step_ + k) + kAct, out + k * kAct);
  return c;
}

extern "C" {
Runtime* rt_create(int committed, int max_spec, float max_corr, const double* kp, const double* kd) {
  return new Runtime(committed, max_spec, max_corr, kp, kd);
}
void rt_free(Runtime* r) { delete r; }
void rt_reset(Runtime* r, const double* q) { r->reset(q); }
int rt_push(Runtime* r, const Plan* p) { return r->push(*p); }
int rt_tick(Runtime* r, const double* q, const double* dq, double* tau, double* target, double* obs_t) {
  return r->tick(q, dq, tau, target, obs_t);
}
int rt_committed(Runtime* r, float* out, int n) { return r->committed(out, n); }
int rt_peek(Runtime* r, float* out, int n) { return r->peek(out, n); }
int64_t rt_step(Runtime* r) { return r->step(); }
int64_t rt_remaining(Runtime* r) { return r->remaining(); }
int32_t rt_seq(Runtime* r) { return r->seq(); }
void rt_stats(Runtime* r, Stats* s) { *s = r->stats; }
}
