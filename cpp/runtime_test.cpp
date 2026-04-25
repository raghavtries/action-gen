// two producer threads one 100hz consumer check queues and deadlines
#include <chrono>
#include <cstdio>
#include <thread>

#include "runtime.hpp"

int main() {
  double kp[kAct] = {80, 150, 100, 40}, kd[kAct] = {4, 6, 5, 2}, q[kAct] = {}, dq[kAct] = {};
  Runtime rt(2, 6, 0.15f, kp, kd);
  rt.reset(q);
  std::atomic<bool> run{true};
  auto producer = [&](int source, int period_ms) {
    int seq = 0;
    while (run) {
      Plan p{};
      p.source = source;
      p.seq = seq++;
      p.ref_seq = source == 0 ? -1 : rt.seq();
      p.n = source == 0 ? kMaxPlan : 4;
      p.start = rt.step();
      for (int k = 0; k < p.n; ++k)
        for (int i = 0; i < kAct; ++i) p.a[k][i] = 0.01f * float(p.start + k);
      while (!rt.push(p) && run) std::this_thread::yield();
      std::this_thread::sleep_for(std::chrono::milliseconds(period_ms));
    }
  };
  std::thread teacher(producer, 0, 120), student(producer, 1, 50);
  auto t0 = std::chrono::steady_clock::now();
  int missed = 0, holds = 0;
  double tau[kAct], target[kAct], obs_t;
  for (int i = 0; i < 300; ++i) {
    auto due = t0 + std::chrono::microseconds(10000 * (i + 1));
    holds += rt.tick(q, dq, tau, target, &obs_t);
    if (std::chrono::steady_clock::now() > due) ++missed;
    std::this_thread::sleep_until(due);
  }
  run = false;
  teacher.join();
  student.join();
  std::printf("teacher %lld student %lld stale %lld rejected %lld holds %d missed %d jump %.3f\n",
              (long long)rt.stats.teacher_in, (long long)rt.stats.student_in, (long long)rt.stats.stale,
              (long long)rt.stats.rejected, holds, missed, rt.stats.max_jump);
  return 0;
}
