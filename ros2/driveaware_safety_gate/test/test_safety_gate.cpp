#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "driveaware_safety_gate/safety_gate.hpp"

using driveaware_safety_gate::GateParams;
using driveaware_safety_gate::Mode;
using driveaware_safety_gate::MonitorLevel;
using driveaware_safety_gate::SafetyGate;

namespace
{
GateParams params()
{
  GateParams p;
  p.caution_speed = 3.0;
  p.stop_decel = 2.0;
  p.release_hold_s = 1.0;
  p.stale_timeout_s = 0.5;
  return p;
}

// Monitor publishes `level` at 10 Hz over [t0, t1); the gate is updated after each message.
Mode feed(SafetyGate & g, MonitorLevel level, double t0, double t1)
{
  Mode m = g.mode();
  for (int i = 0; t0 + 0.1 * i < t1 - 1e-9; ++i) {
    const double t = t0 + 0.1 * i;
    g.on_monitor(level, t);
    m = g.update(t);
  }
  return m;
}

std::vector<double> times() { return {0.0, 0.2, 0.4, 0.6, 0.8, 1.0}; }
}  // namespace

TEST(SafetyGate, StartsInStopUntilMonitorIsHeard)
{
  SafetyGate g(params());
  EXPECT_EQ(g.update(0.0), Mode::STOP);
  EXPECT_TRUE(g.stale(0.0));
}

TEST(SafetyGate, ReleasesFromInitialStopAfterHold)
{
  SafetyGate g(params());
  EXPECT_EQ(feed(g, MonitorLevel::OK, 0.0, 0.95), Mode::STOP);  // t = 0.9: hold not reached
  EXPECT_EQ(feed(g, MonitorLevel::OK, 1.0, 1.05), Mode::NOMINAL);
}

TEST(SafetyGate, EscalatesImmediately)
{
  SafetyGate g(params());
  ASSERT_EQ(feed(g, MonitorLevel::OK, 0.0, 1.25), Mode::NOMINAL);
  EXPECT_EQ(feed(g, MonitorLevel::WARN, 1.3, 1.35), Mode::CAUTION);
  EXPECT_EQ(feed(g, MonitorLevel::ERROR, 1.4, 1.45), Mode::STOP);
}

TEST(SafetyGate, DeescalationRestartsOnInterruption)
{
  SafetyGate g(params());
  ASSERT_EQ(feed(g, MonitorLevel::WARN, 0.0, 1.05), Mode::CAUTION);
  EXPECT_EQ(feed(g, MonitorLevel::OK, 1.1, 1.55), Mode::CAUTION);
  EXPECT_EQ(feed(g, MonitorLevel::WARN, 1.6, 1.65), Mode::CAUTION);  // restarts the hold
  EXPECT_EQ(feed(g, MonitorLevel::OK, 1.7, 2.55), Mode::CAUTION);    // 0.8 s of OK
  EXPECT_EQ(feed(g, MonitorLevel::OK, 2.6, 2.85), Mode::NOMINAL);    // >= 1.0 s of OK
}

TEST(SafetyGate, SilentMonitorForcesStop)
{
  SafetyGate g(params());
  ASSERT_EQ(feed(g, MonitorLevel::OK, 0.0, 1.25), Mode::NOMINAL);  // last message at 1.2
  EXPECT_EQ(g.update(1.6), Mode::NOMINAL);                          // 0.4 s silence
  EXPECT_EQ(g.update(1.8), Mode::STOP);                             // 0.6 s silence
  EXPECT_TRUE(g.stale(1.8));
}

TEST(SafetyGate, NominalLeavesProfileUnchanged)
{
  SafetyGate g(params());
  ASSERT_EQ(feed(g, MonitorLevel::OK, 0.0, 1.05), Mode::NOMINAL);
  std::vector<double> v{8, 8, 8, 8, 8, 8};
  g.apply(v, times());
  EXPECT_EQ(v, std::vector<double>(6, 8.0));
}

TEST(SafetyGate, CautionCapsSpeed)
{
  SafetyGate g(params());
  ASSERT_EQ(feed(g, MonitorLevel::WARN, 0.0, 1.05), Mode::CAUTION);
  std::vector<double> v{8, 8, 2, 8, 8, 8};
  g.apply(v, times());
  EXPECT_EQ(v, (std::vector<double>{3, 3, 2, 3, 3, 3}));
}

TEST(SafetyGate, StopDeceleratesToStandstill)
{
  SafetyGate g(params());
  ASSERT_EQ(g.update(0.0), Mode::STOP);
  std::vector<double> v{1.0, 8, 8, 8, 8, 8};
  g.apply(v, times());  // v0 = 1.0, decel 2.0 m/s^2
  const std::vector<double> expected{1.0, 0.6, 0.2, 0.0, 0.0, 0.0};
  for (std::size_t k = 0; k < v.size(); ++k) {
    EXPECT_NEAR(v[k], expected[k], 1e-9) << "point " << k;
  }
}

TEST(SafetyGate, AccelerationsMatchStopProfile)
{
  SafetyGate g(params());
  ASSERT_EQ(g.update(0.0), Mode::STOP);
  std::vector<double> v{1.0, 8, 8, 8, 8, 8};
  g.apply(v, times());
  const auto a = driveaware_safety_gate::accelerations(v, times());
  const std::vector<double> expected{-2.0, -2.0, -1.0, 0.0, 0.0, 0.0};
  ASSERT_EQ(a.size(), expected.size());
  for (std::size_t k = 0; k < a.size(); ++k) {
    EXPECT_NEAR(a[k], expected[k], 1e-9) << "point " << k;
  }
}

TEST(SafetyGate, AccelerationsEdgeCases)
{
  using driveaware_safety_gate::accelerations;
  EXPECT_TRUE(accelerations({}, {}).empty());
  EXPECT_EQ(accelerations({2.0}, {0.0}), (std::vector<double>{0.0}));
  EXPECT_EQ(accelerations({1.0, 3.0}, {0.0, 0.0}), (std::vector<double>{0.0, 0.0}));
  EXPECT_EQ(accelerations({1.0, 2.0, 2.5}, {0.0, 0.5, 1.0}), (std::vector<double>{2.0, 1.0, 1.0}));
  EXPECT_THROW(accelerations({1.0}, {0.0, 1.0}), std::invalid_argument);
}

TEST(SafetyGate, RejectsBadInput)
{
  GateParams bad = params();
  bad.stop_decel = 0.0;
  EXPECT_THROW(SafetyGate{bad}, std::invalid_argument);
  SafetyGate g(params());
  std::vector<double> v{1.0, 2.0};
  EXPECT_THROW(g.apply(v, {0.0}), std::invalid_argument);
}
