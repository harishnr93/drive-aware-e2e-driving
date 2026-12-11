// Safety gate: turns the failure monitor's diagnostic level into a trajectory restriction.
//
//   monitor level      requested mode   effect on the trajectory's velocity profile
//   OK                 NOMINAL          unchanged
//   WARN               CAUTION          capped at caution_speed
//   ERROR              STOP             decelerate to standstill at stop_decel
//   no message / late  STOP             fail-safe: a silent monitor is treated as an error
//
// Escalation is immediate. De-escalation happens only after the lower request has held for
// release_hold_s without interruption (hysteresis against alarm flicker).
// Pure C++ (no ROS) so that the logic is unit-tested in isolation.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace driveaware_safety_gate
{

enum class MonitorLevel : std::uint8_t { OK = 0, WARN = 1, ERROR = 2 };
enum class Mode : std::uint8_t { NOMINAL = 0, CAUTION = 1, STOP = 2 };

std::string to_string(Mode mode);

// Acceleration of a velocity profile, point by point: forward difference to the next point,
// the last point repeats the one before. Autoware's longitudinal controller uses it as
// feedforward, so it must match the (restricted) velocities. Zero where time does not advance.
std::vector<double> accelerations(
  const std::vector<double> & velocities_mps, const std::vector<double> & t_from_start_s);

struct GateParams
{
  double caution_speed = 3.0;    // m/s, speed cap while CAUTION
  double stop_decel = 2.5;       // m/s^2, deceleration of the STOP profile
  double release_hold_s = 1.0;   // s, a lower request must hold this long before de-escalating
  double stale_timeout_s = 0.5;  // s, monitor silence that triggers the fail-safe STOP
};

class SafetyGate
{
public:
  explicit SafetyGate(GateParams params = GateParams{});

  // A monitor status arrived at time now_s (seconds, any monotonic clock).
  void on_monitor(MonitorLevel level, double now_s);

  // Evaluate staleness and hysteresis at time now_s; returns the active mode.
  Mode update(double now_s);

  Mode mode() const { return mode_; }
  bool stale(double now_s) const;
  const GateParams & params() const { return params_; }

  // Restrict a velocity profile in place. t_from_start_s[k] is the time of point k;
  // velocities_mps[0] is the current speed. Positions are never changed.
  void apply(std::vector<double> & velocities_mps, const std::vector<double> & t_from_start_s) const;

private:
  Mode requested(double now_s) const;

  GateParams params_;
  Mode mode_ = Mode::STOP;  // fail-safe until the monitor has been heard from
  std::optional<double> last_msg_s_;
  MonitorLevel last_level_ = MonitorLevel::ERROR;
  std::optional<double> lower_since_s_;
};

}  // namespace driveaware_safety_gate
