#include "driveaware_safety_gate/safety_gate.hpp"

#include <algorithm>
#include <stdexcept>

namespace driveaware_safety_gate
{

std::string to_string(Mode mode)
{
  switch (mode) {
    case Mode::NOMINAL:
      return "NOMINAL";
    case Mode::CAUTION:
      return "CAUTION";
    case Mode::STOP:
      return "STOP";
  }
  return "UNKNOWN";
}

SafetyGate::SafetyGate(GateParams params) : params_(params)
{
  if (params_.caution_speed < 0.0 || params_.stop_decel <= 0.0 || params_.release_hold_s < 0.0 ||
      params_.stale_timeout_s <= 0.0) {
    throw std::invalid_argument("invalid safety gate parameters");
  }
}

void SafetyGate::on_monitor(MonitorLevel level, double now_s)
{
  last_level_ = level;
  last_msg_s_ = now_s;
}

bool SafetyGate::stale(double now_s) const
{
  return !last_msg_s_ || (now_s - *last_msg_s_) > params_.stale_timeout_s;
}

Mode SafetyGate::requested(double now_s) const
{
  if (stale(now_s)) {
    return Mode::STOP;
  }
  switch (last_level_) {
    case MonitorLevel::OK:
      return Mode::NOMINAL;
    case MonitorLevel::WARN:
      return Mode::CAUTION;
    case MonitorLevel::ERROR:
    default:
      return Mode::STOP;
  }
}

Mode SafetyGate::update(double now_s)
{
  const Mode req = requested(now_s);
  if (req >= mode_) {  // escalate (or stay) immediately
    mode_ = req;
    lower_since_s_.reset();
    return mode_;
  }
  if (!lower_since_s_) {
    lower_since_s_ = now_s;
  }
  if (now_s - *lower_since_s_ >= params_.release_hold_s) {
    mode_ = req;
    lower_since_s_.reset();
  }
  return mode_;
}

std::vector<double> accelerations(
  const std::vector<double> & velocities_mps, const std::vector<double> & t_from_start_s)
{
  if (velocities_mps.size() != t_from_start_s.size()) {
    throw std::invalid_argument("velocity and time vectors differ in length");
  }
  const std::size_t n = velocities_mps.size();
  std::vector<double> acc(n, 0.0);
  for (std::size_t k = 0; k + 1 < n; ++k) {
    const double dt = t_from_start_s[k + 1] - t_from_start_s[k];
    acc[k] = dt > 1e-6 ? (velocities_mps[k + 1] - velocities_mps[k]) / dt : 0.0;
  }
  if (n >= 2) {
    acc[n - 1] = acc[n - 2];
  }
  return acc;
}

void SafetyGate::apply(
  std::vector<double> & velocities_mps, const std::vector<double> & t_from_start_s) const
{
  if (velocities_mps.size() != t_from_start_s.size()) {
    throw std::invalid_argument("velocity and time vectors differ in length");
  }
  if (velocities_mps.empty() || mode_ == Mode::NOMINAL) {
    return;
  }
  const double v0 = std::max(0.0, velocities_mps.front());
  for (std::size_t k = 0; k < velocities_mps.size(); ++k) {
    double cap = params_.caution_speed;
    if (mode_ == Mode::STOP) {
      cap = std::max(0.0, v0 - params_.stop_decel * t_from_start_s[k]);
    }
    velocities_mps[k] = std::min(velocities_mps[k], cap);
  }
}

}  // namespace driveaware_safety_gate
