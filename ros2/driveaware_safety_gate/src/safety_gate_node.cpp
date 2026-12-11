// ROS 2 adapter for SafetyGate.
//
//   sub  ~/input/trajectory   autoware_planning_msgs/Trajectory  (policy plan)
//   sub  /diagnostics         diagnostic_msgs/DiagnosticArray    (failure monitor status)
//   pub  ~/output/trajectory  autoware_planning_msgs/Trajectory  (velocity-restricted plan)
//   pub  ~/output/mode        std_msgs/String  active mode, latched (10 Hz and on change)
//   pub  /diagnostics         status "driveaware: safety_gate" with the active mode (10 Hz)

#include <autoware_planning_msgs/msg/trajectory.hpp>
#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/string.hpp>

#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include "driveaware_safety_gate/safety_gate.hpp"

namespace driveaware_safety_gate
{

using autoware_planning_msgs::msg::Trajectory;
using diagnostic_msgs::msg::DiagnosticArray;
using diagnostic_msgs::msg::DiagnosticStatus;
using diagnostic_msgs::msg::KeyValue;

class SafetyGateNode : public rclcpp::Node
{
public:
  SafetyGateNode() : Node("driveaware_safety_gate")
  {
    GateParams p;
    p.caution_speed = declare_parameter("caution_speed", p.caution_speed);
    p.stop_decel = declare_parameter("stop_decel", p.stop_decel);
    p.release_hold_s = declare_parameter("release_hold_s", p.release_hold_s);
    p.stale_timeout_s = declare_parameter("stale_timeout_s", p.stale_timeout_s);
    monitor_name_ =
      declare_parameter<std::string>("monitor_status_name", "driveaware: e2e_failure_monitor");
    gate_ = std::make_unique<SafetyGate>(p);

    pub_traj_ = create_publisher<Trajectory>("~/output/trajectory", 1);
    pub_diag_ = create_publisher<DiagnosticArray>("/diagnostics", 10);
    // Dedicated, latched mode topic: /diagnostics is shared by several publishers, so a
    // reader that falls behind would see old statuses; here depth 1 always holds the newest.
    pub_mode_ = create_publisher<std_msgs::msg::String>(
      "~/output/mode", rclcpp::QoS(1).reliable().transient_local());
    sub_traj_ = create_subscription<Trajectory>(
      "~/input/trajectory", 1, [this](Trajectory::ConstSharedPtr msg) { on_trajectory(*msg); });
    sub_diag_ = create_subscription<DiagnosticArray>(
      "/diagnostics", 10, [this](DiagnosticArray::ConstSharedPtr msg) { on_diagnostics(*msg); });
    timer_ = create_wall_timer(std::chrono::milliseconds(100), [this]() { publish_status(); });
    RCLCPP_INFO(
      get_logger(), "caution %.1f m/s, stop decel %.1f m/s^2, hold %.1f s, stale %.1f s",
      p.caution_speed, p.stop_decel, p.release_hold_s, p.stale_timeout_s);
  }

private:
  double now_s() { return now().seconds(); }

  void on_diagnostics(const DiagnosticArray & msg)
  {
    for (const auto & st : msg.status) {
      if (st.name == monitor_name_) {
        const auto level = st.level >= DiagnosticStatus::ERROR ? MonitorLevel::ERROR
                           : st.level == DiagnosticStatus::WARN ? MonitorLevel::WARN
                                                                : MonitorLevel::OK;
        gate_->on_monitor(level, now_s());
      }
    }
  }

  void on_trajectory(const Trajectory & in)
  {
    step_mode();
    Trajectory out = in;
    std::vector<double> v, t;
    v.reserve(in.points.size());
    t.reserve(in.points.size());
    for (const auto & pt : in.points) {
      v.push_back(pt.longitudinal_velocity_mps);
      t.push_back(rclcpp::Duration(pt.time_from_start).seconds());
    }
    gate_->apply(v, t);
    const std::vector<double> a = accelerations(v, t);
    for (std::size_t k = 0; k < out.points.size(); ++k) {
      out.points[k].longitudinal_velocity_mps = static_cast<float>(v[k]);
      out.points[k].acceleration_mps2 = static_cast<float>(a[k]);
    }
    pub_traj_->publish(out);
  }

  Mode step_mode()
  {
    const Mode before = gate_->mode();
    const Mode mode = gate_->update(now_s());
    if (mode != before) {
      RCLCPP_WARN(
        get_logger(), "mode %s -> %s%s", to_string(before).c_str(), to_string(mode).c_str(),
        gate_->stale(now_s()) ? " (monitor silent)" : "");
      publish_mode(mode);
    }
    return mode;
  }

  void publish_mode(Mode mode)
  {
    std_msgs::msg::String msg;
    msg.data = to_string(mode);
    pub_mode_->publish(msg);
  }

  void publish_status()
  {
    const Mode mode = step_mode();
    publish_mode(mode);
    DiagnosticStatus st;
    st.name = "driveaware: safety_gate";
    st.hardware_id = "driveaware_e2e_policy";
    st.level = mode == Mode::NOMINAL   ? DiagnosticStatus::OK
               : mode == Mode::CAUTION ? DiagnosticStatus::WARN
                                       : DiagnosticStatus::ERROR;
    st.message = to_string(mode);
    KeyValue stale;
    stale.key = "monitor_stale";
    stale.value = gate_->stale(now_s()) ? "true" : "false";
    st.values.push_back(stale);
    DiagnosticArray arr;
    arr.header.stamp = now();
    arr.status.push_back(st);
    pub_diag_->publish(arr);
  }

  std::unique_ptr<SafetyGate> gate_;
  std::string monitor_name_;
  rclcpp::Publisher<Trajectory>::SharedPtr pub_traj_;
  rclcpp::Publisher<DiagnosticArray>::SharedPtr pub_diag_;
  rclcpp::Publisher<std_msgs::msg::String>::SharedPtr pub_mode_;
  rclcpp::Subscription<Trajectory>::SharedPtr sub_traj_;
  rclcpp::Subscription<DiagnosticArray>::SharedPtr sub_diag_;
  rclcpp::TimerBase::SharedPtr timer_;
};

}  // namespace driveaware_safety_gate

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<driveaware_safety_gate::SafetyGateNode>());
  rclcpp::shutdown();
  return 0;
}
