cmake_minimum_required(VERSION 3.16)
project(driveaware_safety_gate CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wall -Wextra -Wpedantic -Werror)

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(autoware_planning_msgs REQUIRED)
find_package(diagnostic_msgs REQUIRED)
find_package(std_msgs REQUIRED)

# ROS-free core logic (unit-tested on its own)
add_library(safety_gate src/safety_gate.cpp)
target_include_directories(safety_gate PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)

add_executable(safety_gate_node src/safety_gate_node.cpp)
target_link_libraries(safety_gate_node safety_gate)
ament_target_dependencies(safety_gate_node rclcpp autoware_planning_msgs diagnostic_msgs std_msgs)

install(TARGETS safety_gate EXPORT export_safety_gate
  ARCHIVE DESTINATION lib LIBRARY DESTINATION lib RUNTIME DESTINATION bin)
install(TARGETS safety_gate_node DESTINATION lib/${PROJECT_NAME})
install(DIRECTORY include/ DESTINATION include)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_safety_gate test/test_safety_gate.cpp)
  target_link_libraries(test_safety_gate safety_gate)
endif()

ament_export_include_directories(include)
ament_export_targets(export_safety_gate)
ament_package()
