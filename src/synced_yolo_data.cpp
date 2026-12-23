// ROS and node class header file
#include <rclcpp/rclcpp.hpp>
#include "SyncedYoloData.hpp"

int main(int argc, char** argv)
{
  // Initialize ROS2
  rclcpp::init(argc, argv);

  // Instantiate node class
  auto node = std::make_shared<yolo_classification::SyncedYoloData>("synced_yolo_data");

  // Spin and process callbacks
  rclcpp::spin(node);
  rclcpp::shutdown();

  return 0;
}
