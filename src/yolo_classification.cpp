#include <rclcpp/rclcpp.hpp>
#include "YoloClassification.hpp"

int main(int argc, char** argv)
{
  rclcpp::init(argc, argv);

  auto node = std::make_shared<yolo_classification::YoloClassification>("yolo_classification");

  rclcpp::spin(node);
  rclcpp::shutdown();

  return 0;
}
