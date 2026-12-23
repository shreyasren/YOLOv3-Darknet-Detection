#pragma once

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <yolo_classification/msg/yolo_object_array.hpp>

// ROS2 message filters
#include <message_filters/subscriber.hpp>
#include <message_filters/synchronizer.hpp>
#include <message_filters/sync_policies/exact_time.hpp>

#include "RuntimeLog.hpp"

namespace yolo_classification
{

  typedef message_filters::sync_policies::ExactTime<sensor_msgs::msg::Image, yolo_classification::msg::YoloObjectArray> YoloSyncPolicy;

  class SyncedYoloData : public rclcpp::Node
  {
    public:
      SyncedYoloData(const std::string& node_name);

    private:

      void recvSyncedData(const sensor_msgs::msg::Image::ConstSharedPtr& img_msg, const yolo_classification::msg::YoloObjectArray::ConstSharedPtr& object_msg);

      std::shared_ptr<message_filters::Subscriber<sensor_msgs::msg::Image> > sub_img_;
      std::shared_ptr<message_filters::Subscriber<yolo_classification::msg::YoloObjectArray> > sub_objects_;
      std::shared_ptr<message_filters::Synchronizer<YoloSyncPolicy> > sync_yolo_data_;
      rclcpp::Publisher<sensor_msgs::msg::Image>::SharedPtr pub_output_image_;

      bool parallel_;
      RuntimeLog runtime_log_;
  };
}
