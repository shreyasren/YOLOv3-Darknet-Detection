#pragma once

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <yolo_classification/msg/yolo_object_array.hpp>
#include <yolo_classification/msg/yolo_object.hpp>

#include <darknet_ros/darknet.h>

#include "DarknetConfig.hpp"
#include "RuntimeLog.hpp"

namespace yolo_classification
{

  class YoloClassification : public rclcpp::Node
  {
    public:
      YoloClassification(const std::string& node_name);
      ~YoloClassification();

    private:
      void recvImage(const sensor_msgs::msg::Image::ConstSharedPtr& msg);
      void runDarknet(const cv::Mat& raw_img, std::vector<yolo_classification::msg::YoloObject>& darknet_bboxes);

      rclcpp::Subscription<sensor_msgs::msg::Image>::SharedPtr sub_image_;
      rclcpp::Publisher<yolo_classification::msg::YoloObjectArray>::SharedPtr pub_detections_;

      // Reconfigurable parameters
      ece6460_param_utils::ParamServer srv_{*this};
      DarknetConfig cfg_;

      std::string darknet_cfg_file_;
      std::string darknet_weights_file_;
      network* net_;
      int skip_;

      bool parallel_;
      RuntimeLog runtime_log_;

      // Convert an 8-bit BGR image to the RGB format of Darknet, with separate color planes from 0.0 to 1.0
      static inline image mat_to_image(const cv::Mat& m) {
        image im = make_image(m.cols, m.rows, 3);
        for (int i = 0; i < m.rows; ++i) {
          const cv::Vec3b* row = m.ptr<cv::Vec3b>(i);
          for (int j = 0; j < m.cols; ++j) {
            for (int k = 0; k < 3; ++k) {
              im.data[k * m.cols * m.rows + i * m.cols + j] = row[j][2 - k] / 255.0f;
            }
          }
        }
        return im;
      }
  };
}
