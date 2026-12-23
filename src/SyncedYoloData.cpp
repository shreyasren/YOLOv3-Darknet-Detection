#include "SyncedYoloData.hpp"
#include <opencv2/opencv.hpp>
#include <cv_bridge/cv_bridge.hpp>
#include <tbb/parallel_for_each.h>
#include <tbb/task_arena.h>
#include <algorithm>
#include <atomic>
#include <chrono>

using namespace cv;

namespace yolo_classification
{

  SyncedYoloData::SyncedYoloData(const std::string& node_name) : rclcpp::Node(node_name)
  {
    // Set to false to measure the runtime of the serial implementation
    parallel_ = declare_parameter("parallel", true);
    runtime_log_.open(declare_parameter("runtime_log_file", ""));

    // The queue has to be long enough to still have the image when the neural network is done with it
    const int queue_size = declare_parameter("queue_size", 10);

    pub_output_image_ = create_publisher<sensor_msgs::msg::Image>("yolo_image", 1);

    sub_img_ = std::make_shared<message_filters::Subscriber<sensor_msgs::msg::Image> >(this, "image_rect", rclcpp::SensorDataQoS());
    sub_objects_ = std::make_shared<message_filters::Subscriber<yolo_classification::msg::YoloObjectArray> >(this, "yolo_objects", rclcpp::QoS(5));
    sync_yolo_data_ = std::make_shared<message_filters::Synchronizer<YoloSyncPolicy> >(YoloSyncPolicy(queue_size), *sub_img_, *sub_objects_);
    sync_yolo_data_->registerCallback(std::bind(&SyncedYoloData::recvSyncedData, this, std::placeholders::_1, std::placeholders::_2));
  }

  void SyncedYoloData::recvSyncedData(const sensor_msgs::msg::Image::ConstSharedPtr& img_msg, const yolo_classification::msg::YoloObjectArray::ConstSharedPtr& object_msg)
  {
      auto start = std::chrono::high_resolution_clock::now();

      Mat raw_img = cv_bridge::toCvCopy(img_msg, sensor_msgs::image_encodings::BGR8)->image;

      std::atomic<int> thread_counter{0};

      auto draw_object = [&](const yolo_classification::msg::YoloObject& bbox) {
          // Increment active thread counter
          int thread_index = tbb::this_task_arena::current_thread_index();
          if (thread_index >= 0) {
              thread_counter.fetch_add(1, std::memory_order_relaxed);
          }

          // Perform bounding box drawing and labeling
          cv::Point2d corner(bbox.x, bbox.y - 5);
          rectangle(raw_img, cv::Rect(bbox.x, bbox.y, bbox.w, bbox.h), Scalar(0, 255, 0), 3);
          putText(raw_img, bbox.label, corner, FONT_HERSHEY_DUPLEX, 0.75, Scalar(255, 255, 255));
      };

      if (parallel_) {
          tbb::parallel_for_each(object_msg->objects.begin(), object_msg->objects.end(), draw_object);
      } else {
          std::for_each(object_msg->objects.begin(), object_msg->objects.end(), draw_object);
          thread_counter = 1;
      }

      // Publish the processed image
      pub_output_image_->publish(*cv_bridge::CvImage(img_msg->header, "bgr8", raw_img).toImageMsg());

      auto end = std::chrono::high_resolution_clock::now();
      auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();

      RCLCPP_INFO_STREAM(get_logger(), "Bounding box time for " << (parallel_ ? "parallel" : "serial") << " implementation: " << duration << " ms");
      RCLCPP_INFO_STREAM(get_logger(), "Number of threads used: " << thread_counter.load());
      runtime_log_.write(thread_counter.load(), duration);
  }

}
