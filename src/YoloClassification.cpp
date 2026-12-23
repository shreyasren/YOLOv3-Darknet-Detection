#include "YoloClassification.hpp"
#include <tbb/parallel_for.h>
#include <tbb/blocked_range.h>
#include <tbb/task_arena.h>
#include <atomic>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <optional>
#include <stdexcept>

using namespace cv;
using yolo_classification::msg::YoloObject;
using yolo_classification::msg::YoloObjectArray;

namespace yolo_classification
{

  const char *COCO_CLASSES_[] = {"person","bicycle","car","motorcycle","airplane","bus","train","truck","boat","traffic light","fire hydrant","stop sign","parking meter","bench","bird","cat","dog","horse","sheep","cow","elephant","bear","zebra","giraffe","backpack","umbrella","handbag","tie","suitcase","frisbee","skis","snowboard","sports ball","kite","baseball bat","baseball glove","skateboard","surfboard","tennis racket","bottle","wine glass","cup","fork","knife","spoon","bowl","banana","apple","sandwich","orange","broccoli","carrot","hot dog","pizza","donut","cake","chair","couch","potted plant","bed","dining table","toilet","tv","laptop","mouse","remote","keyboard","cell phone","microwave","oven","toaster","sink","refrigerator","book","clock","vase","scissors","teddy bear","hair drier","toothbrush"};

  YoloClassification::YoloClassification(const std::string& node_name) : rclcpp::Node(node_name)
  {
    darknet_cfg_file_ = declare_parameter("darknet_cfg_file", "");
    darknet_weights_file_ = declare_parameter("darknet_weights_file", "");

    // Set to false to measure the runtime of the serial implementation
    parallel_ = declare_parameter("parallel", true);
    runtime_log_.open(declare_parameter("runtime_log_file", ""));

    cfg_.declare(srv_);

    // Darknet itself would just exit without the name of the file
    for (const std::string& file_name : {darknet_cfg_file_, darknet_weights_file_}) {
      if (!std::filesystem::exists(file_name)) {
        throw std::runtime_error("Darknet file '" + file_name + "' does not exist");
      }
    }
    net_ = load_network(const_cast<char*>(darknet_cfg_file_.c_str()), const_cast<char*>(darknet_weights_file_.c_str()), 0);
    set_batch_network(net_, 1);

    skip_ = 0;

    pub_detections_ = create_publisher<YoloObjectArray>("yolo_objects", 1);
    sub_image_ = create_subscription<sensor_msgs::msg::Image>("image_rect", rclcpp::SensorDataQoS().keep_last(1), std::bind(&YoloClassification::recvImage, this, std::placeholders::_1));
  }

  YoloClassification::~YoloClassification()
  {
    free_network(net_);
  }

  void YoloClassification::recvImage(const sensor_msgs::msg::Image::ConstSharedPtr& msg)
  {
    // Skip frames to save computational bandwidth
    if (skip_ >= cfg_.skip) {
      skip_ = 0;
    } else {
      skip_++;
      return;
    }

    // Convert ROS image message into an OpenCV Mat
    Mat raw_img = cv_bridge::toCvCopy(msg, sensor_msgs::image_encodings::BGR8)->image;

    // Run image through the neural network and return classifications and bounding boxes
    YoloObjectArray darknet_bboxes;
    darknet_bboxes.header = msg->header;
    runDarknet(raw_img, darknet_bboxes.objects);

    // Publish detections for other nodes to use
    pub_detections_->publish(darknet_bboxes);
  }

  void YoloClassification::runDarknet(const Mat& raw_img, std::vector<YoloObject>& darknet_bboxes)
  {
      auto start = std::chrono::high_resolution_clock::now();

      image temp_img = mat_to_image(raw_img);
      image im = resize_image(temp_img, net_->w, net_->h);
      free_image(temp_img);

      double image_scale_x = (double)raw_img.cols / (double)im.w;
      double image_scale_y = (double)raw_img.rows / (double)im.h;
      network_predict(net_, im.data);

      int nboxes;
      detection* dets = get_network_boxes(net_, im.w, im.h, cfg_.thres, cfg_.hier, NULL, 0, &nboxes);
      free_image(im);

      std::atomic<int> thread_counter{0};

      // Each detection has its own element here, so the threads never write to the same place
      std::vector<std::optional<YoloObject>> candidates(nboxes);

      auto process_range = [&](const tbb::blocked_range<int>& range) {
          for (int i = range.begin(); i < range.end(); ++i) {
              int thread_index = tbb::this_task_arena::current_thread_index();
              if (thread_index >= 0) {
                  thread_counter.fetch_add(1, std::memory_order_relaxed);
              }

              // Perform object classification and bounding box extraction
              int best_classification = -1;
              double highest_prob = -INFINITY;
              for (int j = 0; j < dets[i].classes; j++) {
                  double prob = dets[i].prob[j];
                  if ((prob > cfg_.min_prob) && (prob > highest_prob)) {
                      highest_prob = prob;
                      best_classification = j;
                  }
              }

              if (best_classification < 0) continue;

              box b = dets[i].bbox;
              int left  = (int)(image_scale_x * (b.x - 0.5 * b.w));
              int right = (int)(image_scale_x * (b.x + 0.5 * b.w));
              int top   = (int)(image_scale_y * (b.y - 0.5 * b.h));
              int bot   = (int)(image_scale_y * (b.y + 0.5 * b.h));

              YoloObject candidate_bbox;
              candidate_bbox.label = std::string(COCO_CLASSES_[best_classification]);
              candidate_bbox.confidence = highest_prob;
              candidate_bbox.x = left;
              candidate_bbox.y = top;
              candidate_bbox.w = right - left;
              candidate_bbox.h = bot - top;
              candidates[i] = candidate_bbox;
          }
      };

      if (parallel_) {
          tbb::parallel_for(tbb::blocked_range<int>(0, nboxes), process_range);
      } else {
          process_range(tbb::blocked_range<int>(0, nboxes));
          thread_counter = 1;
      }
      free_detections(dets, nboxes);

      // The neural network finds most objects multiple times
      for (const auto& candidate : candidates) {
          if (!candidate) continue;

          bool found_duplicate = false;
          for (auto& bbox : darknet_bboxes) {
              int dx = std::abs(bbox.x - candidate->x);
              int dy = std::abs(bbox.y - candidate->y);
              if ((dx < cfg_.duplicate_thres) && (dy < cfg_.duplicate_thres)) {
                  found_duplicate = true;
                  break;
              }
          }

          if (!found_duplicate) {
              darknet_bboxes.push_back(*candidate);
          }
      }

      auto end = std::chrono::high_resolution_clock::now();
      auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start).count();
      RCLCPP_INFO_STREAM(get_logger(), (parallel_ ? "Parallel" : "Standard") << " Implementation runtime: " << duration << " ms");
      RCLCPP_INFO_STREAM(get_logger(), "Number of threads used: " << thread_counter.load());
      runtime_log_.write(thread_counter.load(), duration);
  }

}
