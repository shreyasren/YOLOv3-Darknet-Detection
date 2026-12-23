cmake_minimum_required(VERSION 3.20)
project(yolo_classification)

# set default build type
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra)
endif()

find_package(ament_cmake REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(darknet_ros REQUIRED)
find_package(ece6460_param_utils REQUIRED)
find_package(message_filters REQUIRED)
find_package(OpenCV REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(TBB REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  msg/YoloObject.msg
  msg/YoloObjectArray.msg
  DEPENDENCIES std_msgs
)
rosidl_get_typesupport_target(MSG_TARGET ${PROJECT_NAME} rosidl_typesupport_cpp)

# The messages already have a target with the name of the package, so this one needs another name
add_executable(yolo_classification_node
  src/yolo_classification.cpp
  src/YoloClassification.cpp
)
set_target_properties(yolo_classification_node PROPERTIES OUTPUT_NAME yolo_classification)
target_compile_features(yolo_classification_node PRIVATE cxx_std_17)
target_link_libraries(yolo_classification_node PRIVATE
  ${MSG_TARGET}
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
  cv_bridge::cv_bridge
  darknet_ros::darknet
  ece6460_param_utils::ece6460_param_utils
  ${OpenCV_LIBS}
  TBB::tbb
)

add_executable(synced_yolo_data
  src/synced_yolo_data.cpp
  src/SyncedYoloData.cpp
)
target_compile_features(synced_yolo_data PRIVATE cxx_std_17)
target_link_libraries(synced_yolo_data PRIVATE
  ${MSG_TARGET}
  rclcpp::rclcpp
  ${sensor_msgs_TARGETS}
  cv_bridge::cv_bridge
  message_filters::message_filters
  ${OpenCV_LIBS}
  TBB::tbb
)

install(TARGETS
  yolo_classification_node
  synced_yolo_data
  DESTINATION lib/${PROJECT_NAME}
)

install(PROGRAMS
  utils/plot_runtime_vs_threads.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  launch
  DESTINATION share/${PROJECT_NAME}
)

ament_export_dependencies(rosidl_default_runtime)

ament_package()
