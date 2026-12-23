// Prevent multiple declarations caused by including
//     this header file from multiple locations
#pragma once

#include <ece6460_param_utils/param_server.hpp>

// Namespace matches ROS package name
namespace yolo_classification
{

  // Settings that can be changed while the node is running, for example with rqt_reconfigure
  struct DarknetConfig {
    int skip;
    int duplicate_thres;
    double thres;
    double hier;
    double min_prob;

    void declare(ece6460_param_utils::ParamServer& server)
    {
      //         Name                    Description, default, min, max
      server.add("skip",                 skip,                 "Skip this many frames", 0, 0, 10);
      server.add("duplicate_thres",      duplicate_thres,      "Threshold to check for duplicates", 20, 1, 200);
      server.add("thres",                thres,                "Darknet thres", 0.1, 0.0, 1.0);
      server.add("hier",                 hier,                 "Darknet hier", 0.0, 0.0, 1.0);
      server.add("min_prob",             min_prob,             "Minimum probability for output", 0.5, 0.0, 1.0);
    }
  };
}
