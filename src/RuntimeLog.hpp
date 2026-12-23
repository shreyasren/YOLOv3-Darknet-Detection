#pragma once

#include <fstream>
#include <string>

namespace yolo_classification
{

  // Writes the measured runtimes to a CSV file for utils/plot_runtime_vs_threads.py
  class RuntimeLog
  {
    public:
      // An empty file name turns the log off
      void open(const std::string& file_name)
      {
        if (!file_name.empty()) {
          file_.open(file_name);
          file_ << "Threads,Runtime(ms)" << std::endl;
        }
      }

      void write(int threads, long duration)
      {
        if (file_.is_open()) {
          file_ << threads << "," << duration << std::endl;
        }
      }

    private:
      std::ofstream file_;
  };
}
