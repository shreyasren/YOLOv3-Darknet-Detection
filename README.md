# Object Classification Using Darknet

This package uses Darknet CNN and the COCO database to classify objects in an RGB image. See details here: [https://pjreddie.com/darknet/yolo/](https://pjreddie.com/darknet/yolo/)

The neural network itself is in the `darknet_ros` package in the [darknet](../darknet) folder, which is a copy of [Robustify's fork of the Darknet repository](https://github.com/robustify/darknet). It exports the shared C library and headers, as well as the Python interface wrapper for use in other ROS packages. This package makes use of these exported components.

## Local Configuration

Darknet runs on the graphics card if CUDA is installed when it is compiled, and on the processor if not. This makes a big difference: with an RTX 5080, an image takes about 20 ms instead of 1.4 seconds.

- Type `nvidia-smi` into a terminal. `CUDA Version:` at the top is the latest version that works with your graphics card driver. If you don't see this, then something is wrong with the driver setup for your graphics card.
- Install CUDA. In Ubuntu 26.04 and Pop!_OS 26.04, version 13.1 is available without adding other repositories. It needs driver version 580 or later. These packages don't include a driver, so the one that is already installed stays as it is:
```
sudo apt install cuda-minimal-build-13-1 libcublas-dev-13-1 libcurand-dev-13-1
```
- Compile both packages again. CUDA is found automatically in `/usr/local/cuda`. The option is only needed if they were already compiled without CUDA before:
```
colcon build --symlink-install --packages-select darknet_ros yolo_classification --cmake-args -DDARKNET_GPU=ON
```

Use `-DDARKNET_GPU=OFF` to run it on the processor again. The node needs about 3 GB of graphics memory.

Before running Darknet, you will need to download the CNN weights file ([https://pjreddie.com/media/files/yolov3.weights](https://pjreddie.com/media/files/yolov3.weights)) and put it in the root of the `darknet` folder. Then, compile the `darknet_ros` package again.

## `yolo_classification.launch.py`

This package contains a single launch file called `yolo_classification.launch.py`, which runs the following two nodes:

- `yolo_classification`: This node runs the Darknet CNN on a camera image and output bounding box and YOLO label data.
- `synced_yolo_data`: This node synchronizes images with YOLO labels and outputs an image with YOLO label data overlaid on it.

The launch file accepts the following arguments:

- `run_darknet`: If true, run `yolo_classification`, else don't
- `camera_name`: Namespace where camera images are published
- `run_image_proc`: Apply image rectification if necessary
- `image_topic`: Namespaced topic name to run classification
- `parallel`: If false, process the detections with a single thread

## Runtime Measurements

Both nodes print how long they take. Set their `runtime_log_file` parameter to also write this to a CSV file. To plot the files, run:
```
ros2 run yolo_classification plot_runtime_vs_threads.py synced.csv yolo.csv
```
