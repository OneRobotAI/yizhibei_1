## 启动机械臂ROS2
conda deactivate
cd /home/zach/yizhibei/lbot_ws
source /opt/ros/jazzy/setup.bash
source ~/yizhibei/lbot_ws/install/setup.bash

ros2 launch lbot_driver lbot_start_driver.launch.py

# 测试topic
ros2 topic echo /robot1/left_arm/joint_states --once

## 启动相机ROS2

conda deactivate
source /opt/ros/jazzy/setup.bash
source /home/zach/yizhibei/camera_ws/install/setup.bash

ros2 launch orbbec_camera gemini2.launch.py \
  depth_registration:=true \
  align_mode:=HW \
  enable_point_cloud:=false

## 测试手的动作
conda deactivate
source ~/yizhibei/lbot_ws/install/setup.bash
ros2 run lbot_demo demo_safe_l6_grasp_then_movej

# 先检查是否存在 hand state topic
# 设置手速 [50]*6
# 设置力矩 [50]*6
# 先张开 [250]*6
# 抓 [120]*6
# 放 [250]*6
# 抓 [120]*6
# 放 [250]*6
# 然后可选做机械臂小幅运动



# github镜像前缀
# https://ghfast.top

# 检测识别
/usr/bin/python3 scripts/detect_dark_nut_pose.py

/usr/bin/python3 scripts/move_pointer_above_nut.py \
  detection_data/dark_nut_20260627_120338/result.json \
  detection_data/dark_nut_20260627_130116/result.json \
  detection_data/dark_nut_20260627_130203/result.json \
  --tip-length 0.180 \
  --hover 0.150