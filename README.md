# 03_设备与开发资料

本目录用于放置机器人、相机、API、开发环境、标定和安全资料。

已包含说明文档：

- `机器人模型说明.md`
- `机器人基础参数.md`
- `灵巧手说明.md`
- `相机与视觉传感器说明.md`
- `手眼标定说明.md`
- `控制接口说明.md`
- `开发环境说明.md`
- `安全操作手册.md`

已包含开发资源：

- `开发资源/robot_model_assets/`
- `开发资源/lbot_arm_api/`
- `开发资源/ros2_urdf_description_reference/`
- `开发资源/ros2_interface_msgs_reference/`

重要说明：

- 当前 URDF 未包含真实相机坐标系和真实相机外参。
- 真实任务需要现场手眼标定。
- 灵巧手抓取参考点需要队伍根据抓取策略自行定义。
- 公开资料只提供接口、模型和参考思路，不提供任务完整实现。

base xyz median   [m]: [0.467780, -0.098702, -0.417596]

位置: 0.419, -0.109, -0.318
欧拉角: -0.865, -0.066, 1.728
四元数: -0.249, -0.338, 0.681, 0.600

zach@zach:~/yizhibei$ python3 scripts/detect_then_grasp_nut.py 

$ /usr/bin/python3 scripts/detect_dark_nut_pose.py --color-topic /camera/color/image_raw --depth-topic /camera/depth/image_raw --camera-info-topic /camera/color/camera_info --ee-pose-topic /robot1/right_arm/pose_states --calibration calibration_data/auto_handeye_20260626_210112/T_ee_camera_park.json --output-root detection_data --frames 5 --timeout 0.0 --max-sync-delta 0.15 --depth-scale 0.001 --max-gray 100 --min-area 200.0 --max-area-fraction 0.15 --roi 0,0,1,1 --morphology-size 5 --min-depth 0.1 --max-depth 2.0 --upright-top-min-band-mm 8.0
[INFO] [1782554343.366531490] [dark_nut_pose_capture]: Observation-only nut detector started; no motion commands are sent.
[INFO] [1782554343.366824280] [dark_nut_pose_capture]: color:       /camera/color/image_raw
[INFO] [1782554343.366997655] [dark_nut_pose_capture]: depth:       /camera/depth/image_raw
[INFO] [1782554343.367159238] [dark_nut_pose_capture]: camera_info: /camera/color/camera_info
[INFO] [1782554343.367328675] [dark_nut_pose_capture]: ee_pose:     /robot1/right_arm/pose_states
Detection saved to: detection_data/dark_nut_20260627_175903
camera xyz median [m]: [-0.043905, 0.039082, 0.283365]
camera xyz std    [m]: [0.000224, 0.000265, 0.000283]
base xyz median   [m]: [0.480956, -0.084430, -0.419027]
base xyz std      [m]: [0.000323, 0.000236, 0.000160]
mask area=25137px, valid_depth=83.9%, top_band=8.0mm
Review rgb.png, mask.png, depth_vis.png, and overlay.png before using the coordinates.

Detection result selected: detection_data/dark_nut_20260627_175903/result.json

$ /usr/bin/python3 scripts/move_ee_above_nut_top.py detection_data/dark_nut_20260627_175903/result.json --ee-pose-topic /robot1/right_arm/pose_states --joint-state-topic /robot1/right_arm/joint_states --enable-service /robot1/right_arm/set_enable --move-pose-service /robot1/right_arm/move_pose --move-linear-service /robot1/right_arm/move_linear --fk-service /robot1/right_arm/forward_kinematics --bias -0.048780,-0.010298,0.099596 --approach-height 0.04 --motion linear --rpy-source pose --fallback-rpy -0.865,-0.066,1.728 --speed 0.005 --accel 0.005 --pose-timeout 0.0 --service-timeout 0.0 --move-timeout 0.0 --max-move-distance 0.5
usage: move_ee_above_nut_top.py [-h] [--detection-root DETECTION_ROOT] [--bias BIAS] [--above ABOVE]
                                [--ee-pose-topic EE_POSE_TOPIC] [--joint-state-topic JOINT_STATE_TOPIC]
                                [--enable-service ENABLE_SERVICE] [--move-pose-service MOVE_POSE_SERVICE]
                                [--move-linear-service MOVE_LINEAR_SERVICE] [--fk-service FK_SERVICE]
                                [--motion {pose,linear}] [--approach-height APPROACH_HEIGHT]
                                [--rpy-source {pose,fk,fallback}] [--fallback-rpy FALLBACK_RPY] [--speed SPEED]
                                [--accel ACCEL] [--pose-timeout POSE_TIMEOUT] [--service-timeout SERVICE_TIMEOUT]
                                [--move-timeout MOVE_TIMEOUT] [--max-fk-pose-error-mm MAX_FK_POSE_ERROR_MM]
                                [--max-move-distance MAX_MOVE_DISTANCE] [--close-hand]
                                [--hand-speed-topic HAND_SPEED_TOPIC] [--hand-force-topic HAND_FORCE_TOPIC]
                                [--hand-joint-topic HAND_JOINT_TOPIC] [--hand-speed-value HAND_SPEED_VALUE]
                                [--hand-force-value HAND_FORCE_VALUE] [--grasp-value GRASP_VALUE]
                                [--hand-repeat HAND_REPEAT] [--hand-publish-interval HAND_PUBLISH_INTERVAL]
                                [result]
move_ee_above_nut_top.py: error: argument --bias: expected one argument