#include <chrono>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "rclcpp/rclcpp.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/u_int8_multi_array.hpp"
#include "lbot_arm_interfaces/srv/move_j.hpp"

using namespace std::chrono_literals;
using MoveJ = lbot_arm_interfaces::srv::MoveJ;

namespace
{

std_msgs::msg::UInt8MultiArray make_hand_msg(const std::vector<uint8_t>& data)
{
    std_msgs::msg::UInt8MultiArray msg;
    msg.data = data;
    return msg;
}

std::vector<uint8_t> repeated(uint8_t value)
{
    return {value, value, value, value, value, value};
}

std::string normalize_namespace(std::string ns)
{
    if (ns.empty() || ns == "/") {
        return "";
    }
    if (ns.front() != '/') {
        ns.insert(ns.begin(), '/');
    }
    while (ns.size() > 1 && ns.back() == '/') {
        ns.pop_back();
    }
    return ns;
}

}  // namespace

class SafeL6GraspThenMoveJ : public rclcpp::Node
{
public:
    SafeL6GraspThenMoveJ()
        : Node("demo_safe_l6_grasp_then_movej")
    {
        robot_namespace_ = normalize_namespace(this->declare_parameter<std::string>("robot_namespace", "/robot1"));
        hand_side_ = this->declare_parameter<std::string>("hand_side", "left");
        open_value_ = static_cast<uint8_t>(this->declare_parameter<int>("open_value", 250));
        grasp_value_ = static_cast<uint8_t>(this->declare_parameter<int>("grasp_value", 120));
        release_value_ = static_cast<uint8_t>(this->declare_parameter<int>("release_value", 250));
        speed_value_ = static_cast<uint8_t>(this->declare_parameter<int>("hand_speed", 50));
        force_value_ = static_cast<uint8_t>(this->declare_parameter<int>("hand_force", 50));
        grasp_cycles_ = this->declare_parameter<int>("grasp_cycles", 2);
        do_arm_motion_ = this->declare_parameter<bool>("do_arm_motion", true);
        joint_delta_ = this->declare_parameter<double>("joint_delta", 0.02);
        arm_speed_ = this->declare_parameter<double>("arm_speed", 0.1);
        arm_acce_ = this->declare_parameter<double>("arm_acce", 0.1);

        const auto prefix = hand_side_ + "_";
        speed_pub_ = this->create_publisher<std_msgs::msg::UInt8MultiArray>(
            robot_namespace_ + "/" + prefix + "hand/set_l6_speed", 10);
        force_pub_ = this->create_publisher<std_msgs::msg::UInt8MultiArray>(
            robot_namespace_ + "/" + prefix + "hand/set_l6_force", 10);
        joint_pub_ = this->create_publisher<std_msgs::msg::UInt8MultiArray>(
            robot_namespace_ + "/" + prefix + "hand/set_l6_joint", 10);

        const auto arm_prefix = robot_namespace_ + "/" + hand_side_ + "_arm/";
        joint_state_sub_ = this->create_subscription<sensor_msgs::msg::JointState>(
            arm_prefix + "joint_states", 10,
            [this](const sensor_msgs::msg::JointState::SharedPtr msg) {
                if (msg->position.size() >= 7) {
                    current_joints_.assign(msg->position.begin(), msg->position.begin() + 7);
                    have_joint_state_ = true;
                }
            });

        movej_client_ = this->create_client<MoveJ>(arm_prefix + "move_joint");
    }

    bool run()
    {
        if (hand_side_ != "left" && hand_side_ != "right") {
            RCLCPP_ERROR(this->get_logger(), "hand_side must be 'left' or 'right'");
            return false;
        }
        RCLCPP_INFO(this->get_logger(),
                    "Safe demo: namespace=%s, %s L6 repeated grasp/release, then optional tiny %s-arm MoveJ.",
                    robot_namespace_.empty() ? "/" : robot_namespace_.c_str(),
                    hand_side_.c_str(), hand_side_.c_str());
        report_hand_state_availability();

        if (grasp_cycles_ < 1) {
            RCLCPP_ERROR(this->get_logger(), "grasp_cycles must be >= 1");
            return false;
        }

        rclcpp::sleep_for(500ms);
        publish_hand(speed_pub_, repeated(speed_value_), "set hand speed");
        publish_hand(force_pub_, repeated(force_value_), "set hand force");

        publish_hand(joint_pub_, repeated(open_value_), "open hand");
        rclcpp::sleep_for(1500ms);

        for (int cycle = 1; cycle <= grasp_cycles_; ++cycle) {
            RCLCPP_INFO(this->get_logger(), "grasp/release cycle %d of %d", cycle, grasp_cycles_);
            publish_hand(joint_pub_, repeated(grasp_value_), "grasp hand");
            rclcpp::sleep_for(1500ms);
            publish_hand(joint_pub_, repeated(release_value_), "release hand");
            rclcpp::sleep_for(2000ms);
        }

        if (!do_arm_motion_) {
            RCLCPP_INFO(this->get_logger(), "do_arm_motion=false, finished hand grasp/release cycles.");
            return true;
        }

        if (!wait_for_joint_state()) {
            return false;
        }

        if (!movej_client_->wait_for_service(5s)) {
            RCLCPP_ERROR(this->get_logger(), "%s_arm/move_joint service is not available", hand_side_.c_str());
            return false;
        }

        auto target = current_joints_;
        target[0] += joint_delta_;
        if (!send_movej(target, "tiny positive joint move")) {
            return false;
        }

        rclcpp::sleep_for(500ms);
        return send_movej(current_joints_, "return to captured joint state");
    }

private:
    void publish_hand(
        const rclcpp::Publisher<std_msgs::msg::UInt8MultiArray>::SharedPtr& pub,
        const std::vector<uint8_t>& values,
        const std::string& label)
    {
        auto msg = make_hand_msg(values);
        for (int i = 0; i < 3; ++i) {
            pub->publish(msg);
            rclcpp::sleep_for(100ms);
        }
        RCLCPP_INFO(this->get_logger(), "%s: [%u, %u, %u, %u, %u, %u]",
                    label.c_str(), values[0], values[1], values[2], values[3], values[4], values[5]);
    }

    void report_hand_state_availability()
    {
        const auto topics = this->get_topic_names_and_types();
        const auto hand_prefix = robot_namespace_ + "/" + hand_side_ + "_hand";
        bool found_state_like_topic = false;

        for (const auto& item : topics) {
            const auto& name = item.first;
            if (name.find(hand_prefix) != std::string::npos &&
                name.find("set_") == std::string::npos) {
                found_state_like_topic = true;
                RCLCPP_INFO(this->get_logger(), "Possible hand state topic: %s", name.c_str());
            }
        }

        if (!found_state_like_topic) {
            RCLCPP_WARN(this->get_logger(),
                        "No hand state feedback topic found in current LBot ROS2 driver. "
                        "The demo can only send L6 commands; it cannot read actual finger positions.");
        }
    }

    bool wait_for_joint_state()
    {
        const auto deadline = this->now() + rclcpp::Duration::from_seconds(5.0);
        while (rclcpp::ok() && !have_joint_state_ && this->now() < deadline) {
            rclcpp::spin_some(shared_from_this());
            rclcpp::sleep_for(100ms);
        }

        if (!have_joint_state_) {
            RCLCPP_ERROR(this->get_logger(), "No %s_arm/joint_states received; aborting motion.", hand_side_.c_str());
            return false;
        }

        RCLCPP_INFO(this->get_logger(),
                    "Captured %s joints: %.5f %.5f %.5f %.5f %.5f %.5f %.5f",
                    hand_side_.c_str(),
                    current_joints_[0], current_joints_[1], current_joints_[2], current_joints_[3],
                    current_joints_[4], current_joints_[5], current_joints_[6]);
        return true;
    }

    bool send_movej(const std::vector<double>& joints, const std::string& label)
    {
        auto request = std::make_shared<MoveJ::Request>();
        request->joints.assign(joints.begin(), joints.end());
        request->speed = arm_speed_;
        request->acce = arm_acce_;
        request->block = true;

        RCLCPP_INFO(this->get_logger(), "%s", label.c_str());
        auto future = movej_client_->async_send_request(request);
        auto ret = rclcpp::spin_until_future_complete(shared_from_this(), future, 15s);
        if (ret != rclcpp::FutureReturnCode::SUCCESS) {
            RCLCPP_ERROR(this->get_logger(), "MoveJ request failed or timed out");
            return false;
        }

        const auto response = future.get();
        if (!response->success) {
            RCLCPP_ERROR(this->get_logger(), "MoveJ service returned success=false");
            return false;
        }

        return true;
    }

    std::string hand_side_;
    std::string robot_namespace_;
    uint8_t open_value_;
    uint8_t grasp_value_;
    uint8_t release_value_;
    uint8_t speed_value_;
    uint8_t force_value_;
    int grasp_cycles_;
    bool do_arm_motion_;
    double joint_delta_;
    double arm_speed_;
    double arm_acce_;

    bool have_joint_state_ = false;
    std::vector<double> current_joints_;

    rclcpp::Publisher<std_msgs::msg::UInt8MultiArray>::SharedPtr speed_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8MultiArray>::SharedPtr force_pub_;
    rclcpp::Publisher<std_msgs::msg::UInt8MultiArray>::SharedPtr joint_pub_;
    rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_state_sub_;
    rclcpp::Client<MoveJ>::SharedPtr movej_client_;
};

int main(int argc, char** argv)
{
    rclcpp::init(argc, argv);
    auto node = std::make_shared<SafeL6GraspThenMoveJ>();
    const bool ok = node->run();
    rclcpp::shutdown();
    return ok ? 0 : 1;
}
