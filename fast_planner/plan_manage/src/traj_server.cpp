/**
* This file is part of Fast-Planner.
*
* Copyright 2019 Boyu Zhou, Aerial Robotics Group, Hong Kong University of Science and Technology, <uav.ust.hk>
* Developed by Boyu Zhou <bzhouai at connect dot ust dot hk>, <uv dot boyuzhou at gmail dot com>
* for more information see <https://github.com/HKUST-Aerial-Robotics/Fast-Planner>.
* If you use this code, please cite the respective publications as
* listed on the above website.
*
* Fast-Planner is free software: you can redistribute it and/or modify
* it under the terms of the GNU Lesser General Public License as published by
* the Free Software Foundation, either version 3 of the License, or
* (at your option) any later version.
*
* Fast-Planner is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
* GNU General Public License for more details.
*
* You should have received a copy of the GNU Lesser General Public License
* along with Fast-Planner. If not, see <http://www.gnu.org/licenses/>.
*/



#include "bspline/non_uniform_bspline.h"
#include "geometry_msgs/PoseStamped.h"
#include "nav_msgs/Odometry.h"
#include "plan_manage/Bspline.h"
#include "quadrotor_msgs/PositionCommand.h"
#include "std_msgs/Bool.h"
#include "std_msgs/Empty.h"
#include "visualization_msgs/Marker.h"
#include <ros/ros.h>

#include <algorithm>
#include <cmath>

ros::Publisher cmd_vis_pub, pos_cmd_pub, traj_pub;

nav_msgs::Odometry odom;

quadrotor_msgs::PositionCommand cmd;
// double pos_gain[3] = {5.7, 5.7, 6.2};
// double vel_gain[3] = {3.4, 3.4, 4.0};
double pos_gain[3] = { 5.7, 5.7, 6.2 };
double vel_gain[3] = { 3.4, 3.4, 4.0 };

using fast_planner::NonUniformBspline;

bool receive_traj_ = false;
vector<NonUniformBspline> traj_;
double traj_duration_;
ros::Time start_time_;
int traj_id_;

// Virtual collision recovery shared by contact_based and proposed. When
// enabled, this direct
// position-command override has priority over the current mission B-spline.
// It is deliberately implemented in traj_server so the old trajectory cannot
// win a publisher race and continue carrying the vehicle toward the pane.
bool contact_recovery_enabled_ = false;
bool have_odom_ = false;
bool recovery_override_ = false;
bool recovery_moving_ = false;
bool recovery_waiting_for_new_plan_ = false;
bool active_touch_override_ = false;
bool active_touch_moving_ = false;
bool touch_waiting_for_new_plan_ = false;
bool command_published_ = false;
// Benchmark route changes reset the dynamics state without rebuilding the
// map. This override holds the matching position command until the planner
// supplies a B-spline generated after the reset was acknowledged.
bool route_reset_override_ = false;
bool route_reset_waiting_for_new_plan_ = false;
double contact_recovery_speed_ = 0.30;
double active_touch_speed_ = 0.30;
double active_touch_max_yaw_rate_ = 0.60;
double direct_motion_max_acc_ = 0.80;
bool contact_approach_scaling_enabled_ = false;
bool mission_speed_clock_active_ = false;
bool contact_slowdown_requested_ = false;
double mission_max_speed_ = 0.80;
double contact_approach_speed_ = 0.30;
double contact_approach_slow_scale_ = 0.375;
double contact_approach_transition_duration_ = 0.80;
double mission_virtual_time_ = 0.0;
double mission_time_scale_ = 1.0;
double mission_scale_rate_ = 0.0;
double mission_transition_start_scale_ = 1.0;
double mission_transition_target_scale_ = 1.0;
ros::Time mission_speed_last_wall_time_;
ros::Time mission_transition_start_time_;
ros::Time recovery_start_time_;
ros::Time recovery_done_time_;
ros::Time touch_done_time_;
ros::Time route_reset_done_time_;
Eigen::Vector3d recovery_target_ = Eigen::Vector3d::Zero();
Eigen::Vector3d route_reset_target_ = Eigen::Vector3d::Zero();

struct QuinticMotion {
  ros::Time start_time;
  double duration = 0.0;
  Eigen::Matrix<double, 6, 3> position_coeff =
      Eigen::Matrix<double, 6, 3>::Zero();
  Eigen::Matrix<double, 6, 1> yaw_coeff =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Vector3d target = Eigen::Vector3d::Zero();
  double target_yaw = 0.0;
};

QuinticMotion active_touch_motion_, recovery_brake_motion_, recovery_motion_;
double recovery_total_duration_ = 0.0;

// yaw control
double last_yaw_;
double time_forward_;

vector<Eigen::Vector3d> traj_cmd_, traj_real_;

void setQuinticCoefficients(
    const Eigen::Vector3d& p0, const Eigen::Vector3d& v0,
    const Eigen::Vector3d& a0, const Eigen::Vector3d& p1,
    const double duration, Eigen::Matrix<double, 6, 3>& coeff) {
  const double t2 = duration * duration;
  const double t3 = t2 * duration;
  const double t4 = t3 * duration;
  const double t5 = t4 * duration;
  const Eigen::Vector3d delta = p1 - p0;
  coeff.row(0) = p0.transpose();
  coeff.row(1) = v0.transpose();
  coeff.row(2) = (0.5 * a0).transpose();
  coeff.row(3) =
      ((20.0 * delta - 12.0 * duration * v0 - 3.0 * t2 * a0) /
       (2.0 * t3)).transpose();
  coeff.row(4) =
      ((-30.0 * delta + 16.0 * duration * v0 + 3.0 * t2 * a0) /
       (2.0 * t4)).transpose();
  coeff.row(5) =
      ((12.0 * delta - 6.0 * duration * v0 - t2 * a0) /
       (2.0 * t5)).transpose();
}

void evaluateQuintic(const Eigen::Matrix<double, 6, 3>& coeff,
                     const double time, Eigen::Vector3d& position,
                     Eigen::Vector3d& velocity,
                     Eigen::Vector3d& acceleration) {
  const double t2 = time * time;
  const double t3 = t2 * time;
  const double t4 = t3 * time;
  const double t5 = t4 * time;
  position = (coeff.row(0) + time * coeff.row(1) + t2 * coeff.row(2) +
              t3 * coeff.row(3) + t4 * coeff.row(4) +
              t5 * coeff.row(5)).transpose();
  velocity = (coeff.row(1) + 2.0 * time * coeff.row(2) +
              3.0 * t2 * coeff.row(3) + 4.0 * t3 * coeff.row(4) +
              5.0 * t4 * coeff.row(5)).transpose();
  acceleration = (2.0 * coeff.row(2) + 6.0 * time * coeff.row(3) +
                  12.0 * t2 * coeff.row(4) +
                  20.0 * t3 * coeff.row(5)).transpose();
}

void currentCommandState(Eigen::Vector3d& position, Eigen::Vector3d& velocity,
                         Eigen::Vector3d& acceleration, double& yaw,
                         double& yaw_rate) {
  if (command_published_) {
    position << cmd.position.x, cmd.position.y, cmd.position.z;
    velocity << cmd.velocity.x, cmd.velocity.y, cmd.velocity.z;
    acceleration << cmd.acceleration.x, cmd.acceleration.y,
        cmd.acceleration.z;
    yaw = cmd.yaw;
    yaw_rate = cmd.yaw_dot;
    return;
  }
  position << odom.pose.pose.position.x, odom.pose.pose.position.y,
      odom.pose.pose.position.z;
  velocity << odom.twist.twist.linear.x, odom.twist.twist.linear.y,
      odom.twist.twist.linear.z;
  acceleration.setZero();
  yaw = last_yaw_;
  yaw_rate = 0.0;
}

double unwrapYaw(const double reference, const double angle) {
  return reference + atan2(sin(angle - reference), cos(angle - reference));
}

void initializeQuinticMotion(
    QuinticMotion& motion, const Eigen::Vector3d& p0,
    const Eigen::Vector3d& v0, const Eigen::Vector3d& a0,
    const Eigen::Vector3d& target, const double yaw0,
    const double yaw_rate0, const double requested_yaw,
    const double duration) {
  setQuinticCoefficients(p0, v0, a0, target, duration,
                         motion.position_coeff);
  const double yaw1 = unwrapYaw(yaw0, requested_yaw);
  Eigen::Matrix<double, 6, 3> yaw_as_vector;
  setQuinticCoefficients(Eigen::Vector3d(yaw0, 0.0, 0.0),
                         Eigen::Vector3d(yaw_rate0, 0.0, 0.0),
                         Eigen::Vector3d::Zero(),
                         Eigen::Vector3d(yaw1, 0.0, 0.0), duration,
                         yaw_as_vector);
  motion.yaw_coeff = yaw_as_vector.col(0);
  motion.start_time = ros::Time::now();
  motion.duration = duration;
  motion.target = target;
  motion.target_yaw = yaw1;
}

void buildQuinticMotion(QuinticMotion& motion,
                        const Eigen::Vector3d& requested_target,
                        const double requested_yaw, const double max_speed,
                        const double max_acc, const char* label) {
  Eigen::Vector3d p0, v0, a0;
  double yaw0, yaw_rate0;
  currentCommandState(p0, v0, a0, yaw0, yaw_rate0);

  const double speed_limit = std::max(max_speed, 1.05 * v0.norm());
  const double acc_limit = std::max(max_acc, 1.05 * a0.norm());
  double duration = std::max(
      0.8, 1.875 * (requested_target - p0).norm() /
               std::max(0.02, speed_limit));
  // A yaw-only ready-pose alignment has almost no position displacement, so
  // the translational duration above would collapse to 0.8 s. Bound the same
  // minimum-jerk motion by its peak yaw rate as well; this produces a smooth,
  // deliberate turn before the subsequent forward touch command.
  const double yaw_distance =
      fabs(atan2(sin(requested_yaw - yaw0), cos(requested_yaw - yaw0)));
  duration = std::max(
      duration,
      1.875 * yaw_distance / std::max(0.05, active_touch_max_yaw_rate_));

  for (int iteration = 0; iteration < 8; ++iteration) {
    setQuinticCoefficients(p0, v0, a0, requested_target, duration,
                           motion.position_coeff);
    double peak_speed = 0.0;
    double peak_acc = 0.0;
    for (int sample = 0; sample <= 100; ++sample) {
      Eigen::Vector3d p, v, a;
      evaluateQuintic(motion.position_coeff,
                      duration * static_cast<double>(sample) / 100.0,
                      p, v, a);
      peak_speed = std::max(peak_speed, v.norm());
      peak_acc = std::max(peak_acc, a.norm());
    }
    const double scale = std::max(
        peak_speed / std::max(0.02, speed_limit),
        sqrt(peak_acc / std::max(0.02, acc_limit)));
    if (!std::isfinite(scale) || scale <= 1.001) break;
    duration *= std::min(3.0, 1.03 * scale);
  }

  initializeQuinticMotion(motion, p0, v0, a0, requested_target,
                          yaw0, yaw_rate0, requested_yaw, duration);
  ROS_INFO("[%s] C2 handoff p=(%.3f, %.3f, %.3f), "
           "v=(%.3f, %.3f, %.3f), a=(%.3f, %.3f, %.3f), duration %.2f s",
           label, p0.x(), p0.y(), p0.z(), v0.x(), v0.y(), v0.z(),
           a0.x(), a0.y(), a0.z(), duration);
}

void evaluateYaw(const QuinticMotion& motion, const double time,
                 double& yaw, double& yaw_rate) {
  const double t = std::max(0.0, std::min(time, motion.duration));
  const double t2 = t * t;
  const double t3 = t2 * t;
  const double t4 = t3 * t;
  const double t5 = t4 * t;
  yaw = motion.yaw_coeff(0) + t * motion.yaw_coeff(1) +
        t2 * motion.yaw_coeff(2) + t3 * motion.yaw_coeff(3) +
        t4 * motion.yaw_coeff(4) + t5 * motion.yaw_coeff(5);
  yaw_rate = motion.yaw_coeff(1) + 2.0 * t * motion.yaw_coeff(2) +
             3.0 * t2 * motion.yaw_coeff(3) +
             4.0 * t3 * motion.yaw_coeff(4) +
             5.0 * t4 * motion.yaw_coeff(5);
}

void displayTrajWithColor(vector<Eigen::Vector3d> path, double resolution, Eigen::Vector4d color,
                          int id) {
  visualization_msgs::Marker mk;
  mk.header.frame_id = "world";
  mk.header.stamp = ros::Time::now();
  mk.type = visualization_msgs::Marker::SPHERE_LIST;
  mk.action = visualization_msgs::Marker::DELETE;
  mk.id = id;

  traj_pub.publish(mk);

  mk.action = visualization_msgs::Marker::ADD;
  mk.pose.orientation.x = 0.0;
  mk.pose.orientation.y = 0.0;
  mk.pose.orientation.z = 0.0;
  mk.pose.orientation.w = 1.0;

  mk.color.r = color(0);
  mk.color.g = color(1);
  mk.color.b = color(2);
  mk.color.a = color(3);

  mk.scale.x = resolution;
  mk.scale.y = resolution;
  mk.scale.z = resolution;

  geometry_msgs::Point pt;
  for (int i = 0; i < int(path.size()); i++) {
    pt.x = path[i](0);
    pt.y = path[i](1);
    pt.z = path[i](2);
    mk.points.push_back(pt);
  }
  traj_pub.publish(mk);
  ros::Duration(0.001).sleep();
}

void resetMissionSpeedClock() {
  mission_speed_clock_active_ = false;
  contact_slowdown_requested_ = false;
  mission_virtual_time_ = 0.0;
  mission_time_scale_ = 1.0;
  mission_scale_rate_ = 0.0;
  mission_transition_start_scale_ = 1.0;
  mission_transition_target_scale_ = 1.0;
  mission_speed_last_wall_time_ = ros::Time(0);
  mission_transition_start_time_ = ros::Time(0);
}

void evaluateMissionSpeedScale(const ros::Time& now, double& scale,
                               double& scale_rate) {
  if (mission_transition_start_time_.isZero() ||
      contact_approach_transition_duration_ <= 1e-3) {
    scale = mission_transition_target_scale_;
    scale_rate = 0.0;
    return;
  }
  const double elapsed = (now - mission_transition_start_time_).toSec();
  const double u = std::max(
      0.0,
      std::min(1.0, elapsed / contact_approach_transition_duration_));
  const double u2 = u * u;
  const double u3 = u2 * u;
  const double blend = 10.0 * u3 - 15.0 * u3 * u + 6.0 * u3 * u2;
  const double blend_rate =
      30.0 * u2 * (1.0 - u) * (1.0 - u) /
      contact_approach_transition_duration_;
  const double delta = mission_transition_target_scale_ -
                       mission_transition_start_scale_;
  scale = mission_transition_start_scale_ + delta * blend;
  scale_rate = delta * blend_rate;
}

void updateMissionSpeedClock(const ros::Time& now) {
  if (!mission_speed_clock_active_) return;
  double dt = (now - mission_speed_last_wall_time_).toSec();
  dt = std::max(0.0, std::min(0.05, dt));
  double new_scale, new_scale_rate;
  evaluateMissionSpeedScale(now, new_scale, new_scale_rate);
  mission_virtual_time_ +=
      0.5 * (mission_time_scale_ + new_scale) * dt;
  mission_time_scale_ = new_scale;
  mission_scale_rate_ = new_scale_rate;
  mission_speed_last_wall_time_ = now;
}

void contactApproachSlowdownCallback(const std_msgs::BoolConstPtr& msg) {
  if (!contact_approach_scaling_enabled_) return;
  const ros::Time now = ros::Time::now();

  if (!msg->data && !mission_speed_clock_active_) {
    contact_slowdown_requested_ = false;
    return;
  }
  if (!receive_traj_ || recovery_override_ || active_touch_override_ ||
      route_reset_override_) {
    if (msg->data)
      ROS_WARN_THROTTLE(
          1.0,
          "[contact approach] cannot slow without an active mission B-spline");
    return;
  }

  if (!mission_speed_clock_active_) {
    mission_speed_clock_active_ = true;
    mission_virtual_time_ = std::max(
        0.0, std::min(traj_duration_, (now - start_time_).toSec()));
    mission_time_scale_ = 1.0;
    mission_scale_rate_ = 0.0;
    mission_speed_last_wall_time_ = now;
  } else {
    updateMissionSpeedClock(now);
  }

  if (contact_slowdown_requested_ == msg->data) return;
  contact_slowdown_requested_ = msg->data;
  mission_transition_start_scale_ = mission_time_scale_;
  mission_transition_target_scale_ =
      msg->data ? contact_approach_slow_scale_ : 1.0;
  mission_transition_start_time_ = now;
  ROS_INFO("[contact approach] mission time scale %.2f -> %.2f over %.2f s",
           mission_transition_start_scale_,
           mission_transition_target_scale_,
           contact_approach_transition_duration_);
}

void drawCmd(const Eigen::Vector3d& pos, const Eigen::Vector3d& vec, const int& id,
             const Eigen::Vector4d& color) {
  visualization_msgs::Marker mk_state;
  mk_state.header.frame_id = "world";
  mk_state.header.stamp = ros::Time::now();
  mk_state.id = id;
  mk_state.type = visualization_msgs::Marker::ARROW;
  mk_state.action = visualization_msgs::Marker::ADD;

  mk_state.pose.orientation.w = 1.0;
  mk_state.scale.x = 0.1;
  mk_state.scale.y = 0.2;
  mk_state.scale.z = 0.3;

  geometry_msgs::Point pt;
  pt.x = pos(0);
  pt.y = pos(1);
  pt.z = pos(2);
  mk_state.points.push_back(pt);

  pt.x = pos(0) + vec(0);
  pt.y = pos(1) + vec(1);
  pt.z = pos(2) + vec(2);
  mk_state.points.push_back(pt);

  mk_state.color.r = color(0);
  mk_state.color.g = color(1);
  mk_state.color.b = color(2);
  mk_state.color.a = color(3);

  cmd_vis_pub.publish(mk_state);
}

bool loadBspline(const plan_manage::BsplineConstPtr& msg) {
  if (msg->pos_pts.size() < 4 || msg->knots.empty() ||
      msg->yaw_pts.size() < 4 || msg->yaw_dt <= 0.0) {
    ROS_ERROR("[Traj server] reject malformed B-spline");
    return false;
  }

  // parse pos traj

  Eigen::MatrixXd pos_pts(msg->pos_pts.size(), 3);

  Eigen::VectorXd knots(msg->knots.size());
  for (int i = 0; i < msg->knots.size(); ++i) {
    knots(i) = msg->knots[i];
  }

  for (int i = 0; i < msg->pos_pts.size(); ++i) {
    pos_pts(i, 0) = msg->pos_pts[i].x;
    pos_pts(i, 1) = msg->pos_pts[i].y;
    pos_pts(i, 2) = msg->pos_pts[i].z;
  }

  NonUniformBspline pos_traj(pos_pts, msg->order, 0.1);
  pos_traj.setKnot(knots);

  // parse yaw traj

  Eigen::MatrixXd yaw_pts(msg->yaw_pts.size(), 1);
  for (int i = 0; i < msg->yaw_pts.size(); ++i) {
    yaw_pts(i, 0) = msg->yaw_pts[i];
  }

  NonUniformBspline yaw_traj(yaw_pts, msg->order, msg->yaw_dt);

  start_time_ = msg->start_time;
  traj_id_ = msg->traj_id;

  traj_.clear();
  traj_.push_back(pos_traj);
  traj_.push_back(traj_[0].getDerivative());
  traj_.push_back(traj_[1].getDerivative());
  traj_.push_back(yaw_traj);
  traj_.push_back(yaw_traj.getDerivative());

  traj_duration_ = traj_[0].getTimeSum();

  // Every newly planned mission segment starts at its native timing. The
  // contact runner arms low-speed execution again only when it approaches an
  // unresolved candidate pane.
  resetMissionSpeedClock();

  receive_traj_ = true;
  return true;
}

void bsplineCallback(plan_manage::BsplineConstPtr msg) {
  if (route_reset_override_) {
    if (!route_reset_waiting_for_new_plan_) {
      ROS_WARN_THROTTLE(
          1.0, "[routes] ignoring mission B-spline while pose reset is active");
      return;
    }
    if (msg->start_time < route_reset_done_time_) {
      ROS_WARN_THROTTLE(
          1.0, "[routes] ignoring stale B-spline from the preceding route");
      return;
    }
    if (!loadBspline(msg)) return;
    route_reset_override_ = false;
    route_reset_waiting_for_new_plan_ = false;
    touch_waiting_for_new_plan_ = false;
    ROS_INFO("[routes] fresh route B-spline received; reset hold released");
    return;
  }

  // During an active touch, only its direct C2 command may control the
  // vehicle.  Once the action is complete, accept only a newly generated
  // mission spline and keep holding the touch endpoint until it arrives.
  if (active_touch_override_) {
    if (touch_waiting_for_new_plan_) {
      if (msg->start_time < touch_done_time_) {
        ROS_WARN_THROTTLE(
            1.0, "[active touch] ignoring stale pre-touch mission B-spline");
        return;
      }
      if (!loadBspline(msg)) return;
      active_touch_override_ = false;
      active_touch_moving_ = false;
      touch_waiting_for_new_plan_ = false;
      ROS_INFO("[active touch] fresh mission trajectory accepted; endpoint hold released");
      return;
    }
    ROS_WARN_THROTTLE(1.0,
                      "[active touch] ignoring mission B-spline during action");
    return;
  }
  if (!loadBspline(msg)) return;
  touch_waiting_for_new_plan_ = false;

  // After normal-direction recovery, retain the safe-point override until a
  // genuinely new map-aware mission trajectory arrives.  This prevents the
  // previously truncated glass-crossing spline from becoming active again in
  // the interval between recovery completion and replanning.
  if (contact_recovery_enabled_ && recovery_waiting_for_new_plan_ &&
      msg->start_time >= recovery_done_time_) {
    recovery_override_ = false;
    recovery_waiting_for_new_plan_ = false;
    ROS_INFO("[collision recovery] new planned trajectory received; direct override released");
  }
}

void activeTouchTargetCallback(
    const geometry_msgs::PoseStampedConstPtr& msg) {
  if (!contact_recovery_enabled_ || recovery_override_ ||
      route_reset_override_) return;
  if (!have_odom_) return;
  const Eigen::Vector3d target(msg->pose.position.x, msg->pose.position.y,
                               msg->pose.position.z);
  if (!target.allFinite()) {
    ROS_ERROR("[active touch] reject non-finite target");
    return;
  }
  const geometry_msgs::Quaternion& q = msg->pose.orientation;
  const double target_yaw = atan2(
      2.0 * (q.w * q.z + q.x * q.y),
      1.0 - 2.0 * (q.y * q.y + q.z * q.z));
  buildQuinticMotion(active_touch_motion_, target, target_yaw,
                     active_touch_speed_, direct_motion_max_acc_,
                     "active touch");
  active_touch_override_ = true;
  active_touch_moving_ = true;
  touch_waiting_for_new_plan_ = false;
  ROS_INFO("[active touch] target accepted; mission splines locked");
}

void activeTouchDoneCallback(const std_msgs::EmptyConstPtr&) {
  if (!contact_recovery_enabled_ || !active_touch_override_) return;
  // Keep the override alive and let its polynomial finish naturally while a
  // new mission plan is generated.  Releasing it here would expose the
  // interrupted pre-touch spline; snapping it to the endpoint would break C2.
  touch_waiting_for_new_plan_ = true;
  touch_done_time_ = ros::Time::now();
  ROS_INFO("[active touch] action finished; waiting for a new odometry-based mission plan");
}

void recoveryTargetCallback(const geometry_msgs::PoseStampedConstPtr& msg) {
  if (!contact_recovery_enabled_ || route_reset_override_) return;
  if (!have_odom_) {
    ROS_ERROR_THROTTLE(1.0,
                       "[collision recovery] no odometry; reject retreat target");
    return;
  }

  Eigen::Vector3d command_position, command_velocity, command_acceleration;
  double command_yaw, command_yaw_rate;
  currentCommandState(command_position, command_velocity,
                      command_acceleration, command_yaw, command_yaw_rate);
  // Capture the continuously scaled command state first, then transfer
  // exclusive execution to the collision-recovery polynomial.
  resetMissionSpeedClock();
  recovery_target_ << msg->pose.position.x, msg->pose.position.y,
      command_position.z();

  // Do not use one long minimum-jerk curve to both cancel an inward velocity
  // and travel to the retreat target.  Its long duration can carry the vehicle
  // farther into the pane before reversing. First execute a short C2 braking
  // segment, then a zero-state monotonic normal retreat.
  double brake_duration = std::max(
      0.35, std::min(1.20,
          1.6 * command_velocity.norm() /
              std::max(0.05, direct_motion_max_acc_)));
  Eigen::Vector3d brake_target;
  for (int iteration = 0; iteration < 6; ++iteration) {
    brake_target = command_position +
        0.5 * brake_duration * command_velocity +
        (brake_duration * brake_duration / 12.0) * command_acceleration;
    initializeQuinticMotion(
        recovery_brake_motion_, command_position, command_velocity,
        command_acceleration, brake_target, command_yaw, command_yaw_rate,
        command_yaw + 0.5 * brake_duration * command_yaw_rate,
        brake_duration);

    double peak_acc = 0.0;
    for (int sample = 0; sample <= 100; ++sample) {
      Eigen::Vector3d p, v, a;
      evaluateQuintic(
          recovery_brake_motion_.position_coeff,
          brake_duration * static_cast<double>(sample) / 100.0,
          p, v, a);
      peak_acc = std::max(peak_acc, a.norm());
    }
    const double scale =
        sqrt(peak_acc / std::max(0.05, direct_motion_max_acc_));
    if (!std::isfinite(scale) || scale <= 1.001) break;
    brake_duration *= std::min(1.5, 1.03 * scale);
  }
  brake_target = command_position +
      0.5 * brake_duration * command_velocity +
      (brake_duration * brake_duration / 12.0) * command_acceleration;
  initializeQuinticMotion(
      recovery_brake_motion_, command_position, command_velocity,
      command_acceleration, brake_target, command_yaw, command_yaw_rate,
      command_yaw + 0.5 * brake_duration * command_yaw_rate,
      brake_duration);

  const double retreat_distance = (recovery_target_ - brake_target).norm();
  const double retreat_duration = std::max(
      0.8, 1.875 * retreat_distance /
               std::max(0.02, contact_recovery_speed_));
  initializeQuinticMotion(
      recovery_motion_, brake_target, Eigen::Vector3d::Zero(),
      Eigen::Vector3d::Zero(), recovery_target_,
      recovery_brake_motion_.target_yaw, 0.0, command_yaw,
      retreat_duration);
  recovery_start_time_ = ros::Time::now();
  recovery_total_duration_ = brake_duration + retreat_duration;

  Eigen::Vector3d outward = recovery_target_ - command_position;
  outward.z() = 0.0;
  if (outward.norm() > 1e-6) outward.normalize();
  const double inward_brake_displacement = std::min(
      0.0, (brake_target - command_position).dot(outward));
  // A true-glass detection interrupts the active touch immediately.  Recovery
  // now has exclusive command priority until a post-retreat plan is received.
  active_touch_override_ = false;
  active_touch_moving_ = false;
  touch_waiting_for_new_plan_ = false;
  recovery_override_ = true;
  recovery_moving_ = true;
  recovery_waiting_for_new_plan_ = false;
  ROS_WARN("[collision recovery] C2 brake %.2f s (inward %.3f m), then "
           "monotonic retreat %.3f m at <= %.2f m/s",
           brake_duration, -inward_brake_displacement, retreat_distance,
           contact_recovery_speed_);
}

void recoveryDoneCallback(const std_msgs::EmptyConstPtr&) {
  if (!contact_recovery_enabled_ || !recovery_override_) return;
  // As above, do not truncate the direct polynomial.  It is already close to
  // rest here and will hold its endpoint if the planner needs more time.
  recovery_waiting_for_new_plan_ = true;
  recovery_done_time_ = ros::Time::now();
  ROS_INFO("[collision recovery] safe separation confirmed; hold retreat point until new A* trajectory");
}

void routeResetCallback(const geometry_msgs::PoseStampedConstPtr& msg) {
  route_reset_target_ << msg->pose.position.x, msg->pose.position.y,
      msg->pose.position.z;
  if (!route_reset_target_.allFinite() || route_reset_target_.z() <= 0.0) {
    ROS_ERROR("[routes] reject invalid route reset target");
    return;
  }

  // A route boundary supersedes every previous movement mode. In particular,
  // a late recovery/touch callback from the preceding route must not move the
  // vehicle after the simulator has reset its state.
  receive_traj_ = false;
  recovery_override_ = false;
  recovery_moving_ = false;
  recovery_waiting_for_new_plan_ = false;
  active_touch_override_ = false;
  active_touch_moving_ = false;
  touch_waiting_for_new_plan_ = false;
  route_reset_override_ = true;
  route_reset_waiting_for_new_plan_ = false;
  resetMissionSpeedClock();
  traj_cmd_.clear();
  ROS_WARN("[routes] holding reset pose (%.2f, %.2f, %.2f)",
           route_reset_target_.x(), route_reset_target_.y(),
           route_reset_target_.z());
}

void routeResetDoneCallback(const std_msgs::EmptyConstPtr&) {
  if (!route_reset_override_) return;
  route_reset_waiting_for_new_plan_ = true;
  route_reset_done_time_ = ros::Time::now();
  ROS_INFO("[routes] reset acknowledged; waiting for a fresh route B-spline");
}

void replanCallback(std_msgs::Empty msg) {
  /* reset duration */
  const double time_out = 0.01;
  ros::Time time_now = ros::Time::now();
  const double current_trajectory_time = mission_speed_clock_active_
      ? mission_virtual_time_
      : (time_now - start_time_).toSec();
  double t_stop = current_trajectory_time + time_out;
  traj_duration_ = min(t_stop, traj_duration_);
}

void newCallback(std_msgs::Empty msg) {
  traj_cmd_.clear();
  traj_real_.clear();
}

void odomCallbck(const nav_msgs::Odometry& msg) {
  if (msg.child_frame_id == "X" || msg.child_frame_id == "O") return;

  odom = msg;
  have_odom_ = true;

  traj_real_.push_back(
      Eigen::Vector3d(odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z));

  if (traj_real_.size() > 10000) traj_real_.erase(traj_real_.begin(), traj_real_.begin() + 1000);
}

void visCallback(const ros::TimerEvent& e) {
  // displayTrajWithColor(traj_real_, 0.03, Eigen::Vector4d(0.925, 0.054, 0.964,
  // 1),
  //                      1);

  displayTrajWithColor(traj_cmd_, 0.05, Eigen::Vector4d(0, 1, 0, 1), 2);
}

void cmdCallback(const ros::TimerEvent& e) {
  /* no publishing before receive traj_ */
  if (!receive_traj_ && !recovery_override_ && !active_touch_override_ &&
      !route_reset_override_) return;

  ros::Time time_now = ros::Time::now();
  double t_cur = (time_now - start_time_).toSec();
  double execution_time_scale = 1.0;
  double execution_scale_rate = 0.0;
  if (mission_speed_clock_active_ && !route_reset_override_ &&
      !recovery_override_ && !active_touch_override_) {
    updateMissionSpeedClock(time_now);
    t_cur = mission_virtual_time_;
    execution_time_scale = mission_time_scale_;
    execution_scale_rate = mission_scale_rate_;
  }

  Eigen::Vector3d pos, vel, acc, pos_f;
  double yaw, yawdot;

  if (route_reset_override_) {
    pos = route_reset_target_;
    vel.setZero();
    acc.setZero();
    pos_f = pos;
    yaw = last_yaw_;
    yawdot = 0.0;
  } else if (recovery_override_) {
    const double elapsed = (time_now - recovery_start_time_).toSec();
    if (recovery_moving_ && elapsed < recovery_brake_motion_.duration) {
      const double sample_time =
          std::max(0.0, std::min(elapsed,
                                 recovery_brake_motion_.duration));
      evaluateQuintic(recovery_brake_motion_.position_coeff, sample_time,
                      pos, vel, acc);
      evaluateYaw(recovery_brake_motion_, sample_time, yaw, yawdot);
    } else {
      const double retreat_elapsed =
          elapsed - recovery_brake_motion_.duration;
      const double sample_time = recovery_moving_
          ? std::max(0.0, std::min(retreat_elapsed,
                                   recovery_motion_.duration))
          : recovery_motion_.duration;
      evaluateQuintic(recovery_motion_.position_coeff, sample_time,
                      pos, vel, acc);
      evaluateYaw(recovery_motion_, sample_time, yaw, yawdot);
    }
    pos_f = recovery_motion_.target;
    if (elapsed >= recovery_total_duration_) recovery_moving_ = false;
  } else if (active_touch_override_) {
    const double elapsed =
        (time_now - active_touch_motion_.start_time).toSec();
    const double sample_time = active_touch_moving_
        ? std::max(0.0, std::min(elapsed, active_touch_motion_.duration))
        : active_touch_motion_.duration;
    evaluateQuintic(active_touch_motion_.position_coeff, sample_time,
                    pos, vel, acc);
    evaluateYaw(active_touch_motion_, sample_time, yaw, yawdot);
    pos_f = active_touch_motion_.target;
    if (elapsed >= active_touch_motion_.duration) active_touch_moving_ = false;
  } else if (t_cur < traj_duration_ && t_cur >= 0.0) {
    pos = traj_[0].evaluateDeBoorT(t_cur);
    const Eigen::Vector3d nominal_velocity =
        traj_[1].evaluateDeBoorT(t_cur);
    const Eigen::Vector3d nominal_acceleration =
        traj_[2].evaluateDeBoorT(t_cur);
    // Chain rule for p(tau(t)): the B-spline geometry is unchanged. Only its
    // execution clock slows as contact_based approaches a candidate pane.
    vel = nominal_velocity * execution_time_scale;
    acc = nominal_acceleration * execution_time_scale * execution_time_scale +
          nominal_velocity * execution_scale_rate;
    yaw = traj_[3].evaluateDeBoorT(t_cur)[0];
    yawdot = traj_[4].evaluateDeBoorT(t_cur)[0] * execution_time_scale;

    double tf = min(traj_duration_, t_cur + 2.0);
    pos_f = traj_[0].evaluateDeBoorT(tf);

  } else if (t_cur >= traj_duration_) {
    /* hover when finish traj_ */
    pos = traj_[0].evaluateDeBoorT(traj_duration_);
    vel.setZero();
    acc.setZero();
    yaw = traj_[3].evaluateDeBoorT(traj_duration_)[0];
    yawdot = traj_[4].evaluateDeBoorT(traj_duration_)[0];

    pos_f = pos;

  } else {
    // A future-dated B-spline can briefly produce t_cur < 0.  Do not publish
    // an uninitialized command during that interval.
    ROS_WARN_THROTTLE(1.0, "[Traj server]: waiting for trajectory start time");
    return;
  }

  cmd.header.stamp = time_now;
  cmd.header.frame_id = "world";
  cmd.trajectory_flag = quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_READY;
  cmd.trajectory_id = traj_id_;

  cmd.position.x = pos(0);
  cmd.position.y = pos(1);
  cmd.position.z = pos(2);

  cmd.velocity.x = vel(0);
  cmd.velocity.y = vel(1);
  cmd.velocity.z = vel(2);

  cmd.acceleration.x = acc(0);
  cmd.acceleration.y = acc(1);
  cmd.acceleration.z = acc(2);

  cmd.yaw = yaw;
  cmd.yaw_dot = yawdot;

  auto pos_err = pos_f - pos;
  // if (pos_err.norm() > 1e-3) {
  //   cmd.yaw = atan2(pos_err(1), pos_err(0));
  // } else {
  //   cmd.yaw = last_yaw_;
  // }
  // cmd.yaw_dot = 1.0;

  last_yaw_ = cmd.yaw;

  pos_cmd_pub.publish(cmd);
  command_published_ = true;

  // draw cmd

  // drawCmd(pos, vel, 0, Eigen::Vector4d(0, 1, 0, 1));
  // drawCmd(pos, acc, 1, Eigen::Vector4d(0, 0, 1, 1));

  Eigen::Vector3d dir(cos(yaw), sin(yaw), 0.0);
  drawCmd(pos, 2 * dir, 2, Eigen::Vector4d(1, 1, 0, 0.7));
  // drawCmd(pos, pos_err, 3, Eigen::Vector4d(1, 1, 0, 0.7));

  traj_cmd_.push_back(pos);
  if (traj_cmd_.size() > 10000) traj_cmd_.erase(traj_cmd_.begin(), traj_cmd_.begin() + 1000);
}

int main(int argc, char** argv) {
  ros::init(argc, argv, "traj_server");
  ros::NodeHandle node;
  ros::NodeHandle nh("~");

  ros::Subscriber bspline_sub = node.subscribe("planning/bspline", 10, bsplineCallback);
  ros::Subscriber replan_sub = node.subscribe("planning/replan", 10, replanCallback);
  ros::Subscriber new_sub = node.subscribe("planning/new", 10, newCallback);
  ros::Subscriber odom_sub = node.subscribe("/odom_world", 50, odomCallbck);
  ros::Subscriber route_reset_sub = node.subscribe(
      "/route/reset_pose", 1, routeResetCallback);
  ros::Subscriber route_reset_done_sub = node.subscribe(
      "/route/reset_done", 1, routeResetDoneCallback);

  nh.param("contact_recovery/enabled", contact_recovery_enabled_, false);
  nh.param("contact_recovery/speed", contact_recovery_speed_, 0.30);
  nh.param("active_touch/speed", active_touch_speed_, 0.30);
  nh.param("active_touch/max_yaw_rate", active_touch_max_yaw_rate_, 0.60);
  nh.param("direct_motion/max_acc", direct_motion_max_acc_, 0.80);
  nh.param("contact_approach/enabled",
           contact_approach_scaling_enabled_, false);
  nh.param("contact_approach/mission_max_speed", mission_max_speed_, 0.80);
  nh.param("contact_approach/speed", contact_approach_speed_, 0.30);
  nh.param("contact_approach/transition_duration",
           contact_approach_transition_duration_, 0.80);
  contact_recovery_speed_ = std::max(0.02, contact_recovery_speed_);
  active_touch_speed_ = std::max(0.02, active_touch_speed_);
  active_touch_max_yaw_rate_ = std::max(0.05, active_touch_max_yaw_rate_);
  direct_motion_max_acc_ = std::max(0.05, direct_motion_max_acc_);
  mission_max_speed_ = std::max(0.05, mission_max_speed_);
  contact_approach_speed_ =
      std::max(0.02, std::min(mission_max_speed_, contact_approach_speed_));
  contact_approach_slow_scale_ =
      std::max(0.05, std::min(1.0,
          contact_approach_speed_ / mission_max_speed_));
  contact_approach_transition_duration_ =
      std::max(0.20, contact_approach_transition_duration_);
  ros::Subscriber recovery_target_sub;
  ros::Subscriber recovery_done_sub;
  ros::Subscriber active_touch_target_sub;
  ros::Subscriber active_touch_done_sub;
  ros::Subscriber contact_approach_slowdown_sub;
  if (contact_recovery_enabled_) {
    recovery_target_sub = node.subscribe(
        "/collision_recovery/retreat_target", 1, recoveryTargetCallback);
    recovery_done_sub = node.subscribe(
        "/collision_recovery/retreat_done", 1, recoveryDoneCallback);
    active_touch_target_sub = node.subscribe(
        "/active_touch/target", 1, activeTouchTargetCallback);
    active_touch_done_sub = node.subscribe(
        "/active_touch/done", 1, activeTouchDoneCallback);
    ROS_WARN("[collision recovery] traj_server direct override enabled");
  }
  if (contact_approach_scaling_enabled_) {
    contact_approach_slowdown_sub = node.subscribe(
        "/contact_based/slowdown", 1, contactApproachSlowdownCallback);
    ROS_WARN("[contact approach] slowdown enabled: mission %.2f m/s -> "
             "contact %.2f m/s (scale %.3f, transition %.2f s)",
             mission_max_speed_, contact_approach_speed_,
             contact_approach_slow_scale_,
             contact_approach_transition_duration_);
  }

  cmd_vis_pub = node.advertise<visualization_msgs::Marker>("planning/position_cmd_vis", 10);
  pos_cmd_pub = node.advertise<quadrotor_msgs::PositionCommand>("/position_cmd", 50);
  traj_pub = node.advertise<visualization_msgs::Marker>("planning/travel_traj", 10);

  ros::Timer cmd_timer = node.createTimer(ros::Duration(0.01), cmdCallback);
  ros::Timer vis_timer = node.createTimer(ros::Duration(0.25), visCallback);

  /* control parameter */
  cmd.kx[0] = pos_gain[0];
  cmd.kx[1] = pos_gain[1];
  cmd.kx[2] = pos_gain[2];

  cmd.kv[0] = vel_gain[0];
  cmd.kv[1] = vel_gain[1];
  cmd.kv[2] = vel_gain[2];

  nh.param("traj_server/time_forward", time_forward_, -1.0);
  last_yaw_ = 0.0;

  ros::Duration(1.0).sleep();

  ROS_WARN("[Traj server]: ready.");

  ros::spin();

  return 0;
}
