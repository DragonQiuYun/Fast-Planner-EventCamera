#include <bspline/non_uniform_bspline.h>
#include <geometry_msgs/PoseStamped.h>
#include <nav_msgs/Odometry.h>
#include <nav_msgs/Path.h>
#include <plan_manage/Bspline.h>
#include <quadrotor_msgs/PositionCommand.h>
#include <ros/ros.h>
#include <std_msgs/Bool.h>
#include <std_msgs/Empty.h>
#include <std_msgs/Header.h>
#include <std_msgs/Int32.h>
#include <std_msgs/String.h>
#include <visualization_msgs/MarkerArray.h>

#include <Eigen/Eigen>
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using fast_planner::NonUniformBspline;

struct Target {
  double x;
  double y;
  double z;
};

struct RouteDefinition {
  int id;
  Target start;
  Target goal;
};

struct CandidateSurface {
  int id;
  Eigen::Vector3d center;
  double width;
  double thickness;
  double height;
  double yaw;
  bool is_real_glass;
  bool resolved;
};

class Fig7GoalRunner {
 public:
  explicit Fig7GoalRunner(ros::NodeHandle& private_nh) : nh_(private_nh) {
    nh_.param<std::string>("method", method_, "proposed");
    nh_.param("route_id", route_selection_, 0);
    if (route_selection_ < 0 || route_selection_ > 3) {
      ROS_WARN("Unknown route_id=%d; using 0 (run all routes)",
               route_selection_);
      route_selection_ = 0;
    }
    nh_.param("start_delay", start_delay_, 4.0);
    nh_.param("initial_hover_tolerance", initial_hover_tolerance_, 0.10);
    nh_.param("initial_hover_speed", initial_hover_speed_, 0.15);
    nh_.param("initial_hover_stable_time", initial_hover_stable_time_, 0.60);
    nh_.param("goal_tolerance", goal_tolerance_, 0.45);
    nh_.param("touch_ready_distance", touch_ready_distance_, 1.0);
    nh_.param("touch_end_distance", touch_end_distance_, 1.0);
    nh_.param("touch_speed", touch_speed_, 0.2);
    nh_.param("inline_touch_slowdown_distance",
              inline_touch_slowdown_distance_, 1.5);
    nh_.param("touch_handoff_speed", touch_handoff_speed_, 0.08);
    nh_.param("touch_handoff_stable_time", touch_handoff_stable_time_, 0.35);
    nh_.param("touch_ready_tolerance", touch_ready_tolerance_, 0.12);
    nh_.param("passive_retreat_distance", passive_retreat_distance_, 0.75);
    nh_.param("passive_retreat_speed", passive_retreat_speed_, 0.12);
    nh_.param("passive_release_distance", passive_release_distance_, 0.60);
    nh_.param("drone_collision_box_size", drone_collision_box_size_, 1.0);
    nh_.param<std::string>("odom_topic", odom_topic_, "/visual_slam/odom");
    nh_.param("random_seed", random_seed_, 7);
    nh_.param("start_x_min", start_x_min_, 5.8);
    nh_.param("start_x_max", start_x_max_, 6.4);
    nh_.param("start_y_min", start_y_min_, -6.4);
    nh_.param("start_y_max", start_y_max_, -5.8);
    // Top-view upper-right corner: positive x and positive y.  Keep roughly
    // one metre of clearance from the outer wall and its inflated volume.
    nh_.param("goal_x_min", goal_x_min_, 6.4);
    nh_.param("goal_x_max", goal_x_max_, 6.9);
    nh_.param("goal_y_min", goal_y_min_, 6.4);
    nh_.param("goal_y_max", goal_y_max_, 6.9);
    double route2_start_x, route2_start_y, route2_goal_x, route2_goal_y;
    double route3_start_x, route3_start_y, route3_goal_x, route3_goal_y;
    // Keep deterministic routes at voxel centers rather than exactly on the
    // 0.10/0.20 m grid boundaries. The visible displacement is only 5 cm.
    nh_.param("route2_start_x", route2_start_x, 4.65);
    nh_.param("route2_start_y", route2_start_y, -6.15);
    nh_.param("route2_goal_x", route2_goal_x, 0.05);
    nh_.param("route2_goal_y", route2_goal_y, 6.25);
    nh_.param("route3_start_x", route3_start_x, 1.85);
    nh_.param("route3_start_y", route3_start_y, -6.15);
    nh_.param("route3_goal_x", route3_goal_x, -6.45);
    nh_.param("route3_goal_y", route3_goal_y, 6.25);

    // The simulator consumes the first two values from the same generator,
    // keeping its actual start identical to the runner's recorded start.
    std::mt19937 generator(static_cast<unsigned int>(random_seed_));
    std::uniform_real_distribution<double> start_x_distribution(
        std::min(start_x_min_, start_x_max_), std::max(start_x_min_, start_x_max_));
    std::uniform_real_distribution<double> start_y_distribution(
        std::min(start_y_min_, start_y_max_), std::max(start_y_min_, start_y_max_));
    std::uniform_real_distribution<double> goal_x_distribution(
        std::min(goal_x_min_, goal_x_max_), std::max(goal_x_min_, goal_x_max_));
    std::uniform_real_distribution<double> goal_y_distribution(
        std::min(goal_y_min_, goal_y_max_), std::max(goal_y_min_, goal_y_max_));
    const RouteDefinition all_routes[3] = {
        {1,
         {start_x_distribution(generator), start_y_distribution(generator), 1.0},
         {goal_x_distribution(generator), goal_y_distribution(generator), 1.0}},
        {2, {route2_start_x, route2_start_y, 1.0},
            {route2_goal_x, route2_goal_y, 1.0}},
        {3, {route3_start_x, route3_start_y, 1.0},
            {route3_goal_x, route3_goal_y, 1.0}}};

    for (const RouteDefinition& route : all_routes) {
      if (route_selection_ != 0 && route.id != route_selection_) continue;
      routes_.push_back(route);
      route_starts_.push_back(route.start);
      targets_.push_back(route.goal);
      ROS_INFO("[routes] route %d: start=(%.2f, %.2f, %.2f), "
               "goal=(%.2f, %.2f, %.2f)",
               route.id, route.start.x, route.start.y, route.start.z,
               route.goal.x, route.goal.y, route.goal.z);
    }
    sampled_start_ = routes_.front().start;
    state_ = RESETTING_ROUTE;

    goal_pub_ = nh_.advertise<geometry_msgs::PoseStamped>(
        "/move_base_simple/goal", 1, true);
    // Send the very same goal directly to the planning FSM.  This publisher
    // is latched, so planner/runner startup order cannot lose the first goal.
    planner_goal_pub_ = nh_.advertise<nav_msgs::Path>(
        "/waypoint_generator/waypoints", 1, true);
    bootstrap_cmd_pub_ = nh_.advertise<quadrotor_msgs::PositionCommand>(
        "/planning/pos_cmd", 10);
    // Active touch has an execution channel separate from Fast-Planner's
    // mission B-splines.  Otherwise a periodic mission replan can overwrite
    // the touch trajectory while it is approaching the pane.
    // Send only the geometric end condition.  traj_server constructs the
    // action from the exact command state that it is currently publishing,
    // so the mission->touch handoff is continuous in position, velocity and
    // acceleration instead of transferring a spline built from delayed odom.
    touch_target_pub_ = nh_.advertise<geometry_msgs::PoseStamped>(
        "/active_touch/target", 1);
    touch_done_pub_ =
        nh_.advertise<std_msgs::Empty>("/active_touch/done", 1);
    inline_touch_slowdown_pub_ =
        nh_.advertise<std_msgs::Bool>("/active_touch/slowdown", 1, true);
    route_reset_pub_ = nh_.advertise<geometry_msgs::PoseStamped>(
        "/route/reset_pose", 1, true);
    route_reset_done_pub_ = nh_.advertise<std_msgs::Empty>(
        "/route/reset_done", 1);
    active_candidate_pub_ =
        nh_.advertise<std_msgs::Int32>("/fig7/active_candidate", 1, true);
    geometric_detector_enabled_ =
        method_ == "contact_based" || method_ == "proposed";
    if (geometric_detector_enabled_) {
      geometric_collision_request_pub_ = nh_.advertise<std_msgs::Int32>(
          "/fig7/geometric_collision_request", 10);
      passive_retreat_target_pub_ = nh_.advertise<geometry_msgs::PoseStamped>(
          "/collision_recovery/retreat_target", 1);
      passive_retreat_done_pub_ = nh_.advertise<std_msgs::Empty>(
          "/collision_recovery/retreat_done", 1);
      ROS_WARN("[%s] RUNNER GEOMETRIC DETECTOR ENABLED: "
               "%.2f m virtual cube, odometry=%s; no map-side/physical "
               "collision trigger",
               method_.c_str(), drone_collision_box_size_, odom_topic_.c_str());
    }
    replan_pub_ = nh_.advertise<std_msgs::Empty>("/planning/replan", 10);
    planning_pause_pub_ =
        nh_.advertise<std_msgs::Bool>("/fig7/planning_pause", 1, true);
    marker_pub_ = nh_.advertise<visualization_msgs::MarkerArray>(
        "/fig7/benchmark", 1, true);
    summary_pub_ =
        nh_.advertise<std_msgs::String>("/fig7/summary", 1, true);

    odom_sub_ = nh_.subscribe(odom_topic_, 50,
                              &Fig7GoalRunner::odomCallback, this);
    route_reset_applied_sub_ = nh_.subscribe(
        "/route/reset_applied", 1,
        &Fig7GoalRunner::routeResetAppliedCallback, this);
    route_map_ready_sub_ = nh_.subscribe(
        "/route/map_ready", 1,
        &Fig7GoalRunner::routeMapReadyCallback, this);
    semantic_map_ready_sub_ = nh_.subscribe(
        "/fig7/replan_request", 10,
        &Fig7GoalRunner::semanticMapReadyCallback, this);
    contact_sub_ = nh_.subscribe("/fig7/contact_count", 1,
                                 &Fig7GoalRunner::contactCallback, this);
    touch_sub_ = nh_.subscribe("/fig7/touch_count", 1,
                               &Fig7GoalRunner::touchCallback, this);
    if (method_ == "contact_based" || method_ == "proposed") {
      candidate_sub_ = nh_.subscribe("/map_generator/glass", 1,
                                     &Fig7GoalRunner::candidateCallback, this);
    }
    if (method_ == "contact_based") {
      passive_contact_event_sub_ = nh_.subscribe(
          "/fig7/passive_contact_event", 10,
          &Fig7GoalRunner::passiveContactEventCallback, this);
    } else if (method_ == "proposed") {
      resolution_sub_ = nh_.subscribe("/fig7/resolution_event", 10,
                                      &Fig7GoalRunner::resolutionCallback, this);
      bspline_sub_ = nh_.subscribe("/planning/bspline", 10,
                                   &Fig7GoalRunner::bsplineCallback, this);
    }
    timer_ = nh_.createTimer(ros::Duration(0.1),
                             &Fig7GoalRunner::timerCallback, this);
    node_start_time_ = ros::Time::now();
    route_reset_enter_time_ = node_start_time_;
    clearActiveCandidate();
    publishPlanningPause(true);
  }

 private:
  enum ExecutionState {
    RESETTING_ROUTE,
    FOLLOW_MISSION,
    SETTLE_FOR_READY,
    GO_TO_READY,
    EXECUTE_TOUCH,
    STOP_AFTER_CONTACT,
    RETURN_TO_READY,
    PASSIVE_RETREAT,
    COMPLETE
  };

  void contactCallback(const std_msgs::Int32ConstPtr& msg) {
    contact_count_ = msg->data;
  }

  void touchCallback(const std_msgs::Int32ConstPtr& msg) {
    touch_count_ = msg->data;
  }

  void routeResetAppliedCallback(const std_msgs::EmptyConstPtr&) {
    if (state_ != RESETTING_ROUTE || !route_reset_sent_) return;
    route_reset_applied_ = true;
    ROS_INFO("[routes] simulator acknowledged route %d state reset",
             routes_[current_target_].id);
  }

  void routeMapReadyCallback(const std_msgs::EmptyConstPtr&) {
    if (state_ != RESETTING_ROUTE || !route_reset_sent_) return;
    route_map_ready_ = true;
    ROS_INFO("[routes] map/ESDF ready for route %d",
             routes_[current_target_].id);
  }

  void semanticMapReadyCallback(const std_msgs::EmptyConstPtr&) {
    if (state_ != PASSIVE_RETREAT || active_candidate_id_ < 0) return;
    semantic_map_ready_ = true;
    ROS_INFO("[%s] candidate %d occupancy/ESDF commit acknowledged",
             method_.c_str(), active_candidate_id_);
  }

  void passiveContactEventCallback(const std_msgs::Int32ConstPtr& msg) {
    if (method_ != "contact_based") return;
    // The runner-owned odometry detector may already have started this exact
    // recovery before the map node acknowledges and records the patch.
    if (state_ == PASSIVE_RETREAT && active_candidate_id_ == msg->data) return;
    if (state_ != FOLLOW_MISSION) return;
    pending_passive_candidate_id_ = msg->data;
    // Candidate markers and odometry are delivered independently.  Start now
    // when both are ready; otherwise the timer retries without losing the
    // contact event.
    if (have_odom_ && state_ == FOLLOW_MISSION &&
        candidates_.count(pending_passive_candidate_id_) != 0)
      beginPassiveRetreat(pending_passive_candidate_id_);
  }

  void odomCallback(const nav_msgs::OdometryConstPtr& msg) {
    current_ = {msg->pose.pose.position.x, msg->pose.pose.position.y,
                msg->pose.pose.position.z};
    const geometry_msgs::Quaternion& orientation = msg->pose.pose.orientation;
    current_yaw_ = atan2(
        2.0 * (orientation.w * orientation.z +
               orientation.x * orientation.y),
        1.0 - 2.0 * (orientation.y * orientation.y +
                     orientation.z * orientation.z));
    current_speed_ = std::sqrt(
        std::pow(msg->twist.twist.linear.x, 2) +
        std::pow(msg->twist.twist.linear.y, 2) +
        std::pow(msg->twist.twist.linear.z, 2));

    if (have_odom_ && state_ != RESETTING_ROUTE && goal_sent_) {
      const double step = distance(current_, previous_);
      if (step > 0.025 && step < 1.0) {
        current_route_length_ += step;
        path_points_.push_back(toPoint(current_));
        previous_ = current_;
      }
    } else {
      // Route starts are explicit benchmark inputs.  During a reset, do not
      // connect the preceding route or the simulator's transient pose to the
      // next retained path.
      previous_ = current_;
      if (!have_odom_) {
        have_odom_ = true;
        ROS_INFO("[routes] first odometry=(%.3f, %.3f, %.3f) on %s; "
                 "requested route start=(%.3f, %.3f, %.3f)",
                 current_.x, current_.y, current_.z, odom_topic_.c_str(),
                 sampled_start_.x, sampled_start_.y, sampled_start_.z);
      }
    }

    // This is the primary contact detector. Running it directly in the
    // ground-truth odometry callback lets us stop the old spline immediately,
    // without waiting for the map generator's comparatively heavy cloud loop.
    if (geometric_detector_enabled_) detectGeometricGlassCollision();
  }

  void candidateCallback(const visualization_msgs::MarkerArrayConstPtr& msg) {
    for (const visualization_msgs::Marker& marker : msg->markers) {
      if (marker.ns != "true_glass_candidates" &&
          marker.ns != "false_positive_candidates")
        continue;
      CandidateSurface candidate;
      candidate.id = marker.id;
      candidate.center = Eigen::Vector3d(marker.pose.position.x,
                                         marker.pose.position.y,
                                         marker.pose.position.z);
      candidate.width = marker.scale.x;
      candidate.thickness = marker.scale.y;
      candidate.height = marker.scale.z;
      candidate.yaw = 2.0 * atan2(marker.pose.orientation.z,
                                  marker.pose.orientation.w);
      candidate.is_real_glass = marker.ns == "true_glass_candidates";
      candidate.resolved = marker.text == "resolved";
      candidates_[candidate.id] = candidate;
      if (candidate.resolved) resolved_candidates_.insert(candidate.id);
    }
    if (geometric_detector_enabled_ && !detector_candidates_logged_) {
      size_t real_count = 0;
      for (const auto& entry : candidates_)
        if (entry.second.is_real_glass) ++real_count;
      if (real_count > 0) {
        detector_candidates_logged_ = true;
        ROS_WARN("[%s] detector armed with %zu real glass "
                 "surfaces from /map_generator/glass",
                 method_.c_str(), real_count);
      }
    }
  }

  bool vehicleCubeIntersectsCandidate(
      const CandidateSurface& candidate) const {
    const double c = cos(candidate.yaw);
    const double s = sin(candidate.yaw);
    const Eigen::Vector2d tangent(c, s);
    const Eigen::Vector2d normal(-s, c);
    const Eigen::Vector2d delta(current_.x - candidate.center.x(),
                                current_.y - candidate.center.y());
    const double vehicle_half = 0.5 * drone_collision_box_size_;
    const double glass_half_width = 0.5 * candidate.width;
    const double glass_half_thickness = 0.5 * candidate.thickness;
    const Eigen::Vector2d axes[4] = {
        Eigen::Vector2d::UnitX(), Eigen::Vector2d::UnitY(), tangent, normal};

    for (const Eigen::Vector2d& axis : axes) {
      const double vehicle_projection =
          vehicle_half * (fabs(axis.x()) + fabs(axis.y()));
      const double glass_projection =
          glass_half_width * fabs(tangent.dot(axis)) +
          glass_half_thickness * fabs(normal.dot(axis));
      if (fabs(delta.dot(axis)) > vehicle_projection + glass_projection)
        return false;
    }

    return current_.z + vehicle_half >=
               candidate.center.z() - 0.5 * candidate.height &&
           current_.z - vehicle_half <=
               candidate.center.z() + 0.5 * candidate.height;
  }

  void detectGeometricGlassCollision() {
    if (!geometric_detector_enabled_ || !have_odom_ || !goal_sent_) return;
    const bool passive_detection =
        method_ == "contact_based" && state_ == FOLLOW_MISSION;
    const bool active_detection =
        method_ == "proposed" && state_ == EXECUTE_TOUCH &&
        active_candidate_id_ >= 0;
    if (!passive_detection && !active_detection) return;

    for (const auto& entry : candidates_) {
      const CandidateSurface& candidate = entry.second;
      if (!candidate.is_real_glass || candidate.resolved) continue;
      if (active_detection && candidate.id != active_candidate_id_) continue;
      if (resolved_candidates_.count(candidate.id) != 0) continue;
      if (!vehicleCubeIntersectsCandidate(candidate)) continue;

      const Eigen::Vector3d normal(-sin(candidate.yaw), cos(candidate.yaw), 0.0);
      const double normal_distance =
          fabs((toEigen(current_) - candidate.center).dot(normal));
      ROS_WARN("[%s detector] candidate %d intersects the virtual "
               "%.2f m cube at center-to-pane distance %.3f m; stopping the "
               "mission spline now",
               method_.c_str(), candidate.id, drone_collision_box_size_,
               normal_distance);

      // Take execution control first. Contact-based records one local cube;
      // proposed confirms and occupies the whole candidate in one request.
      beginPassiveRetreat(candidate.id);
      std_msgs::Int32 request;
      request.data = candidate.id;
      geometric_collision_request_pub_.publish(request);
      return;
    }
  }

  void bsplineCallback(const plan_manage::BsplineConstPtr& msg) {
    max_traj_id_ = std::max(max_traj_id_, msg->traj_id);
    if (method_ != "proposed" || state_ != FOLLOW_MISSION ||
        msg->pos_pts.size() < 4 || msg->knots.empty())
      return;

    Eigen::MatrixXd control_points(msg->pos_pts.size(), 3);
    for (size_t i = 0; i < msg->pos_pts.size(); ++i) {
      control_points(i, 0) = msg->pos_pts[i].x;
      control_points(i, 1) = msg->pos_pts[i].y;
      control_points(i, 2) = msg->pos_pts[i].z;
    }
    Eigen::VectorXd knots(msg->knots.size());
    for (size_t i = 0; i < msg->knots.size(); ++i) knots(i) = msg->knots[i];

    NonUniformBspline trajectory(control_points, msg->order, 0.1);
    trajectory.setKnot(knots);
    mission_path_.clear();
    const double duration = trajectory.getTimeSum();
    for (double t = 0.0; t < duration; t += 0.05)
      mission_path_.push_back(trajectory.evaluateDeBoorT(t));
    mission_path_.push_back(trajectory.evaluateDeBoorT(duration));
    mission_path_pending_check_ = true;
  }

  void resolutionCallback(const std_msgs::Int32ConstPtr& msg) {
    if (msg->data == 0) return;
    const bool is_real_glass = msg->data > 0;
    const int candidate_id = std::abs(msg->data) - 1;
    resolved_candidates_.insert(candidate_id);
    if (candidate_id != active_candidate_id_) return;

    active_result_received_ = true;
    active_result_is_glass_ = is_real_glass;
    if (is_real_glass && state_ == EXECUTE_TOUCH) {
      std_msgs::Empty stop;
      replan_pub_.publish(stop);
      state_ = STOP_AFTER_CONTACT;
      state_enter_time_ = ros::Time::now();
      ROS_WARN("[Fig7 proposed] candidate %d confirmed: stop and retreat",
               candidate_id);
    } else if (!is_real_glass && inline_touch_active_) {
      ROS_INFO("[proposed] candidate %d invalidated after crossing; "
               "resume the mission from the measured state", candidate_id);
      resumeMission();
    } else if (!is_real_glass) {
      ROS_INFO("[Fig7 proposed] candidate %d invalidated: continue to touch end",
               candidate_id);
    }
  }

  int firstIntersectedCandidate() const {
    if (mission_path_.size() < 2) return -1;
    for (size_t segment = 1; segment < mission_path_.size(); ++segment) {
      const Eigen::Vector3d& p0 = mission_path_[segment - 1];
      const Eigen::Vector3d& p1 = mission_path_[segment];
      for (const auto& entry : candidates_) {
        const CandidateSurface& candidate = entry.second;
        if (resolved_candidates_.count(candidate.id) != 0) continue;
        const Eigen::Vector3d tangent(cos(candidate.yaw), sin(candidate.yaw), 0.0);
        const Eigen::Vector3d normal(-sin(candidate.yaw), cos(candidate.yaw), 0.0);
        const double d0 = (p0 - candidate.center).dot(normal);
        const double d1 = (p1 - candidate.center).dot(normal);
        if (d0 * d1 > 0.0 || fabs(d0 - d1) < 1e-6) continue;
        const double ratio = d0 / (d0 - d1);
        if (ratio < 0.0 || ratio > 1.0) continue;
        const Eigen::Vector3d crossing = p0 + ratio * (p1 - p0);
        const double along = (crossing - candidate.center).dot(tangent);
        if (fabs(along) <= 0.5 * candidate.width &&
            fabs(crossing.z() - candidate.center.z()) <=
                0.5 * candidate.height)
          return candidate.id;
      }
    }
    return -1;
  }

  void beginActiveTouch(const int candidate_id) {
    const CandidateSurface& candidate = candidates_.at(candidate_id);
    Eigen::Vector3d normal(-sin(candidate.yaw), cos(candidate.yaw), 0.0);
    if ((toEigen(current_) - candidate.center).dot(normal) < 0.0) normal = -normal;

    // Keep the current cruise altitude during touch.  The previous fixed pane
    // centre height changed z from 1.00 m to about 1.25 m at every phase
    // transition, adding an unnecessary pitch/roll transient.  Clamp only if
    // the vehicle cube would otherwise miss the pane vertically.
    const double vehicle_half = 0.5 * drone_collision_box_size_;
    const double lowest_touch_z =
        candidate.center.z() - 0.5 * candidate.height + vehicle_half;
    const double highest_touch_z =
        candidate.center.z() + 0.5 * candidate.height - vehicle_half;
    const double touch_z = lowest_touch_z <= highest_touch_z
        ? std::max(lowest_touch_z,
                   std::min(highest_touch_z, current_.z))
        : candidate.center.z();
    // This point is visualization-only in the inline implementation; it marks
    // where time scaling begins and is never submitted as a planning target.
    active_ready_ = {
        candidate.center.x() + inline_touch_slowdown_distance_ * normal.x(),
        candidate.center.y() + inline_touch_slowdown_distance_ * normal.y(),
        touch_z};
    active_end_ = {candidate.center.x() - touch_end_distance_ * normal.x(),
                   candidate.center.y() - touch_end_distance_ * normal.y(), touch_z};
    active_touch_yaw_ = atan2(-normal.y(), -normal.x());
    active_candidate_id_ = candidate_id;
    active_result_received_ = false;
    active_result_is_glass_ = false;
    inline_touch_active_ = true;
    inline_touch_slowdown_requested_ = false;
    inline_touch_plane_center_ = candidate.center;
    inline_touch_normal_ = normal;

    std_msgs::Int32 selected;
    selected.data = candidate_id;
    active_candidate_pub_.publish(selected);

    // Freeze mission replanning, but deliberately do not truncate or replace
    // the B-spline that caused this detection.  The vehicle follows that exact
    // spatial curve through the candidate.  traj_server only changes the rate
    // at which the curve is traversed once the vehicle is close to the pane.
    publishPlanningPause(true);
    publishInlineTouchSlowdown(false);
    state_ = EXECUTE_TOUCH;
    state_enter_time_ = ros::Time::now();
    reached_since_ = ros::Time(0);
    active_touch_timeout_ = 45.0;
    ROS_INFO("[proposed] mission trajectory intersects candidate %d; keep the "
             "same B-spline and start slowing %.2f m before the pane",
             candidate_id, inline_touch_slowdown_distance_);
  }

  void publishInlineTouchSlowdown(const bool enabled) {
    if (method_ != "proposed") return;
    std_msgs::Bool message;
    message.data = enabled;
    inline_touch_slowdown_pub_.publish(message);
    inline_touch_slowdown_requested_ = enabled;
  }

  void publishTouchTrajectory() {
    // Freeze the mission FSM before handing execution to the dedicated touch
    // channel.  The mission target remains stored and is replaced/released in
    // one ordered transition after the touch result is known.
    publishPlanningPause(true);
    geometry_msgs::PoseStamped target;
    target.header.frame_id = "world";
    target.header.stamp = ros::Time::now();
    target.pose.position.x = active_end_.x;
    target.pose.position.y = active_end_.y;
    target.pose.position.z = active_end_.z;
    target.pose.orientation.z = sin(0.5 * active_touch_yaw_);
    target.pose.orientation.w = cos(0.5 * active_touch_yaw_);
    touch_target_pub_.publish(target);

    // A minimum-jerk action has peak speed 1.875*distance/duration.  Keep the
    // watchdog tied to the requested geometry rather than a fixed 20 s value.
    const double action_distance = distance(current_, active_end_);
    active_touch_timeout_ = std::max(
        20.0, 4.0 + 1.875 * action_distance / std::max(0.02, touch_speed_));
    state_ = EXECUTE_TOUCH;
    state_enter_time_ = ros::Time::now();
    ROS_INFO("[proposed] executing state-continuous touch toward candidate %d "
             "at <= %.2f m/s (target z %.3f m)",
             active_candidate_id_, touch_speed_, active_end_.z);
  }

  void publishPlanningPause(const bool paused) {
    std_msgs::Bool message;
    message.data = paused;
    planning_pause_pub_.publish(message);
  }

  void beginPassiveRetreat(const int candidate_id) {
    const CandidateSurface& candidate = candidates_.at(candidate_id);
    Eigen::Vector3d normal(-sin(candidate.yaw), cos(candidate.yaw), 0.0);
    const Eigen::Vector3d position = toEigen(current_);
    if ((position - candidate.center).dot(normal) < 0.0) normal = -normal;

    // Preserve the measured tangential coordinate exactly. The recovery path
    // therefore changes only the pane-normal component and cannot become an
    // unintended sideways navigation target.
    // Move the configured distance from the detected pose itself.  The old
    // implementation interpreted retreat_distance as a target distance from
    // the pane, so a detection at 0.50 m with a 0.75 m setting moved only
    // 0.25 m.  Here the vehicle always performs the full normal retreat.
    const Eigen::Vector3d target = position + passive_retreat_distance_ * normal;
    // A passive recovery is a pure pane-normal motion.  Preserve measured
    // altitude instead of introducing an unrelated vertical target.
    passive_retreat_target_ = {target.x(), target.y(), position.z()};
    passive_retreat_plane_center_ = candidate.center;
    passive_retreat_normal_ = normal;
    const double detected_separation =
        (position - candidate.center).dot(normal);
    passive_required_separation_ = std::max(
        passive_release_distance_,
        detected_separation + passive_retreat_distance_ - 0.05);
    passive_retreat_timeout_ =
        1.875 * passive_retreat_distance_ /
            std::max(0.02, passive_retreat_speed_) +
        3.0;
    active_candidate_id_ = candidate_id;
    pending_passive_candidate_id_ = -1;
    state_ = PASSIVE_RETREAT;
    state_enter_time_ = ros::Time::now();
    reached_since_ = ros::Time(0);
    passive_retreat_retry_count_ = 0;
    semantic_map_ready_ = false;
    last_map_commit_request_time_ = ros::Time::now();

    // Stop the invalid mission spline, freeze Fast-Planner, then let
    // traj_server atomically replace the active-touch command with a
    // state-continuous recovery.  Do not publish active_touch/done here: that
    // would briefly snap an unfinished touch to its endpoint before the
    // recovery callback arrives on the other ROS connection.
    // This is an execution recovery action, not an injected navigation target.
    if (inline_touch_active_) publishInlineTouchSlowdown(false);
    inline_touch_active_ = false;
    publishPlanningPause(true);
    std_msgs::Empty stop;
    replan_pub_.publish(stop);
    publishPassiveRetreatTarget();
    ROS_WARN("[%s] candidate %d: direct %.2f m normal retreat to "
             "(%.2f, %.2f, %.2f), then replan",
             method_.c_str(), candidate_id, passive_retreat_distance_,
             passive_retreat_target_.x, passive_retreat_target_.y,
             passive_retreat_target_.z);
  }

  void publishPassiveRetreatTarget() {
    geometry_msgs::PoseStamped target;
    target.header.frame_id = "world";
    target.header.stamp = ros::Time::now();
    target.pose.position.x = passive_retreat_target_.x;
    target.pose.position.y = passive_retreat_target_.y;
    target.pose.position.z = passive_retreat_target_.z;
    target.pose.orientation.w = 1.0;
    passive_retreat_target_pub_.publish(target);
  }

  void finishPassiveRetreat() {
    const int candidate_id = active_candidate_id_;
    // Ask traj_server to keep the measured safe pose until the next map-aware
    // mission B-spline is received.  This notification precedes unpausing A*.
    std_msgs::Empty done;
    passive_retreat_done_pub_.publish(done);
    clearActiveCandidate();
    inline_touch_active_ = false;
    state_ = FOLLOW_MISSION;
    state_enter_time_ = ros::Time::now();
    reached_since_ = ros::Time(0);
    // Replace a proposed ready-pose target while the planner is still paused.
    // Unpausing first lets the FSM briefly plan from the retreat pose back to
    // the obsolete ready pose, which creates the large transition loops.
    publishMissionGoal();
    publishPlanningPause(false);
    ROS_INFO("[%s] candidate %d: safe separation reached; resume mission A*",
             method_.c_str(), candidate_id);
  }

  bool passiveRetreatSeparatedFor(const double seconds) {
    const double separation =
        (toEigen(current_) - passive_retreat_plane_center_)
            .dot(passive_retreat_normal_);
    // Separation can become true before the direct recovery has settled.
    // Releasing the override there cuts the polynomial and hands a moving,
    // vertically inconsistent state back to Fast-Planner.
    if (separation < passive_required_separation_ ||
        distance(current_, passive_retreat_target_) > 0.08 ||
        current_speed_ > 0.05) {
      reached_since_ = ros::Time(0);
      return false;
    }
    if (reached_since_.isZero()) reached_since_ = ros::Time::now();
    return (ros::Time::now() - reached_since_).toSec() >= seconds;
  }

  void clearActiveCandidate() {
    std_msgs::Int32 clear;
    clear.data = -1;
    active_candidate_pub_.publish(clear);
    active_candidate_id_ = -1;
    active_result_received_ = false;
  }

  void resumeMission() {
    const bool was_inline_touch = inline_touch_active_;
    if (was_inline_touch) publishInlineTouchSlowdown(false);
    inline_touch_active_ = false;
    if (method_ == "proposed" && !was_inline_touch) {
      std_msgs::Empty touch_done;
      touch_done_pub_.publish(touch_done);
    }
    clearActiveCandidate();
    state_ = FOLLOW_MISSION;
    mission_path_pending_check_ = false;
    state_enter_time_ = ros::Time::now();
    // waypointCallback records the real mission target while paused; the
    // following unpause then forces GEN_NEW_TRAJ from measured odometry.
    publishMissionGoal();
    publishPlanningPause(false);
  }

  void publishMissionGoal() {
    if (current_target_ >= targets_.size()) return;
    publishPoseGoal(targets_[current_target_], "mission");
    if (benchmark_start_time_.isZero()) benchmark_start_time_ = ros::Time::now();
    ROS_INFO("[%s] route %d mission goal -> (%.1f, %.1f, %.1f)",
             method_.c_str(), routes_[current_target_].id,
             targets_[current_target_].x, targets_[current_target_].y,
             targets_[current_target_].z);
  }

  void publishPoseGoal(const Target& target, const std::string& label) {
    geometry_msgs::PoseStamped goal;
    goal.header.frame_id = "world";
    goal.header.stamp = ros::Time::now();
    goal.pose.position.x = target.x;
    goal.pose.position.y = target.y;
    goal.pose.position.z = target.z;
    goal.pose.orientation.w = 1.0;
    goal_pub_.publish(goal);

    nav_msgs::Path planner_goal;
    planner_goal.header = goal.header;
    planner_goal.poses.push_back(goal);
    planner_goal_pub_.publish(planner_goal);
    goal_sent_ = true;
    reached_since_ = ros::Time(0);
    ROS_DEBUG("Published %s goal", label.c_str());
  }

  bool reached(const Target& target, const double tolerance) const {
    return distance(current_, target) <= tolerance && current_speed_ <= 0.35;
  }

  bool reachedFor(const Target& target, const double tolerance,
                  const double seconds) {
    return reachedForWithSpeed(target, tolerance, 0.35, seconds);
  }

  bool reachedForWithSpeed(const Target& target, const double tolerance,
                           const double speed_limit,
                           const double seconds) {
    if (distance(current_, target) > tolerance ||
        current_speed_ > speed_limit) {
      reached_since_ = ros::Time(0);
      return false;
    }
    if (reached_since_.isZero()) reached_since_ = ros::Time::now();
    return (ros::Time::now() - reached_since_).toSec() >= seconds;
  }

  bool motionSettledFor(const double seconds) {
    if (current_speed_ > touch_handoff_speed_) {
      reached_since_ = ros::Time(0);
      return false;
    }
    if (reached_since_.isZero()) reached_since_ = ros::Time::now();
    return (ros::Time::now() - reached_since_).toSec() >= seconds;
  }

  void publishHoverCommand(const Target& hold_position,
                           const int64_t trajectory_id) {
    quadrotor_msgs::PositionCommand command;
    command.header.stamp = ros::Time::now();
    command.header.frame_id = "world";
    command.trajectory_flag =
        quadrotor_msgs::PositionCommand::TRAJECTORY_STATUS_READY;
    command.trajectory_id = trajectory_id;
    command.position.x = hold_position.x;
    command.position.y = hold_position.y;
    command.position.z = hold_position.z;
    command.velocity.x = command.velocity.y = command.velocity.z = 0.0;
    command.acceleration.x = command.acceleration.y =
        command.acceleration.z = 0.0;
    command.kx[0] = 5.7;
    command.kx[1] = 5.7;
    command.kx[2] = 6.2;
    command.kv[0] = 3.4;
    command.kv[1] = 3.4;
    command.kv[2] = 4.0;
    command.yaw = 0.0;
    command.yaw_dot = 0.0;
    bootstrap_cmd_pub_.publish(command);
  }

  void publishBootstrapHover() {
    publishHoverCommand(sampled_start_, 0);
  }

  void publishRouteResetPose() {
    geometry_msgs::PoseStamped reset;
    reset.header.frame_id = "world";
    reset.header.stamp = ros::Time::now();
    reset.pose.position.x = sampled_start_.x;
    reset.pose.position.y = sampled_start_.y;
    reset.pose.position.z = sampled_start_.z;
    reset.pose.orientation.w = 1.0;
    route_reset_pub_.publish(reset);
    route_reset_sent_ = true;
    ROS_WARN("[routes] positioning vehicle at route %d start "
             "(%.2f, %.2f, %.2f)",
             routes_[current_target_].id, sampled_start_.x,
             sampled_start_.y, sampled_start_.z);
  }

  void startCurrentRoute() {
    path_points_.clear();
    path_points_.push_back(toPoint(current_));
    previous_ = current_;
    current_route_length_ = 0.0;
    route_start_touch_count_ = touch_count_;
    route_start_contact_count_ = contact_count_;
    route_start_time_ = ros::Time::now();
    initial_hover_stable_since_ = ros::Time(0);
    route_reset_sent_ = false;
    state_ = FOLLOW_MISSION;
    state_enter_time_ = ros::Time::now();

    // Store the selected mission target while the FSM is paused.  The route
    // reset override remains at the measured start until the first fresh
    // B-spline is received.
    publishMissionGoal();
    std_msgs::Empty reset_done;
    route_reset_done_pub_.publish(reset_done);
    publishPlanningPause(false);
    ROS_WARN("[routes] route %d/%zu started", routes_[current_target_].id,
             routes_.size());
  }

  void beginRouteReset() {
    sampled_start_ = routes_[current_target_].start;
    goal_sent_ = false;
    mission_path_.clear();
    mission_path_pending_check_ = false;
    pending_passive_candidate_id_ = -1;
    reached_since_ = ros::Time(0);
    initial_hover_stable_since_ = ros::Time(0);
    state_ = RESETTING_ROUTE;
    state_enter_time_ = ros::Time::now();
    route_reset_enter_time_ = state_enter_time_;
    route_reset_sent_ = false;
    route_reset_applied_ = false;
    route_map_ready_ = false;
    if (inline_touch_active_) publishInlineTouchSlowdown(false);
    inline_touch_active_ = false;
    clearActiveCandidate();
    publishPlanningPause(true);
    std_msgs::Empty stop;
    replan_pub_.publish(stop);
    if (method_ == "proposed") touch_done_pub_.publish(stop);
    publishRouteResetPose();
  }

  void completeCurrentRoute() {
    const Target last_recorded = path_points_.empty()
        ? current_
        : Target{path_points_.back().x, path_points_.back().y,
                 path_points_.back().z};
    if (path_points_.empty() || distance(current_, last_recorded) > 0.01)
      path_points_.push_back(toPoint(current_));
    completed_paths_.push_back(path_points_);
    completed_route_ids_.push_back(routes_[current_target_].id);
    completed_route_lengths_.push_back(current_route_length_);
    total_path_length_ += current_route_length_;

    const double route_duration =
        (ros::Time::now() - route_start_time_).toSec();
    ROS_WARN("[routes RESULT] route=%d, duration=%.1f s, path=%.2f m, "
             "touches=%d, contacts=%d",
             routes_[current_target_].id, route_duration,
             current_route_length_, touch_count_ - route_start_touch_count_,
             contact_count_ - route_start_contact_count_);
    path_points_.clear();
    ++current_target_;
    if (current_target_ >= routes_.size())
      finishBenchmark();
    else
      beginRouteReset();
  }

  bool initialHoverStable() {
    const double position_error = distance(current_, sampled_start_);
    if (position_error > initial_hover_tolerance_ ||
        current_speed_ > initial_hover_speed_) {
      initial_hover_stable_since_ = ros::Time(0);
      return false;
    }
    if (initial_hover_stable_since_.isZero())
      initial_hover_stable_since_ = ros::Time::now();
    return (ros::Time::now() - initial_hover_stable_since_).toSec() >=
           initial_hover_stable_time_;
  }

  void publishFinalHover() {
    if (!targets_.empty())
      publishHoverCommand(targets_.back(), max_traj_id_ + 1);
  }

  void finishBenchmark() {
    if (inline_touch_active_) publishInlineTouchSlowdown(false);
    inline_touch_active_ = false;
    state_ = COMPLETE;
    // Explicitly hold the terminal position after the benchmark.  This keeps
    // completion independent of the last B-spline/controller timeout and
    // prevents the simulated vehicle from returning to the origin.
    publishFinalHover();
    const double elapsed = (ros::Time::now() - benchmark_start_time_).toSec();
    std::ostringstream stream;
    stream << "method=" << method_ << ", routes=" << routes_.size()
           << ", duration=" << std::fixed << std::setprecision(1) << elapsed
           << " s, total_path=" << total_path_length_
           << " m, touches=" << touch_count_
           << ", detected_collisions=" << contact_count_;
    for (size_t i = 0; i < completed_route_ids_.size(); ++i)
      stream << ", route" << completed_route_ids_[i] << "="
             << completed_route_lengths_[i] << " m";
    std_msgs::String result;
    result.data = stream.str();
    summary_pub_.publish(result);
    ROS_WARN("[Fig7 RESULT] %s", result.data.c_str());
  }

  void timerCallback(const ros::TimerEvent&) {
    if (!have_odom_) return;

    if (state_ == COMPLETE) {
      publishFinalHover();
      publishMarkers();
      return;
    }

    if (state_ == RESETTING_ROUTE) {
      publishBootstrapHover();
      const double reset_error = distance(current_, sampled_start_);
      if (!route_reset_sent_)
        publishRouteResetPose();

      // The simulator teleporter and traj_server hold override must both be
      // connected before a route can start.
      if (route_reset_pub_.getNumSubscribers() < 2) {
        ROS_ERROR_THROTTLE(
            1.0, "[routes] waiting for simulator/traj_server reset subscribers");
        publishMarkers();
        return;
      }
      if (route_reset_done_pub_.getNumSubscribers() == 0) {
        ROS_ERROR_THROTTLE(
            1.0, "[routes] waiting for traj_server reset acknowledgement subscriber");
        publishMarkers();
        return;
      }
      if (!route_reset_applied_) {
        ROS_WARN_THROTTLE(
            1.0, "[routes] waiting for simulator route-reset acknowledgement");
        publishMarkers();
        return;
      }
      if (!route_map_ready_) {
        ROS_WARN_THROTTLE(
            1.0, "[routes] waiting for route-local map/ESDF refresh");
        publishMarkers();
        return;
      }
      if (geometric_detector_enabled_ &&
          passive_retreat_target_pub_.getNumSubscribers() == 0) {
        ROS_ERROR_THROTTLE(
            1.0,
            "[%s] waiting for traj_server geometric-recovery subscriber; route held",
            method_.c_str());
        publishMarkers();
        return;
      }
      if (geometric_detector_enabled_ && !detector_candidates_logged_) {
        ROS_WARN_THROTTLE(1.0,
                          "[%s] waiting for real-glass geometry; route held",
                          method_.c_str());
        publishMarkers();
        return;
      }

      if ((ros::Time::now() - route_reset_enter_time_).toSec() >= start_delay_ &&
          initialHoverStable()) {
        startCurrentRoute();
      } else {
        ROS_WARN_THROTTLE(
            1.0,
            "[routes] waiting for route %d start (%.2f, %.2f, %.2f); "
            "current (%.2f, %.2f, %.2f), error %.3f m, speed %.3f m/s",
            routes_[current_target_].id, sampled_start_.x, sampled_start_.y,
            sampled_start_.z, current_.x, current_.y, current_.z,
            reset_error, current_speed_);
      }
      publishMarkers();
      return;
    }

    if (method_ == "proposed" && state_ == FOLLOW_MISSION &&
        mission_path_pending_check_ && !candidates_.empty()) {
      mission_path_pending_check_ = false;
      const int candidate_id = firstIntersectedCandidate();
      if (candidate_id >= 0) beginActiveTouch(candidate_id);
    }

    if (method_ == "contact_based" && state_ == FOLLOW_MISSION &&
        pending_passive_candidate_id_ >= 0 &&
        candidates_.count(pending_passive_candidate_id_) != 0) {
      beginPassiveRetreat(pending_passive_candidate_id_);
    }

    if (state_ == SETTLE_FOR_READY &&
        motionSettledFor(touch_handoff_stable_time_)) {
      // The FSM is still paused when the ready goal is stored. Unpausing then
      // forces GEN_NEW_TRAJ, whose start position and velocity come directly
      // from latest odometry instead of the interrupted mission spline.
      publishPoseGoal(active_ready_, "touch ready");
      state_ = GO_TO_READY;
      state_enter_time_ = ros::Time::now();
      reached_since_ = ros::Time(0);
      publishPlanningPause(false);
      ROS_INFO("[proposed] vehicle settled at %.3f m/s; planning ready pose "
               "from measured odometry", current_speed_);
    } else if (state_ == GO_TO_READY &&
               reachedForWithSpeed(active_ready_, touch_ready_tolerance_,
                                   touch_handoff_speed_, 0.35)) {
      publishTouchTrajectory();
      reached_since_ = ros::Time(0);
    } else if (state_ == EXECUTE_TOUCH && inline_touch_active_) {
      const double pane_separation =
          (toEigen(current_) - inline_touch_plane_center_)
              .dot(inline_touch_normal_);
      if (!inline_touch_slowdown_requested_ &&
          pane_separation <= inline_touch_slowdown_distance_) {
        publishInlineTouchSlowdown(true);
        ROS_INFO("[proposed] candidate %d is %.2f m ahead; smoothly reduce "
                 "speed on the current mission trajectory",
                 active_candidate_id_, std::max(0.0, pane_separation));
      }
      if ((ros::Time::now() - state_enter_time_).toSec() >
          active_touch_timeout_) {
        ROS_ERROR("[proposed] inline touch timed out; resume mission planning");
        resumeMission();
      }
    } else if (state_ == EXECUTE_TOUCH) {
      if (active_result_received_ && !active_result_is_glass_ &&
          reachedForWithSpeed(active_end_, touch_ready_tolerance_,
                              touch_handoff_speed_, 0.30)) {
        resumeMission();
      } else if ((ros::Time::now() - state_enter_time_).toSec() >
                 active_touch_timeout_) {
        ROS_ERROR("[Fig7 proposed] touch action timed out; resuming mission");
        resumeMission();
      }
    } else if (state_ == STOP_AFTER_CONTACT &&
               (ros::Time::now() - state_enter_time_).toSec() >= 0.40) {
      state_ = RETURN_TO_READY;
      reached_since_ = ros::Time(0);
      publishPoseGoal(active_ready_, "touch retreat");
    } else if (state_ == RETURN_TO_READY &&
               reachedFor(active_ready_, 0.35, 0.30)) {
      resumeMission();
    } else if (state_ == PASSIVE_RETREAT) {
    // traj_server's collision-recovery override owns execution throughout this
      // state; Fast-Planner remains paused and cannot republish the old path.
      if (semantic_map_ready_ && passiveRetreatSeparatedFor(0.25)) {
        finishPassiveRetreat();
      } else if (!semantic_map_ready_) {
        ROS_WARN_THROTTLE(
            1.0,
            "[%s] holding recovery until candidate %d is present in occupancy and ESDF",
            method_.c_str(), active_candidate_id_);
        // Proposed commits are idempotent. Retry the request if callback
        // scheduling delayed either the first commit or its resolution event.
        if (method_ == "proposed" &&
            (ros::Time::now() - last_map_commit_request_time_).toSec() > 1.0) {
          std_msgs::Int32 request;
          request.data = active_candidate_id_;
          geometric_collision_request_pub_.publish(request);
          last_map_commit_request_time_ = ros::Time::now();
        }
      } else if ((ros::Time::now() - state_enter_time_).toSec() >
                     passive_retreat_timeout_ &&
                 passive_retreat_retry_count_ < 2) {
        ++passive_retreat_retry_count_;
        state_enter_time_ = ros::Time::now();
        reached_since_ = ros::Time(0);
        std_msgs::Empty stop;
        replan_pub_.publish(stop);
        publishPassiveRetreatTarget();
        ROS_WARN("[%s] retreat not yet clear; retry direct recovery %d/2",
                 method_.c_str(), passive_retreat_retry_count_);
      } else if ((ros::Time::now() - state_enter_time_).toSec() >
                 passive_retreat_timeout_) {
        ROS_WARN_THROTTLE(
            2.0,
            "[%s] direct recovery still active; planner remains paused",
            method_.c_str());
      }
    } else if (state_ == FOLLOW_MISSION && goal_sent_ &&
               current_target_ < routes_.size() &&
               reachedFor(targets_[current_target_], goal_tolerance_, 0.80)) {
      reached_since_ = ros::Time(0);
      completeCurrentRoute();
    }
    publishMarkers();
  }

  std::string stateName() const {
    switch (state_) {
      case RESETTING_ROUTE: return "route reset";
      case FOLLOW_MISSION: return "mission";
      case SETTLE_FOR_READY: return "touch braking";
      case GO_TO_READY: return "ready";
      case EXECUTE_TOUCH:
        return inline_touch_active_ ? "inline touch" : "touch";
      case STOP_AFTER_CONTACT: return "contact";
      case RETURN_TO_READY: return "retreat";
      case PASSIVE_RETREAT: return "passive retreat";
      case COMPLETE: return "finished";
    }
    return "unknown";
  }

  void publishMarkers() {
    visualization_msgs::MarkerArray array;
    std_msgs::Header marker_header;
    marker_header.frame_id = "world";
    marker_header.stamp = ros::Time::now();

    // Remove routes left by an earlier launch with a different route_id.
    // Completed paths from this run are added again immediately below.
    for (int route_id = 1; route_id <= 3; ++route_id) {
      visualization_msgs::Marker clear_path;
      clear_path.header = marker_header;
      clear_path.ns = "benchmark_route_trajectories";
      clear_path.id = route_id;
      clear_path.action = visualization_msgs::Marker::DELETE;
      array.markers.push_back(clear_path);
    }

    auto addRoutePath = [&](const int route_id,
                            const std::vector<geometry_msgs::Point>& points) {
      if (points.size() < 2) return;
      visualization_msgs::Marker path;
      path.header = marker_header;
      path.ns = "benchmark_route_trajectories";
      path.id = route_id;
      path.type = visualization_msgs::Marker::LINE_STRIP;
      path.action = visualization_msgs::Marker::ADD;
      path.pose.orientation.w = 1.0;
      path.scale.x = 0.09;
      // Route-specific colors keep all three completed paths distinguishable
      // after later routes have been planned.
      if (route_id == 1) {
        path.color.r = 0.72; path.color.g = 0.12; path.color.b = 0.95;
      } else if (route_id == 2) {
        path.color.r = 0.05; path.color.g = 0.78; path.color.b = 1.0;
      } else {
        path.color.r = 1.0; path.color.g = 0.72; path.color.b = 0.05;
      }
      path.color.a = 1.0;
      path.points = points;
      array.markers.push_back(path);
    };

    for (size_t i = 0; i < completed_paths_.size(); ++i)
      addRoutePath(completed_route_ids_[i], completed_paths_[i]);
    if (!path_points_.empty() && current_target_ < routes_.size())
      addRoutePath(routes_[current_target_].id, path_points_);

    visualization_msgs::Marker goals;
    goals.header = marker_header;
    goals.ns = "fig7_targets";
    goals.id = 1;
    goals.type = visualization_msgs::Marker::SPHERE_LIST;
    goals.action = visualization_msgs::Marker::ADD;
    goals.pose.orientation.w = 1.0;
    goals.scale.x = goals.scale.y = goals.scale.z = 0.28;
    goals.color.r = goals.color.a = 1.0;
    for (const Target& target : targets_) goals.points.push_back(toPoint(target));
    array.markers.push_back(goals);

    visualization_msgs::Marker start;
    start.header = marker_header;
    start.ns = "route_starts";
    start.id = 4;
    start.type = visualization_msgs::Marker::SPHERE_LIST;
    start.action = visualization_msgs::Marker::ADD;
    start.pose.orientation.w = 1.0;
    start.scale.x = start.scale.y = start.scale.z = 0.32;
    start.color.g = start.color.a = 1.0;
    for (const Target& route_start : route_starts_)
      start.points.push_back(toPoint(route_start));
    array.markers.push_back(start);

    visualization_msgs::Marker status;
    status.header = marker_header;
    status.ns = "fig7_status";
    status.id = 2;
    status.type = visualization_msgs::Marker::TEXT_VIEW_FACING;
    status.action = visualization_msgs::Marker::ADD;
    status.pose.position.x = -7.5;
    status.pose.position.y = 7.5;
    status.pose.position.z = 2.25;
    status.pose.orientation.w = 1.0;
    status.scale.z = 0.34;
    status.color.r = status.color.g = status.color.b = status.color.a = 1.0;
    std::ostringstream label;
    const size_t shown_route =
        current_target_ < routes_.size() ? current_target_ + 1 : routes_.size();
    const int shown_route_id = current_target_ < routes_.size()
        ? routes_[current_target_].id
        : routes_.back().id;
    label << method_ << " route " << shown_route_id << " ("
          << shown_route << "/" << routes_.size() << ")"
          << " [" << stateName() << "] path "
          << std::fixed << std::setprecision(1)
          << (total_path_length_ + current_route_length_)
          << " m touch " << touch_count_ << " contact "
          << contact_count_;
    status.text = label.str();
    array.markers.push_back(status);

    visualization_msgs::Marker touch_line;
    touch_line.header = marker_header;
    touch_line.ns = "fig7_touch_action";
    touch_line.id = 3;
    touch_line.type = visualization_msgs::Marker::LINE_STRIP;
    touch_line.pose.orientation.w = 1.0;
    touch_line.scale.x = 0.07;
    touch_line.color.r = 0.1;
    touch_line.color.g = 0.55;
    touch_line.color.b = 1.0;
    touch_line.color.a = 1.0;
    if (state_ == PASSIVE_RETREAT) {
      touch_line.action = visualization_msgs::Marker::ADD;
      touch_line.points.push_back(toPoint(current_));
      touch_line.points.push_back(toPoint(passive_retreat_target_));
    } else if (active_candidate_id_ >= 0) {
      touch_line.action = visualization_msgs::Marker::ADD;
      touch_line.points.push_back(toPoint(active_ready_));
      touch_line.points.push_back(toPoint(active_end_));
    } else {
      touch_line.action = visualization_msgs::Marker::DELETE;
    }
    array.markers.push_back(touch_line);
    marker_pub_.publish(array);
  }

  static double distance(const Target& a, const Target& b) {
    const double dx = a.x - b.x;
    const double dy = a.y - b.y;
    const double dz = a.z - b.z;
    return sqrt(dx * dx + dy * dy + dz * dz);
  }

  static Eigen::Vector3d toEigen(const Target& target) {
    return Eigen::Vector3d(target.x, target.y, target.z);
  }

  static geometry_msgs::Point toPoint(const Target& target) {
    geometry_msgs::Point point;
    point.x = target.x;
    point.y = target.y;
    point.z = target.z;
    return point;
  }

  ros::NodeHandle nh_;
  ros::Publisher goal_pub_, planner_goal_pub_, bootstrap_cmd_pub_, touch_target_pub_;
  ros::Publisher touch_done_pub_, inline_touch_slowdown_pub_;
  ros::Publisher route_reset_pub_, route_reset_done_pub_;
  ros::Publisher active_candidate_pub_, geometric_collision_request_pub_;
  ros::Publisher passive_retreat_target_pub_, passive_retreat_done_pub_;
  ros::Publisher replan_pub_, planning_pause_pub_, marker_pub_, summary_pub_;
  ros::Subscriber odom_sub_, contact_sub_, touch_sub_, candidate_sub_;
  ros::Subscriber route_reset_applied_sub_;
  ros::Subscriber route_map_ready_sub_, semantic_map_ready_sub_;
  ros::Subscriber resolution_sub_, passive_contact_event_sub_, bspline_sub_;
  ros::Timer timer_;
  std::string method_;
  std::string odom_topic_ = "/visual_slam/odom";
  ExecutionState state_ = FOLLOW_MISSION;
  std::vector<RouteDefinition> routes_;
  std::vector<Target> route_starts_;
  std::vector<Target> targets_;
  std::vector<geometry_msgs::Point> path_points_;
  std::vector<std::vector<geometry_msgs::Point>> completed_paths_;
  std::vector<int> completed_route_ids_;
  std::vector<double> completed_route_lengths_;
  std::vector<Eigen::Vector3d> mission_path_;
  std::map<int, CandidateSurface> candidates_;
  std::set<int> resolved_candidates_;
  Target current_{0.0, 0.0, 0.0};
  Target previous_{0.0, 0.0, 0.0};
  Target sampled_start_{6.0, -6.0, 1.0};
  Target active_ready_{0.0, 0.0, 1.0};
  Target active_end_{0.0, 0.0, 1.0};
  Target passive_retreat_target_{0.0, 0.0, 1.0};
  Eigen::Vector3d passive_retreat_plane_center_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d passive_retreat_normal_ = Eigen::Vector3d::UnitX();
  Eigen::Vector3d inline_touch_plane_center_ = Eigen::Vector3d::Zero();
  Eigen::Vector3d inline_touch_normal_ = Eigen::Vector3d::UnitX();
  size_t current_target_ = 0;
  int active_candidate_id_ = -1;
  int pending_passive_candidate_id_ = -1;
  int passive_retreat_retry_count_ = 0;
  int64_t max_traj_id_ = 100000;
  double start_delay_ = 4.0;
  double initial_hover_tolerance_ = 0.10;
  double initial_hover_speed_ = 0.15;
  double initial_hover_stable_time_ = 0.60;
  double goal_tolerance_ = 0.45;
  double touch_ready_distance_ = 1.0;
  double touch_end_distance_ = 1.0;
  double touch_speed_ = 0.2;
  double inline_touch_slowdown_distance_ = 1.5;
  double touch_handoff_speed_ = 0.08;
  double touch_handoff_stable_time_ = 0.35;
  double touch_ready_tolerance_ = 0.12;
  double passive_retreat_distance_ = 0.75;
  double passive_retreat_speed_ = 0.12;
  double passive_release_distance_ = 0.60;
  double passive_required_separation_ = 0.60;
  double passive_retreat_timeout_ = 15.0;
  double drone_collision_box_size_ = 1.0;
  double active_touch_timeout_ = 20.0;
  double active_touch_yaw_ = 0.0;
  double current_yaw_ = 0.0;
  double current_speed_ = 0.0;
  double current_route_length_ = 0.0;
  double total_path_length_ = 0.0;
  int contact_count_ = 0;
  int touch_count_ = 0;
  int route_start_touch_count_ = 0;
  int route_start_contact_count_ = 0;
  int random_seed_ = 7;
  int route_selection_ = 0;
  double start_x_min_ = 5.8, start_x_max_ = 6.4;
  double start_y_min_ = -6.4, start_y_max_ = -5.8;
  double goal_x_min_ = 6.4, goal_x_max_ = 6.9;
  double goal_y_min_ = 6.4, goal_y_max_ = 6.9;
  bool have_odom_ = false;
  bool goal_sent_ = false;
  bool mission_path_pending_check_ = false;
  bool active_result_received_ = false;
  bool active_result_is_glass_ = false;
  bool inline_touch_active_ = false;
  bool inline_touch_slowdown_requested_ = false;
  bool geometric_detector_enabled_ = false;
  bool detector_candidates_logged_ = false;
  bool route_reset_sent_ = false;
  bool route_reset_applied_ = false;
  bool route_map_ready_ = false;
  bool semantic_map_ready_ = false;
  ros::Time node_start_time_, benchmark_start_time_, reached_since_;
  ros::Time initial_hover_stable_since_;
  ros::Time state_enter_time_;
  ros::Time route_start_time_, route_reset_enter_time_;
  ros::Time last_map_commit_request_time_;
};

int main(int argc, char** argv) {
  ros::init(argc, argv, "fig7_goal_runner");
  ros::NodeHandle private_nh("~");
  Fig7GoalRunner runner(private_nh);
  ros::spin();
  return 0;
}
