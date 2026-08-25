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



// #include <fstream>
#include <plan_manage/planner_manager.h>
#include <cmath>
#include <limits>
#include <thread>

namespace fast_planner {

// SECTION interfaces for setup and query

FastPlannerManager::FastPlannerManager() {}

FastPlannerManager::~FastPlannerManager() { std::cout << "des manager" << std::endl; }

void FastPlannerManager::initPlanModules(ros::NodeHandle& nh) {
  /* read algorithm parameters */

  nh.param("manager/max_vel", pp_.max_vel_, -1.0);
  nh.param("manager/max_acc", pp_.max_acc_, -1.0);
  nh.param("manager/max_jerk", pp_.max_jerk_, -1.0);
  nh.param("manager/dynamic_environment", pp_.dynamic_, -1);
  nh.param("manager/clearance_threshold", pp_.clearance_, -1.0);
  nh.param("manager/local_segment_length", pp_.local_traj_len_, -1.0);
  nh.param("manager/control_points_distance", pp_.ctrl_pt_dist, -1.0);
  nh.param("manager/lock_cruise_altitude", pp_.lock_cruise_altitude_, false);
  nh.param("manager/contact_fit_fallback_enabled",
           pp_.contact_fit_fallback_enabled_, false);
  nh.param("manager/reject_path_backtracking",
           pp_.reject_path_backtracking_, false);
  ROS_INFO("[planner] contact-specific trajectory fitting: %s",
           pp_.contact_fit_fallback_enabled_ ? "enabled" : "disabled");
  ROS_INFO("[planner] local B-spline backtracking rejection: %s",
           pp_.reject_path_backtracking_ ? "enabled" : "disabled");

  bool use_geometric_path, use_kinodynamic_path, use_topo_path, use_optimization, use_active_perception;
  nh.param("manager/use_geometric_path", use_geometric_path, false);
  nh.param("manager/use_kinodynamic_path", use_kinodynamic_path, false);
  nh.param("manager/use_topo_path", use_topo_path, false);
  nh.param("manager/use_optimization", use_optimization, false);

  local_data_.traj_id_ = 0;
  sdf_map_.reset(new SDFMap);
  sdf_map_->initMap(nh);
  edt_environment_.reset(new EDTEnvironment);
  edt_environment_->setMap(sdf_map_);

  if (use_geometric_path) {
    geo_path_finder_.reset(new Astar);
    geo_path_finder_->setParam(nh);
    geo_path_finder_->setEnvironment(edt_environment_);
    geo_path_finder_->init();
  }

  if (use_kinodynamic_path) {
    kino_path_finder_.reset(new KinodynamicAstar);
    kino_path_finder_->setParam(nh);
    kino_path_finder_->setEnvironment(edt_environment_);
    kino_path_finder_->init();
  }

  if (use_optimization) {
    bspline_optimizers_.resize(10);
    for (int i = 0; i < 10; ++i) {
      bspline_optimizers_[i].reset(new BsplineOptimizer);
      bspline_optimizers_[i]->setParam(nh);
      bspline_optimizers_[i]->setEnvironment(edt_environment_);
    }
  }

  if (use_topo_path) {
    topo_prm_.reset(new TopologyPRM);
    topo_prm_->setEnvironment(edt_environment_);
    topo_prm_->init(nh);
  }
}

void FastPlannerManager::setGlobalWaypoints(vector<Eigen::Vector3d>& waypoints) {
  plan_data_.global_waypoints_ = waypoints;
}

bool FastPlannerManager::checkTrajCollision(double& distance) {

  double t_now = (ros::Time::now() - local_data_.start_time_).toSec();

  double tm, tmp;
  local_data_.position_traj_.getTimeSpan(tm, tmp);
  Eigen::Vector3d cur_pt = local_data_.position_traj_.evaluateDeBoor(tm + t_now);

  double          radius = 0.0;
  Eigen::Vector3d fut_pt;
  double          fut_t = 0.02;

  while (radius < 6.0 && t_now + fut_t < local_data_.duration_) {
    fut_pt = local_data_.position_traj_.evaluateDeBoor(tm + t_now + fut_t);

    if (edt_environment_->sdf_map_->getInflateOccupancy(fut_pt) != 0) {
      distance = radius;
      return false;
    }

    double dist = edt_environment_->evaluateCoarseEDT(fut_pt, -1.0);
    if (dist < 0.1) {
      distance = radius;
      return false;
    }

    radius = (fut_pt - cur_pt).norm();
    fut_t += 0.02;
  }

  return true;
}

// !SECTION

// SECTION kinodynamic replanning

bool FastPlannerManager::kinodynamicReplan(Eigen::Vector3d start_pt, Eigen::Vector3d start_vel,
                                           Eigen::Vector3d start_acc, Eigen::Vector3d end_pt,
                                           Eigen::Vector3d end_vel) {

  std::cout << "[kino replan]: -----------------------" << std::endl;
  cout << "start: " << start_pt.transpose() << ", " << start_vel.transpose() << ", "
       << start_acc.transpose() << "\ngoal:" << end_pt.transpose() << ", " << end_vel.transpose()
       << endl;

  if ((start_pt - end_pt).norm() < 0.2) {
    cout << "Close goal" << endl;
    return false;
  }

  ros::Time t1, t2;

  local_data_.start_time_ = ros::Time::now();
  double t_search = 0.0, t_opt = 0.0, t_adjust = 0.0;

  Eigen::Vector3d init_pos = start_pt;
  Eigen::Vector3d init_vel = start_vel;
  Eigen::Vector3d init_acc = start_acc;

  // Fast-Planner's kinodynamic search is intentionally local.  Supplying the
  // distant mission goal directly makes its Euclidean heuristic get trapped
  // at a partition whenever reaching a door first requires moving away from
  // that goal.  Compute room connectivity on the persistent full-map layer,
  // then give the local search a receding-horizon point on that path.  The FSM
  // still owns exactly one target: end_pt.
  Eigen::Vector3d local_end_pt = end_pt;
  Eigen::Vector3d local_end_vel = end_vel;
  if (geo_path_finder_) {
    if (!sdf_map_->hasSemanticMap()) {
      ROS_WARN_THROTTLE(1.0, "[global guide] waiting for the full semantic map");
      return false;
    }
    geo_path_finder_->reset();
    Eigen::Vector3d global_start_pt = start_pt;
    global_start_pt(2) = end_pt(2);
    const int global_status =
        geo_path_finder_->search(global_start_pt, end_pt, false);
    if (global_status == Astar::REACH_END) {
      const vector<Eigen::Vector3d> raw_global_path =
          geo_path_finder_->getPath();
      vector<Eigen::Vector3d> global_path;

      // Remove voxel-scale stair steps without changing the A* homotopy. A
      // shortcut is accepted only when every 5 cm sample is free in the same
      // inflated semantic map used by planning.
      auto segmentIsFree = [&](const Eigen::Vector3d& from,
                               const Eigen::Vector3d& to) {
        const Eigen::Vector3d delta = to - from;
        const double length = delta.norm();
        if (length < 1e-6) return true;
        const int sample_count = max(1, static_cast<int>(ceil(length / 0.05)));
        for (int sample = 0; sample <= sample_count; ++sample) {
          const Eigen::Vector3d point =
              from + (static_cast<double>(sample) / sample_count) * delta;
          if (sdf_map_->getSemanticInflateOccupancy(point) != 0) return false;
          // The occupancy layer already contains the vehicle-radius
          // inflation. Require another 0.15 m around shortcut samples so a
          // straightened guide cannot graze an inflated wall corner and force
          // the local spline into a sharp avoidance turn.
          constexpr double shortcut_clearance = 0.15;
          for (int direction = 0; direction < 8; ++direction) {
            const double angle = direction * M_PI / 4.0;
            const Eigen::Vector3d offset(shortcut_clearance * cos(angle),
                                         shortcut_clearance * sin(angle), 0.0);
            if (sdf_map_->getSemanticInflateOccupancy(point + offset) != 0)
              return false;
          }
        }
        return true;
      };

      if (!raw_global_path.empty()) {
        size_t anchor = 0;
        global_path.push_back(raw_global_path.front());
        while (anchor + 1 < raw_global_path.size()) {
          size_t next = anchor + 1;
          for (size_t candidate = raw_global_path.size() - 1;
               candidate > anchor + 1; --candidate) {
            if (segmentIsFree(raw_global_path[anchor],
                              raw_global_path[candidate])) {
              next = candidate;
              break;
            }
          }
          global_path.push_back(raw_global_path[next]);
          anchor = next;
        }
      }

      const double lookahead = max(2.5, min(5.0, pp_.local_traj_len_ - 0.5));
      bool selected_local_end = false;

      // Work in arc length on the string-pulled global path. Recomputing a
      // temporary endpoint on a different straight segment is unavoidable as
      // the vehicle passes a doorway, but its terminal direction must not jump
      // from "stop here" to an unrelated direction on the following cycle.
      vector<double> global_arc(global_path.size(), 0.0);
      for (size_t i = 1; i < global_path.size(); ++i)
        global_arc[i] = global_arc[i - 1] +
            (global_path[i] - global_path[i - 1]).norm();

      auto sampleGlobalPath = [&](const double requested_arc)
          -> Eigen::Vector3d {
        if (global_path.empty()) return end_pt;
        const double arc = max(0.0, min(requested_arc, global_arc.back()));
        for (size_t i = 1; i < global_path.size(); ++i) {
          const double segment_length = global_arc[i] - global_arc[i - 1];
          if (segment_length < 1e-6 || arc > global_arc[i]) continue;
          const double ratio =
              (arc - global_arc[i - 1]) / segment_length;
          return global_path[i - 1] +
              max(0.0, min(1.0, ratio)) *
                  (global_path[i] - global_path[i - 1]);
        }
        return global_path.back();
      };

      if (!global_path.empty() && global_arc.back() > lookahead + 1e-3) {
        local_end_pt = sampleGlobalPath(lookahead);
        // The full-map guide chooses indoor XY connectivity only. Keep the
        // local trajectory at the mission cruise altitude.
        local_end_pt(2) = end_pt(2);
        // Do not impose a nonzero terminal tangent on this artificial local
        // endpoint. Kinodynamic A* closes the final state with a cubic shot;
        // when the requested tangent differs from the current state, that
        // shot may overshoot the endpoint and return, producing the large
        // yellow hairpins seen in non_contact. Rolling replans already carry
        // the preceding spline's start velocity, so zero here is a distant
        // boundary condition rather than an intermediate navigation stop.
        local_end_vel = end_vel;
        selected_local_end = true;
      }

      if (selected_local_end) {
        ROS_INFO("[global guide] stable local endpoint (%.2f, %.2f, %.2f), "
                 "mission goal unchanged",
                 local_end_pt(0), local_end_pt(1), local_end_pt(2));
      }
    } else {
      ROS_WARN_THROTTLE(
          1.0,
          "[global guide] full-map semantic A* failed; keeping the mission goal and retrying");
      return false;
    }
  }

  // kinodynamic path searching

  t1 = ros::Time::now();

  kino_path_finder_->reset();

  int status = kino_path_finder_->search(start_pt, start_vel, start_acc,
                                         local_end_pt, local_end_vel, true);

  if (status == KinodynamicAstar::NO_PATH) {
    cout << "[kino replan]: kinodynamic search fail!" << endl;

    // retry searching with discontinuous initial state
    kino_path_finder_->reset();
    status = kino_path_finder_->search(start_pt, start_vel, start_acc,
                                       local_end_pt, local_end_vel, false);

    if (status == KinodynamicAstar::NO_PATH) {
      cout << "[kino replan]: Can't find path." << endl;
      return false;
    } else {
      cout << "[kino replan]: retry search success." << endl;
    }

  } else {
    cout << "[kino replan]: kinodynamic search success." << endl;
  }

  plan_data_.kino_path_ = kino_path_finder_->getKinoTraj(0.01);
  double kino_path_length = 0.0;
  bool kino_path_safe = true;
  Eigen::Vector3d kino_unsafe_sample = Eigen::Vector3d::Zero();
  for (size_t i = 0; i < plan_data_.kino_path_.size(); ++i) {
    Eigen::Vector3d collision_sample = plan_data_.kino_path_[i];
    if (pp_.lock_cruise_altitude_ && plan_data_.kino_path_.size() > 1) {
      const double ratio = static_cast<double>(i) /
                           static_cast<double>(plan_data_.kino_path_.size() - 1);
      collision_sample(2) =
          start_pt(2) + ratio * (local_end_pt(2) - start_pt(2));
    }
    if (edt_environment_->sdf_map_->getInflateOccupancy(collision_sample) !=
        0) {
      kino_path_safe = false;
      kino_unsafe_sample = collision_sample;
      break;
    }
  }
  for (size_t i = 1; i < plan_data_.kino_path_.size(); ++i)
    kino_path_length +=
        (plan_data_.kino_path_[i] - plan_data_.kino_path_[i - 1]).norm();

  t_search = (ros::Time::now() - t1).toSec();

  // parameterize the path to bspline

  // The stock formula works with Fast-Planner's multi-metre-per-second
  // examples, but at the Fig7 contact speeds it can produce 1--2 second
  // sample gaps and an ill-conditioned indoor B-spline.  Keep the configured
  // spatial density while capping the temporal gap.
  double                  ts = min(pp_.ctrl_pt_dist / pp_.max_vel_, 0.40);
  vector<Eigen::Vector3d> point_set, start_end_derivatives;
  kino_path_finder_->getSamples(ts, point_set, start_end_derivatives);

  auto applyCruiseAltitude = [&](vector<Eigen::Vector3d>& samples,
                                 vector<Eigen::Vector3d>& derivatives,
                                 const double interval) {
    if (!pp_.lock_cruise_altitude_ || samples.size() < 2 ||
        derivatives.size() != 4)
      return;
    // Preserve the measured trajectory start.  Overwriting every control
    // point with end_pt.z shifts the complete spline away from the vehicle.
    // Use a linear vertical profile instead: normally dz is zero; after a
    // small initialization error it converges smoothly to the cruise height.
    const double duration = interval * static_cast<double>(samples.size() - 1);
    const double target_z = local_end_pt(2);
    const double vertical_velocity =
        duration > 1e-6 ? (target_z - start_pt(2)) / duration : 0.0;
    for (size_t i = 0; i < samples.size(); ++i) {
      const double ratio = static_cast<double>(i) /
                           static_cast<double>(samples.size() - 1);
      samples[i](2) = start_pt(2) + ratio * (target_z - start_pt(2));
    }
    derivatives[0](2) = vertical_velocity;
    derivatives[1](2) = vertical_velocity;
    derivatives[2](2) = 0.0;
    derivatives[3](2) = 0.0;
  };
  applyCruiseAltitude(point_set, start_end_derivatives, ts);

  Eigen::MatrixXd ctrl_pts;
  NonUniformBspline::parameterizeToBspline(ts, point_set, start_end_derivatives, ctrl_pts);
  NonUniformBspline init(ctrl_pts, 3, ts);
  const Eigen::MatrixXd search_ctrl_pts = ctrl_pts;

  auto trajectoryIsSafe = [&](const Eigen::MatrixXd& points,
                              const double interval,
                              Eigen::Vector3d& unsafe_sample) {
    NonUniformBspline candidate(points, 3, interval);
    const double duration = candidate.getTimeSum();
    // Keep at least ten collision checks per spline span. Dense fallback
    // splines must not accidentally receive a coarser safety test merely
    // because their knot interval is shorter.
    const double collision_check_step =
        min(0.02, max(0.002, interval / 10.0));
    for (double t = 0.0; t <= duration + 1e-6;
         t += collision_check_step) {
      const double sample_time = min(t, duration);
      unsafe_sample = candidate.evaluateDeBoorT(sample_time);
      if (edt_environment_->sdf_map_->getInflateOccupancy(unsafe_sample) != 0)
        return false;
    }
    return true;
  };

  Eigen::Vector3d front_unsafe_sample = Eigen::Vector3d::Zero();
  const bool front_end_safe =
      trajectoryIsSafe(search_ctrl_pts, ts, front_unsafe_sample);

  // bspline trajectory optimization

  t1 = ros::Time::now();

  int cost_function = BsplineOptimizer::NORMAL_PHASE;

  if (status != KinodynamicAstar::REACH_END) {
    cost_function |= BsplineOptimizer::ENDPOINT;
  }

  // Non-contact uses Fast-Planner's stock optimizer even when the raw
  // least-squares initialization touches an inflated wall: moving that curve
  // away from known obstacles is exactly the optimizer's job. Contact modes
  // may instead have a just-inserted voxel at the center of the old route and
  // use their dedicated map-update fallback below.
  if (front_end_safe || !pp_.contact_fit_fallback_enabled_) {
    ctrl_pts = bspline_optimizers_[0]->BsplineOptimizeTraj(
        ctrl_pts, ts, cost_function, 1, 1);
  } else {
    // NLOpt assumes a usable initial curve. Passing a spline that already
    // crosses occupied space frequently throws and cannot repair a large
    // corner cut reliably; go directly to the exact-position fallback below.
    ROS_WARN("[kino replan] stock least-squares fit is occupied at "
             "(%.2f, %.2f, %.2f); skipping NLOpt and rebuilding the fit",
             front_unsafe_sample(0), front_unsafe_sample(1),
             front_unsafe_sample(2));
  }

  // The optimizer uses soft obstacle costs and can occasionally smooth an
  // indoor corner through an inflated wall.  Keep the collision-free
  // front-end parameterization as a fallback instead of repeatedly rejecting
  // the entire plan and leaving the vehicle at its start.
  auto trajectoryLength = [&](const Eigen::MatrixXd& points,
                              const double interval) {
    NonUniformBspline candidate(points, 3, interval);
    const double duration = candidate.getTimeSum();
    Eigen::Vector3d previous = candidate.evaluateDeBoorT(0.0);
    double length = 0.0;
    for (double t = 0.02; t < duration; t += 0.02) {
      const Eigen::Vector3d current = candidate.evaluateDeBoorT(t);
      length += (current - previous).norm();
      previous = current;
    }
    length += (candidate.evaluateDeBoorT(duration) - previous).norm();
    return length;
  };

  // A curve can be collision-free and only moderately longer than A*, yet
  // still contain a local U-turn. Global length thresholds do not reliably
  // detect that shape. Build a lightweight arc-length reference from the
  // actual Kinodynamic A* samples and require contact_based fits to make
  // monotonic progress along it.
  vector<Eigen::Vector3d> path_reference;
  vector<double> path_reference_arc;
  if (pp_.reject_path_backtracking_ &&
      plan_data_.kino_path_.size() >= 2) {
    constexpr double kReferenceSpacing = 0.03;
    path_reference.push_back(plan_data_.kino_path_.front());
    for (size_t i = 1; i + 1 < plan_data_.kino_path_.size(); ++i) {
      if ((plan_data_.kino_path_[i] - path_reference.back()).norm() >=
          kReferenceSpacing)
        path_reference.push_back(plan_data_.kino_path_[i]);
    }
    if ((plan_data_.kino_path_.back() - path_reference.back()).norm() > 1e-6)
      path_reference.push_back(plan_data_.kino_path_.back());

    path_reference_arc.resize(path_reference.size(), 0.0);
    for (size_t i = 1; i < path_reference.size(); ++i)
      path_reference_arc[i] =
          path_reference_arc[i - 1] +
          (path_reference[i] - path_reference[i - 1]).norm();
  }

  auto trajectoryFollowsSearchPath = [&](
      const Eigen::MatrixXd& points, const double interval,
      double& max_backtrack, double& max_excess,
      double& max_lateral_deviation) {
    max_backtrack = 0.0;
    max_excess = 0.0;
    max_lateral_deviation = 0.0;
    if (!pp_.reject_path_backtracking_) return true;
    if (path_reference.size() < 2 ||
        path_reference_arc.size() != path_reference.size())
      return false;

    NonUniformBspline candidate(points, 3, interval);
    const double duration = candidate.getTimeSum();
    const double sample_step =
        min(0.02, max(0.005, interval / 10.0));
    Eigen::Vector3d previous = candidate.evaluateDeBoorT(0.0);
    double travelled = 0.0;
    double start_progress = 0.0;
    double furthest_progress = 0.0;
    bool have_start_progress = false;

    for (double time = 0.0; time <= duration + 1e-6;
         time += sample_step) {
      const double sample_time = min(time, duration);
      const Eigen::Vector3d sample = candidate.evaluateDeBoorT(sample_time);
      if (have_start_progress) travelled += (sample - previous).norm();
      previous = sample;

      double best_distance_sq = std::numeric_limits<double>::infinity();
      double best_progress = 0.0;
      for (size_t segment = 1; segment < path_reference.size(); ++segment) {
        const Eigen::Vector3d delta =
            path_reference[segment] - path_reference[segment - 1];
        const double length_sq = delta.squaredNorm();
        if (length_sq < 1e-10) continue;
        const double ratio = max(
            0.0, min(1.0,
                     (sample - path_reference[segment - 1]).dot(delta) /
                         length_sq));
        const Eigen::Vector3d projection =
            path_reference[segment - 1] + ratio * delta;
        const double distance_sq = (sample - projection).squaredNorm();
        if (distance_sq < best_distance_sq) {
          best_distance_sq = distance_sq;
          best_progress = path_reference_arc[segment - 1] +
                          ratio * sqrt(length_sq);
        }
      }
      if (!std::isfinite(best_distance_sq)) return false;

      if (!have_start_progress) {
        start_progress = best_progress;
        have_start_progress = true;
      }
      const double relative_progress = best_progress - start_progress;
      max_backtrack = max(max_backtrack,
                          furthest_progress - relative_progress);
      furthest_progress = max(furthest_progress, relative_progress);
      max_excess = max(max_excess, travelled - furthest_progress);
      max_lateral_deviation =
          max(max_lateral_deviation, sqrt(best_distance_sq));
    }

    // A wall-avoiding spline may legitimately be offset from the sampled A*
    // centreline. Reject an actual reversal unconditionally, but classify a
    // lateral alternative as a loop only when it also adds substantial travel.
    // This keeps the guard useful for all three benchmark methods without
    // repeating the overly strict contact failure where backtrack was 0.00 m.
    constexpr double kMaxBacktrack = 0.18;
    const double reference_length = path_reference_arc.back();
    const double excess_limit = max(0.80, 0.20 * reference_length);
    constexpr double kLargeLateralDeviation = 0.60;
    const bool actual_reverse = max_backtrack > kMaxBacktrack;
    const bool loop_detour =
        max_excess > excess_limit &&
        max_lateral_deviation > kLargeLateralDeviation;
    return !actual_reverse && !loop_detour;
  };

  // Fast-Planner's stock parameterization solves K position equations plus
  // four endpoint derivative equations for only K+2 controls.  The resulting
  // least-squares curve is smooth, but it is not required to pass through the
  // collision-free search samples.  In a narrow room this can shorten a safe
  // path by cutting straight through a wall.  This fallback uses the K
  // position equations and the two endpoint velocity equations as a square
  // system.  It therefore interpolates every searched position exactly while
  // retaining continuous start/end motion; acceleration feasibility is dealt
  // with later by geometry-preserving uniform knot-time scaling.
  auto parameterizePositionConstrained = [](
      const double interval,
      const vector<Eigen::Vector3d>& samples,
      const vector<Eigen::Vector3d>& derivatives,
      Eigen::MatrixXd& points) {
    if (interval <= 0.0 || samples.size() < 2 || derivatives.size() != 4)
      return false;

    const int sample_count = static_cast<int>(samples.size());
    Eigen::MatrixXd system =
        Eigen::MatrixXd::Zero(sample_count + 2, sample_count + 2);
    Eigen::MatrixXd target = Eigen::MatrixXd::Zero(sample_count + 2, 3);

    const Eigen::RowVector3d position_weights(1.0 / 6.0, 4.0 / 6.0,
                                               1.0 / 6.0);
    const Eigen::RowVector3d velocity_weights(
        -1.0 / (2.0 * interval), 0.0, 1.0 / (2.0 * interval));
    for (int i = 0; i < sample_count; ++i) {
      system.block(i, i, 1, 3) = position_weights;
      target.row(i) = samples[i].transpose();
    }
    system.block(sample_count, 0, 1, 3) = velocity_weights;
    system.block(sample_count + 1, sample_count - 1, 1, 3) =
        velocity_weights;
    target.row(sample_count) = derivatives[0].transpose();
    target.row(sample_count + 1) = derivatives[1].transpose();

    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> solver(system);
    points = solver.solve(target);
    if (!points.allFinite()) return false;

    // Do not publish a numerically ill-conditioned interpolation.
    const double residual =
        (system * points - target).cwiseAbs().maxCoeff();
    return residual < 1e-5;
  };

  // Last-resort geometry-preserving conversion for a collision-free searched
  // path.  A cubic least-squares fit may cut the inside of a newly inserted
  // contact voxel even when every point of Kinodynamic A* is safe.  Repeating
  // each true polyline corner three times prevents a cubic span from mixing
  // the incoming and outgoing segments; intermediate controls remain
  // collinear with a collision-checked segment.  Consequently this B-spline
  // has the searched polyline's geometry instead of inventing a shortcut.
  //
  // Repeated corners imply zero velocity at a corner, so this fallback is
  // intentionally restricted to collision recovery, where the vehicle has
  // already completed its braking/retreat and is nearly stationary.
  auto buildPolylinePreservingSpline = [&](Eigen::MatrixXd& points,
                                            double& interval,
                                            double& length) {
    if (!kino_path_safe || plan_data_.kino_path_.size() < 2)
      return false;
    // Collision recovery is released below 0.05 m/s. Keep a little odometry
    // noise margin, but never select this zero-corner-velocity representation
    // during an ordinary moving replan.
    constexpr double stationary_threshold = 0.08;
    if (start_vel.norm() > stationary_threshold)
      return false;

    vector<Eigen::Vector3d> preserving_path = plan_data_.kino_path_;
    if (pp_.lock_cruise_altitude_) {
      for (size_t i = 0; i < preserving_path.size(); ++i) {
        const double ratio = static_cast<double>(i) /
                             static_cast<double>(preserving_path.size() - 1);
        preserving_path[i](2) =
            start_pt(2) + ratio * (local_end_pt(2) - start_pt(2));
        if (edt_environment_->sdf_map_->getInflateOccupancy(
                preserving_path[i]) != 0)
          return false;
      }
    }

    auto segmentIsSafe = [&](const Eigen::Vector3d& from,
                             const Eigen::Vector3d& to) {
      const double segment_length = (to - from).norm();
      const int sample_count =
          max(1, static_cast<int>(ceil(segment_length / 0.01)));
      for (int i = 0; i <= sample_count; ++i) {
        const double ratio = static_cast<double>(i) /
                             static_cast<double>(sample_count);
        const Eigen::Vector3d sample = from + ratio * (to - from);
        if (edt_environment_->sdf_map_->getInflateOccupancy(sample) != 0)
          return false;
      }
      return true;
    };

    // Greedily remove redundant dense A* samples, but only while the direct
    // segment has been checked against the current (post-contact) map.
    vector<Eigen::Vector3d> corners;
    corners.push_back(preserving_path.front());
    size_t anchor = 0;
    const size_t last = preserving_path.size() - 1;
    while (anchor < last) {
      size_t furthest_safe = anchor + 1;
      if (!segmentIsSafe(preserving_path[anchor],
                         preserving_path[furthest_safe]))
        return false;
      for (size_t probe = anchor + 2; probe <= last; ++probe) {
        if (!segmentIsSafe(preserving_path[anchor],
                           preserving_path[probe]))
          break;
        furthest_safe = probe;
      }
      const Eigen::Vector3d next = preserving_path[furthest_safe];
      if ((next - corners.back()).norm() > 1e-5)
        corners.push_back(next);
      anchor = furthest_safe;
    }
    if (corners.size() < 2)
      return false;

    // Populate each safe straight segment at a regular spatial density. Only
    // actual turns are triplicated, so straight flight does not repeatedly
    // stop. Four consecutive cubic controls can therefore belong to at most
    // one checked segment.
    constexpr double kControlSpacing = 0.10;
    vector<Eigen::Vector3d> controls;
    controls.reserve(static_cast<size_t>(kino_path_length /
                                         kControlSpacing) +
                     3 * corners.size() + 3);
    controls.push_back(corners.front());
    controls.push_back(corners.front());
    controls.push_back(corners.front());
    for (size_t i = 1; i < corners.size(); ++i) {
      const Eigen::Vector3d delta = corners[i] - corners[i - 1];
      const double segment_length = delta.norm();
      const int pieces =
          max(1, static_cast<int>(ceil(segment_length / kControlSpacing)));
      for (int piece = 1; piece < pieces; ++piece) {
        const double ratio = static_cast<double>(piece) /
                             static_cast<double>(pieces);
        controls.push_back(corners[i - 1] + ratio * delta);
      }
      controls.push_back(corners[i]);
      controls.push_back(corners[i]);
      controls.push_back(corners[i]);
    }
    if (controls.size() < 4)
      return false;

    points.resize(static_cast<int>(controls.size()), 3);
    for (size_t i = 0; i < controls.size(); ++i)
      points.row(static_cast<int>(i)) = controls[i].transpose();

    // Start conservatively. The existing uniform time-scaling stage below
    // subsequently enforces both velocity and acceleration without changing
    // this verified geometry.
    interval = max(0.06, kControlSpacing / max(0.05, pp_.max_vel_));
    Eigen::Vector3d unsafe_sample = Eigen::Vector3d::Zero();
    if (!trajectoryIsSafe(points, interval, unsafe_sample))
      return false;
    length = trajectoryLength(points, interval);
    return kino_path_length <= 1e-3 ||
           length <= max(kino_path_length + 0.25,
                         1.10 * kino_path_length);
  };

  // In a tight indoor map the soft optimizer can occasionally move several
  // control points to the opposite side of the front-end path.  Such a spline
  // may remain collision-free while containing the sharp loops seen in RViz.
  // Treat optimization as an optional refinement: it may shorten/smooth the
  // Kinodynamic A* result, but it may not replace it with a large detour.
  const double front_end_length = trajectoryLength(search_ctrl_pts, ts);
  const double optimized_length = trajectoryLength(ctrl_pts, ts);
  double front_backtrack = 0.0, front_excess = 0.0,
         front_lateral_deviation = 0.0;
  double optimized_backtrack = 0.0, optimized_excess = 0.0,
         optimized_lateral_deviation = 0.0;
  const bool front_end_consistent = trajectoryFollowsSearchPath(
      search_ctrl_pts, ts, front_backtrack, front_excess,
      front_lateral_deviation);
  const bool optimizer_consistent = trajectoryFollowsSearchPath(
      ctrl_pts, ts, optimized_backtrack, optimized_excess,
      optimized_lateral_deviation);
  double max_control_shift = 0.0;
  if (ctrl_pts.rows() == search_ctrl_pts.rows()) {
    for (int i = 0; i < ctrl_pts.rows(); ++i) {
      max_control_shift =
          max(max_control_shift,
              (ctrl_pts.row(i) - search_ctrl_pts.row(i)).norm());
    }
  }
  const bool front_end_distorted =
      (kino_path_length > 1e-3 &&
       front_end_length > max(kino_path_length + 0.50,
                              1.30 * kino_path_length)) ||
      !front_end_consistent;
  const bool optimizer_distorted =
      optimized_length > max(front_end_length + 0.50,
                             1.30 * front_end_length) ||
      (kino_path_length > 1e-3 &&
       optimized_length > max(kino_path_length + 0.75,
                              1.35 * kino_path_length)) ||
      max_control_shift > 1.50 || !optimizer_consistent;

  if (pp_.reject_path_backtracking_ && !optimizer_consistent) {
    ROS_WARN("[kino replan] rejected locally backtracking B-spline "
             "(backtrack %.2f m, excess travel %.2f m, lateral %.2f m)",
             optimized_backtrack, optimized_excess,
             optimized_lateral_deviation);
  }
  if (pp_.reject_path_backtracking_ && !front_end_consistent) {
    ROS_WARN("[kino replan] front-end fit also leaves/reverses the A* path "
             "(backtrack %.2f m, excess travel %.2f m, lateral %.2f m)",
             front_backtrack, front_excess, front_lateral_deviation);
  }

  Eigen::Vector3d optimized_unsafe_sample = Eigen::Vector3d::Zero();
  Eigen::Vector3d refined_unsafe_sample = Eigen::Vector3d::Zero();
  bool geometry_preserving_fallback = false;
  const bool optimized_safe =
      trajectoryIsSafe(ctrl_pts, ts, optimized_unsafe_sample);
  if (!optimized_safe || optimizer_distorted) {
    bool recovered = false;
    Eigen::MatrixXd fallback_ctrl_pts = search_ctrl_pts;
    if (!front_end_distorted && front_end_safe) {
      ctrl_pts = fallback_ctrl_pts;
      recovered = true;
      if (optimizer_distorted) {
        ROS_WARN("[kino replan] rejected distorted optimization "
                 "(length %.2f -> %.2f m, max control shift %.2f m); "
                 "using front-end spline",
                 front_end_length, optimized_length, max_control_shift);
      } else {
        ROS_WARN("[kino replan] optimized spline cut an obstacle; using safe front-end spline");
      }
    }

    // A collision-free kinodynamic path can still be cut by the stock
    // least-squares cubic fit at a tight wall corner. Re-sample the exact same
    // searched trajectory and interpolate all its positions before giving up;
    // this changes neither A* costs nor homotopy.
    if (!recovered && pp_.contact_fit_fallback_enabled_) {
      const double density_factors[3] = {0.5, 0.25, 0.125};
      for (const double factor : density_factors) {
        double refined_ts = max(0.04, ts * factor);
        vector<Eigen::Vector3d> refined_points, refined_derivatives;
        kino_path_finder_->getSamples(refined_ts, refined_points,
                                      refined_derivatives);
        applyCruiseAltitude(refined_points, refined_derivatives, refined_ts);
        Eigen::MatrixXd refined_ctrl_pts;
        if (!parameterizePositionConstrained(
                refined_ts, refined_points, refined_derivatives,
                refined_ctrl_pts))
          continue;
        const double refined_length =
            trajectoryLength(refined_ctrl_pts, refined_ts);
        const bool refined_distorted =
            kino_path_length > 1e-3 &&
            refined_length > max(kino_path_length + 0.50,
                                 1.30 * kino_path_length);
        double refined_backtrack = 0.0, refined_excess = 0.0,
               refined_lateral_deviation = 0.0;
        const bool refined_consistent = trajectoryFollowsSearchPath(
            refined_ctrl_pts, refined_ts, refined_backtrack, refined_excess,
            refined_lateral_deviation);
        if (!refined_distorted && refined_consistent && trajectoryIsSafe(
                refined_ctrl_pts, refined_ts, refined_unsafe_sample)) {
          ctrl_pts = refined_ctrl_pts;
          ts = refined_ts;
          recovered = true;
          ROS_WARN("[kino replan] least-squares cubic cut a corner; using "
                   "collision-checked %.3f s position-interpolating fit "
                   "(length %.2f m)",
                   ts, refined_length);
          break;
        }
      }
    }

    // The interpolation above is still a global linear solve and can
    // overshoot a contact voxel between two exactly interpolated samples.
    // During the stationary post-contact replan, fall back to a cubic whose
    // convex-hull spans are confined to individually checked A* segments.
    if (!recovered && pp_.contact_fit_fallback_enabled_) {
      Eigen::MatrixXd preserving_ctrl_pts;
      double preserving_ts = ts;
      double preserving_length = 0.0;
      if (buildPolylinePreservingSpline(preserving_ctrl_pts, preserving_ts,
                                        preserving_length)) {
        // buildPolylinePreservingSpline has already checked every source
        // segment, every generated B-spline sample, and its total length. Its
        // greedy line-of-sight simplification may legitimately lie more than
        // the generic 0.45 m lateral-reference threshold from a curved Kino
        // path, but it cannot cross the committed contact voxel or reverse
        // through an unchecked span. Do not reject this last safe fallback a
        // second time using a metric intended for soft NLOpt output.
        ctrl_pts = preserving_ctrl_pts;
        ts = preserving_ts;
        recovered = true;
        geometry_preserving_fallback = true;
        ROS_WARN("[kino replan] fitted splines cut or reversed near the "
                 "new contact voxel; using collision-checked, "
                 "geometry-preserving A* spline (length %.2f m, %d controls)",
                 preserving_length, static_cast<int>(ctrl_pts.rows()));
      }
    }

    // When the dense fit is still too close to a corner, search between the
    // short front-end controls and the optimizer's collision-free controls.
    // This retains only the smallest verified correction and rejects the
    // large loop represented by the full optimized solution.
    if (!recovered && pp_.contact_fit_fallback_enabled_ && optimized_safe &&
        ctrl_pts.rows() == search_ctrl_pts.rows()) {
      Eigen::MatrixXd best_blend;
      double best_length = std::numeric_limits<double>::infinity();
      double best_alpha = 0.0;
      const double allowed_length =
          kino_path_length > 1e-3
              ? max(kino_path_length + 0.75, 1.35 * kino_path_length)
              : max(front_end_length + 0.75, 1.35 * front_end_length);
      for (int step = 1; step <= 20; ++step) {
        const double alpha = 0.05 * static_cast<double>(step);
        const Eigen::MatrixXd blended =
            (1.0 - alpha) * search_ctrl_pts + alpha * ctrl_pts;
        const double blended_length = trajectoryLength(blended, ts);
        if (blended_length > allowed_length) continue;
        Eigen::Vector3d blended_unsafe_sample;
        if (!trajectoryIsSafe(blended, ts, blended_unsafe_sample)) continue;
        double blended_backtrack = 0.0, blended_excess = 0.0,
               blended_lateral_deviation = 0.0;
        if (!trajectoryFollowsSearchPath(
                blended, ts, blended_backtrack, blended_excess,
                blended_lateral_deviation))
          continue;
        if (blended_length < best_length) {
          best_blend = blended;
          best_length = blended_length;
          best_alpha = alpha;
        }
      }
      if (best_alpha > 0.0) {
        ctrl_pts = best_blend;
        recovered = true;
        ROS_WARN("[kino replan] using collision-checked optimizer blend "
                 "alpha=%.2f (length %.2f m)",
                 best_alpha, best_length);
      }
    }

    if (!recovered) {
      ROS_ERROR("[kino replan] refusing unsafe/distorted B-splines "
                "(kino %.2f m [%s], front %.2f m [%s], optimized %.2f m "
                "[%s], max shift %.2f m)",
                kino_path_length, kino_path_safe ? "safe" : "occupied",
                front_end_length, front_end_safe ? "safe" : "occupied",
                optimized_length, optimized_safe ? "safe" : "occupied",
                max_control_shift);
      if (!kino_path_safe)
        ROS_ERROR("[kino replan] dense A* collision sample: (%.2f, %.2f, %.2f)",
                  kino_unsafe_sample(0), kino_unsafe_sample(1),
                  kino_unsafe_sample(2));
      if (!front_end_safe)
        ROS_ERROR("[kino replan] front-end spline collision sample: (%.2f, %.2f, %.2f)",
                  front_unsafe_sample(0), front_unsafe_sample(1),
                  front_unsafe_sample(2));
      if (!optimized_safe)
        ROS_ERROR("[kino replan] optimized spline collision sample: (%.2f, %.2f, %.2f)",
                  optimized_unsafe_sample(0), optimized_unsafe_sample(1),
                  optimized_unsafe_sample(2));
      return false;
    }
  }

  double final_backtrack = 0.0, final_excess = 0.0,
         final_lateral_deviation = 0.0;
  if (!geometry_preserving_fallback && !trajectoryFollowsSearchPath(
          ctrl_pts, ts, final_backtrack, final_excess,
          final_lateral_deviation)) {
    ROS_ERROR("[kino replan] refusing locally looping contact trajectory "
              "(backtrack %.2f m, excess travel %.2f m, lateral %.2f m)",
              final_backtrack, final_excess, final_lateral_deviation);
    return false;
  }

  t_opt = (ros::Time::now() - t1).toSec();

  // iterative time adjustment

  t1                    = ros::Time::now();
  NonUniformBspline pos = NonUniformBspline(ctrl_pts, 3, ts);

  double to = pos.getTimeSum();
  pos.setPhysicalLimits(pp_.max_vel_, pp_.max_acc_);
  bool feasible = pos.checkFeasibility(false);

  int iter_num = 0;
  while (!feasible && ros::ok()) {
    // Local knot edits alter not only timing but also the spatial B-spline and
    // can push a collision-checked indoor curve back into a wall.  Uniformly
    // scale every knot around the trajectory time origin instead: velocity
    // scales by 1/r and acceleration by 1/r^2 while the geometric curve stays
    // exactly unchanged.
    double time_scale = pos.checkRatio();
    if (!std::isfinite(time_scale) || time_scale <= 1.0)
      time_scale = 1.05;
    else
      time_scale *= 1.02;

    Eigen::VectorXd knots = pos.getKnot();
    const double time_origin = knots(3);
    for (int i = 0; i < knots.rows(); ++i)
      knots(i) = time_origin + time_scale * (knots(i) - time_origin);
    pos.setKnot(knots);
    feasible = pos.checkFeasibility(false);

    if (++iter_num >= 3) break;
  }

  if (!feasible) {
    ROS_ERROR("[kino replan] B-spline remains dynamically infeasible after time reallocation");
    return false;
  }

  // pos.checkFeasibility(true);
  // cout << "[Main]: iter num: " << iter_num << endl;

  double tn = pos.getTimeSum();

  const Eigen::Vector3d published_start = pos.evaluateDeBoorT(0.0);
  if ((published_start - start_pt).norm() > 0.15) {
    ROS_ERROR("[kino replan] B-spline start differs from odometry by %.2f m; rejecting trajectory",
              (published_start - start_pt).norm());
    return false;
  }

  cout << "[kino replan]: Reallocate ratio: " << tn / to << endl;
  if (tn / to > 3.0) ROS_ERROR("reallocate error.");

  t_adjust = (ros::Time::now() - t1).toSec();

  // Optimization is soft-constrained. Reject any resulting B-spline that
  // crosses an inflated obstacle or an analytic floor/ceiling bound before it
  // can be published to the controller.
  for (double t = 0.0; t < tn; t += 0.02) {
    const Eigen::Vector3d sample = pos.evaluateDeBoorT(t);
    if (edt_environment_->sdf_map_->getInflateOccupancy(sample) != 0) {
      ROS_ERROR("[kino replan] final trajectory unsafe at (%.2f, %.2f, %.2f)",
                sample(0), sample(1), sample(2));
      return false;
    }
  }
  if (edt_environment_->sdf_map_->getInflateOccupancy(pos.evaluateDeBoorT(tn)) != 0) {
    ROS_ERROR("[kino replan] trajectory endpoint violates collision/height bounds");
    return false;
  }

  // save planned results

  local_data_.position_traj_ = pos;

  double t_total = t_search + t_opt + t_adjust;
  cout << "[kino replan]: time: " << t_total << ", search: " << t_search << ", optimize: " << t_opt
       << ", adjust time:" << t_adjust << endl;

  pp_.time_search_   = t_search;
  pp_.time_optimize_ = t_opt;
  pp_.time_adjust_   = t_adjust;

  updateTrajInfo();

  return true;
}

// !SECTION

// SECTION topological replanning

bool FastPlannerManager::planGlobalTraj(const Eigen::Vector3d& start_pos) {
  plan_data_.clearTopoPaths();

  // generate global reference trajectory

  vector<Eigen::Vector3d> points = plan_data_.global_waypoints_;
  if (points.size() == 0) std::cout << "no global waypoints!" << std::endl;

  points.insert(points.begin(), start_pos);

  // insert intermediate points if too far
  vector<Eigen::Vector3d> inter_points;
  const double            dist_thresh = 4.0;

  for (int i = 0; i < points.size() - 1; ++i) {
    inter_points.push_back(points.at(i));
    double dist = (points.at(i + 1) - points.at(i)).norm();

    if (dist > dist_thresh) {
      int id_num = floor(dist / dist_thresh) + 1;

      for (int j = 1; j < id_num; ++j) {
        Eigen::Vector3d inter_pt =
            points.at(i) * (1.0 - double(j) / id_num) + points.at(i + 1) * double(j) / id_num;
        inter_points.push_back(inter_pt);
      }
    }
  }

  inter_points.push_back(points.back());
  if (inter_points.size() == 2) {
    Eigen::Vector3d mid = (inter_points[0] + inter_points[1]) * 0.5;
    inter_points.insert(inter_points.begin() + 1, mid);
  }

  // write position matrix
  int             pt_num = inter_points.size();
  Eigen::MatrixXd pos(pt_num, 3);
  for (int i = 0; i < pt_num; ++i) pos.row(i) = inter_points[i];

  Eigen::Vector3d zero(0, 0, 0);
  Eigen::VectorXd time(pt_num - 1);
  for (int i = 0; i < pt_num - 1; ++i) {
    time(i) = (pos.row(i + 1) - pos.row(i)).norm() / (pp_.max_vel_);
  }

  time(0) *= 2.0;
  time(0) = max(1.0, time(0));
  time(time.rows() - 1) *= 2.0;
  time(time.rows() - 1) = max(1.0, time(time.rows() - 1));

  PolynomialTraj gl_traj = minSnapTraj(pos, zero, zero, zero, zero, time);

  auto time_now = ros::Time::now();
  global_data_.setGlobalTraj(gl_traj, time_now);

  // truncate a local trajectory

  double            dt, duration;
  Eigen::MatrixXd   ctrl_pts = reparamLocalTraj(0.0, dt, duration);
  NonUniformBspline bspline(ctrl_pts, 3, dt);

  global_data_.setLocalTraj(bspline, 0.0, duration, 0.0);
  local_data_.position_traj_ = bspline;
  local_data_.start_time_    = time_now;
  ROS_INFO("global trajectory generated.");

  updateTrajInfo();

  return true;
}

bool FastPlannerManager::topoReplan(bool collide) {
  ros::Time t1, t2;

  /* truncate a new local segment for replanning */
  ros::Time time_now = ros::Time::now();
  double    t_now    = (time_now - global_data_.global_start_time_).toSec();
  double    local_traj_dt, local_traj_duration;
  double    time_inc = 0.0;

  Eigen::MatrixXd   ctrl_pts = reparamLocalTraj(t_now, local_traj_dt, local_traj_duration);
  NonUniformBspline init_traj(ctrl_pts, 3, local_traj_dt);
  local_data_.start_time_ = time_now;

  if (!collide) {  // simply truncate the segment and do nothing
    refineTraj(init_traj, time_inc);
    local_data_.position_traj_ = init_traj;
    global_data_.setLocalTraj(init_traj, t_now, local_traj_duration + time_inc + t_now, time_inc);

  } else {
    plan_data_.initial_local_segment_ = init_traj;
    vector<Eigen::Vector3d> colli_start, colli_end, start_pts, end_pts;
    findCollisionRange(colli_start, colli_end, start_pts, end_pts);

    if (colli_start.size() == 1 && colli_end.size() == 0) {
      ROS_WARN("Init traj ends in obstacle, no replanning.");
      local_data_.position_traj_ = init_traj;
      global_data_.setLocalTraj(init_traj, t_now, local_traj_duration + t_now, 0.0);

    } else {
      NonUniformBspline best_traj;

      // local segment is in collision, call topological replanning
      /* search topological distinctive paths */
      ROS_INFO("[Topo]: ---------");
      plan_data_.clearTopoPaths();
      list<GraphNode::Ptr>            graph;
      vector<vector<Eigen::Vector3d>> raw_paths, filtered_paths, select_paths;
      topo_prm_->findTopoPaths(colli_start.front(), colli_end.back(), start_pts, end_pts, graph,
                               raw_paths, filtered_paths, select_paths);

      if (select_paths.size() == 0) {
        ROS_WARN("No path.");
        return false;
      }
      plan_data_.addTopoPaths(graph, raw_paths, filtered_paths, select_paths);

      /* optimize trajectory using different topo paths */
      ROS_INFO("[Optimize]: ---------");
      t1 = ros::Time::now();

      plan_data_.topo_traj_pos1_.resize(select_paths.size());
      plan_data_.topo_traj_pos2_.resize(select_paths.size());
      vector<thread> optimize_threads;
      for (int i = 0; i < select_paths.size(); ++i) {
        optimize_threads.emplace_back(&FastPlannerManager::optimizeTopoBspline, this, t_now,
                                      local_traj_duration, select_paths[i], i);
        // optimizeTopoBspline(t_now, local_traj_duration,
        // select_paths[i], origin_len, i);
      }
      for (int i = 0; i < select_paths.size(); ++i) optimize_threads[i].join();

      double t_opt = (ros::Time::now() - t1).toSec();
      cout << "[planner]: optimization time: " << t_opt << endl;
      selectBestTraj(best_traj);
      refineTraj(best_traj, time_inc);

      local_data_.position_traj_ = best_traj;
      global_data_.setLocalTraj(local_data_.position_traj_, t_now,
                                local_traj_duration + time_inc + t_now, time_inc);
    }
  }
  updateTrajInfo();
  return true;
}

void FastPlannerManager::selectBestTraj(NonUniformBspline& traj) {
  // sort by jerk
  vector<NonUniformBspline>& trajs = plan_data_.topo_traj_pos2_;
  sort(trajs.begin(), trajs.end(),
       [&](NonUniformBspline& tj1, NonUniformBspline& tj2) { return tj1.getJerk() < tj2.getJerk(); });
  traj = trajs[0];
}

void FastPlannerManager::refineTraj(NonUniformBspline& best_traj, double& time_inc) {
  ros::Time t1 = ros::Time::now();
  time_inc     = 0.0;
  double    dt, t_inc;
  const int max_iter = 1;

  // int cost_function = BsplineOptimizer::NORMAL_PHASE | BsplineOptimizer::VISIBILITY;
  Eigen::MatrixXd ctrl_pts      = best_traj.getControlPoint();
  int             cost_function = BsplineOptimizer::NORMAL_PHASE;

  best_traj.setPhysicalLimits(pp_.max_vel_, pp_.max_acc_);
  double ratio = best_traj.checkRatio();
  std::cout << "ratio: " << ratio << std::endl;
  reparamBspline(best_traj, ratio, ctrl_pts, dt, t_inc);
  time_inc += t_inc;

  ctrl_pts  = bspline_optimizers_[0]->BsplineOptimizeTraj(ctrl_pts, dt, cost_function, 1, 1);
  best_traj = NonUniformBspline(ctrl_pts, 3, dt);
  ROS_WARN_STREAM("[Refine]: cost " << (ros::Time::now() - t1).toSec()
                                    << " seconds, time change is: " << time_inc);
}

void FastPlannerManager::updateTrajInfo() {
  local_data_.velocity_traj_     = local_data_.position_traj_.getDerivative();
  local_data_.acceleration_traj_ = local_data_.velocity_traj_.getDerivative();
  local_data_.start_pos_         = local_data_.position_traj_.evaluateDeBoorT(0.0);
  local_data_.duration_          = local_data_.position_traj_.getTimeSum();
  local_data_.traj_id_ += 1;
}

void FastPlannerManager::reparamBspline(NonUniformBspline& bspline, double ratio,
                                        Eigen::MatrixXd& ctrl_pts, double& dt, double& time_inc) {
  int    prev_num    = bspline.getControlPoint().rows();
  double time_origin = bspline.getTimeSum();
  int    seg_num     = bspline.getControlPoint().rows() - 3;
  // double length = bspline.getLength(0.1);
  // int seg_num = ceil(length / pp_.ctrl_pt_dist);

  ratio = min(1.01, ratio);
  bspline.lengthenTime(ratio);
  double duration = bspline.getTimeSum();
  dt              = duration / double(seg_num);
  time_inc        = duration - time_origin;

  vector<Eigen::Vector3d> point_set;
  for (double time = 0.0; time <= duration + 1e-4; time += dt) {
    point_set.push_back(bspline.evaluateDeBoorT(time));
  }
  NonUniformBspline::parameterizeToBspline(dt, point_set, plan_data_.local_start_end_derivative_,
                                           ctrl_pts);
  // ROS_WARN("prev: %d, new: %d", prev_num, ctrl_pts.rows());
}

void FastPlannerManager::optimizeTopoBspline(double start_t, double duration,
                                             vector<Eigen::Vector3d> guide_path, int traj_id) {
  ros::Time t1;
  double    tm1, tm2, tm3;

  t1 = ros::Time::now();

  // parameterize B-spline according to the length of guide path
  int             seg_num = topo_prm_->pathLength(guide_path) / pp_.ctrl_pt_dist;
  Eigen::MatrixXd ctrl_pts;
  double          dt;

  ctrl_pts = reparamLocalTraj(start_t, duration, seg_num, dt);
  // std::cout << "ctrl pt num: " << ctrl_pts.rows() << std::endl;

  // discretize the guide path and align it with B-spline control points
  vector<Eigen::Vector3d> guide_pt;
  guide_pt = topo_prm_->pathToGuidePts(guide_path, int(ctrl_pts.rows()) - 2);

  guide_pt.pop_back();
  guide_pt.pop_back();
  guide_pt.erase(guide_pt.begin(), guide_pt.begin() + 2);

  // std::cout << "guide pt num: " << guide_pt.size() << std::endl;
  if (guide_pt.size() != int(ctrl_pts.rows()) - 6) ROS_WARN("what guide");

  tm1 = (ros::Time::now() - t1).toSec();
  t1  = ros::Time::now();

  // first phase, path-guided optimization

  bspline_optimizers_[traj_id]->setGuidePath(guide_pt);
  Eigen::MatrixXd opt_ctrl_pts1 = bspline_optimizers_[traj_id]->BsplineOptimizeTraj(
      ctrl_pts, dt, BsplineOptimizer::GUIDE_PHASE, 0, 1);

  plan_data_.topo_traj_pos1_[traj_id] = NonUniformBspline(opt_ctrl_pts1, 3, dt);

  tm2 = (ros::Time::now() - t1).toSec();
  t1  = ros::Time::now();

  // second phase, normal optimization

  Eigen::MatrixXd opt_ctrl_pts2 = bspline_optimizers_[traj_id]->BsplineOptimizeTraj(
      opt_ctrl_pts1, dt, BsplineOptimizer::NORMAL_PHASE, 1, 1);

  plan_data_.topo_traj_pos2_[traj_id] = NonUniformBspline(opt_ctrl_pts2, 3, dt);

  tm3 = (ros::Time::now() - t1).toSec();
  ROS_INFO("optimization %d cost %lf, %lf, %lf seconds.", traj_id, tm1, tm2, tm3);
}

Eigen::MatrixXd FastPlannerManager::reparamLocalTraj(double start_t, double& dt, double& duration) {
  /* get the sample points local traj within radius */

  vector<Eigen::Vector3d> point_set;
  vector<Eigen::Vector3d> start_end_derivative;

  global_data_.getTrajByRadius(start_t, pp_.local_traj_len_, pp_.ctrl_pt_dist, point_set,
                               start_end_derivative, dt, duration);

  /* parameterization of B-spline */

  Eigen::MatrixXd ctrl_pts;
  NonUniformBspline::parameterizeToBspline(dt, point_set, start_end_derivative, ctrl_pts);
  plan_data_.local_start_end_derivative_ = start_end_derivative;
  // cout << "ctrl pts:" << ctrl_pts.rows() << endl;

  return ctrl_pts;
}

Eigen::MatrixXd FastPlannerManager::reparamLocalTraj(double start_t, double duration, int seg_num,
                                                     double& dt) {
  vector<Eigen::Vector3d> point_set;
  vector<Eigen::Vector3d> start_end_derivative;

  global_data_.getTrajByDuration(start_t, duration, seg_num, point_set, start_end_derivative, dt);
  plan_data_.local_start_end_derivative_ = start_end_derivative;

  /* parameterization of B-spline */
  Eigen::MatrixXd ctrl_pts;
  NonUniformBspline::parameterizeToBspline(dt, point_set, start_end_derivative, ctrl_pts);
  // cout << "ctrl pts:" << ctrl_pts.rows() << endl;

  return ctrl_pts;
}

void FastPlannerManager::findCollisionRange(vector<Eigen::Vector3d>& colli_start,
                                            vector<Eigen::Vector3d>& colli_end,
                                            vector<Eigen::Vector3d>& start_pts,
                                            vector<Eigen::Vector3d>& end_pts) {
  bool               last_safe = true, safe;
  double             t_m, t_mp;
  NonUniformBspline* initial_traj = &plan_data_.initial_local_segment_;
  initial_traj->getTimeSpan(t_m, t_mp);

  /* find range of collision */
  double t_s = -1.0, t_e;
  for (double tc = t_m; tc <= t_mp + 1e-4; tc += 0.05) {

    Eigen::Vector3d ptc = initial_traj->evaluateDeBoor(tc);
    safe = edt_environment_->evaluateCoarseEDT(ptc, -1.0) < topo_prm_->clearance_ ? false : true;

    if (last_safe && !safe) {
      colli_start.push_back(initial_traj->evaluateDeBoor(tc - 0.05));
      if (t_s < 0.0) t_s = tc - 0.05;
    } else if (!last_safe && safe) {
      colli_end.push_back(ptc);
      t_e = tc;
    }

    last_safe = safe;
  }

  if (colli_start.size() == 0) return;

  if (colli_start.size() == 1 && colli_end.size() == 0) return;

  /* find start and end safe segment */
  double dt = initial_traj->getInterval();
  int    sn = ceil((t_s - t_m) / dt);
  dt        = (t_s - t_m) / sn;

  for (double tc = t_m; tc <= t_s + 1e-4; tc += dt) {
    start_pts.push_back(initial_traj->evaluateDeBoor(tc));
  }

  dt = initial_traj->getInterval();
  sn = ceil((t_mp - t_e) / dt);
  dt = (t_mp - t_e) / sn;
  // std::cout << "dt: " << dt << std::endl;
  // std::cout << "sn: " << sn << std::endl;
  // std::cout << "t_m: " << t_m << std::endl;
  // std::cout << "t_mp: " << t_mp << std::endl;
  // std::cout << "t_s: " << t_s << std::endl;
  // std::cout << "t_e: " << t_e << std::endl;

  if (dt > 1e-4) {
    for (double tc = t_e; tc <= t_mp + 1e-4; tc += dt) {
      end_pts.push_back(initial_traj->evaluateDeBoor(tc));
    }
  } else {
    end_pts.push_back(initial_traj->evaluateDeBoor(t_mp));
  }
}

// !SECTION

void FastPlannerManager::planYaw(const Eigen::Vector3d& start_yaw) {
  ROS_INFO("plan yaw");
  auto t1 = ros::Time::now();
  // calculate waypoints of heading

  auto&  pos      = local_data_.position_traj_;
  double duration = pos.getTimeSum();

  double dt_yaw  = 0.3;
  int    seg_num = ceil(duration / dt_yaw);
  dt_yaw         = duration / seg_num;

  const double            forward_t = 2.0;
  double                  last_yaw  = start_yaw(0);
  vector<Eigen::Vector3d> waypts;
  vector<int>             waypt_idx;

  // seg_num -> seg_num - 1 points for constraint excluding the boundary states

  for (int i = 0; i < seg_num; ++i) {
    double          tc = i * dt_yaw;
    Eigen::Vector3d pc = pos.evaluateDeBoorT(tc);
    double          tf = min(duration, tc + forward_t);
    Eigen::Vector3d pf = pos.evaluateDeBoorT(tf);
    Eigen::Vector3d pd = pf - pc;

    Eigen::Vector3d waypt;
    if (pd.norm() > 1e-6) {
      waypt(0) = atan2(pd(1), pd(0));
      waypt(1) = waypt(2) = 0.0;
      calcNextYaw(last_yaw, waypt(0));
    } else {
      waypt = waypts.back();
    }
    waypts.push_back(waypt);
    waypt_idx.push_back(i);
  }

  // calculate initial control points with boundary state constraints

  Eigen::MatrixXd yaw(seg_num + 3, 1);
  yaw.setZero();

  Eigen::Matrix3d states2pts;
  states2pts << 1.0, -dt_yaw, (1 / 3.0) * dt_yaw * dt_yaw, 1.0, 0.0, -(1 / 6.0) * dt_yaw * dt_yaw, 1.0,
      dt_yaw, (1 / 3.0) * dt_yaw * dt_yaw;
  yaw.block(0, 0, 3, 1) = states2pts * start_yaw;

  Eigen::Vector3d end_v = local_data_.velocity_traj_.evaluateDeBoorT(duration - 0.1);
  Eigen::Vector3d end_yaw(atan2(end_v(1), end_v(0)), 0, 0);
  calcNextYaw(last_yaw, end_yaw(0));
  yaw.block(seg_num, 0, 3, 1) = states2pts * end_yaw;

  // solve
  bspline_optimizers_[1]->setWaypoints(waypts, waypt_idx);
  int cost_func = BsplineOptimizer::SMOOTHNESS | BsplineOptimizer::WAYPOINTS;
  yaw           = bspline_optimizers_[1]->BsplineOptimizeTraj(yaw, dt_yaw, cost_func, 1, 1);

  // update traj info
  local_data_.yaw_traj_.setUniformBspline(yaw, 3, dt_yaw);
  local_data_.yawdot_traj_    = local_data_.yaw_traj_.getDerivative();
  local_data_.yawdotdot_traj_ = local_data_.yawdot_traj_.getDerivative();

  vector<double> path_yaw;
  for (int i = 0; i < waypts.size(); ++i) path_yaw.push_back(waypts[i][0]);
  plan_data_.path_yaw_    = path_yaw;
  plan_data_.dt_yaw_      = dt_yaw;
  plan_data_.dt_yaw_path_ = dt_yaw;

  std::cout << "plan heading: " << (ros::Time::now() - t1).toSec() << std::endl;
}

void FastPlannerManager::calcNextYaw(const double& last_yaw, double& yaw) {
  // round yaw to [-PI, PI]

  double round_last = last_yaw;

  while (round_last < -M_PI) {
    round_last += 2 * M_PI;
  }
  while (round_last > M_PI) {
    round_last -= 2 * M_PI;
  }

  double diff = yaw - round_last;

  if (fabs(diff) <= M_PI) {
    yaw = last_yaw + diff;
  } else if (diff > M_PI) {
    yaw = last_yaw + diff - 2 * M_PI;
  } else if (diff < -M_PI) {
    yaw = last_yaw + diff + 2 * M_PI;
  }
}

}  // namespace fast_planner
