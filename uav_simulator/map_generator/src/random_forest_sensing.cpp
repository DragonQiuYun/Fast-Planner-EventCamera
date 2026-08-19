#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
// #include <pcl/search/kdtree.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl_conversions/pcl_conversions.h>
#include <iostream>

#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Vector3.h>
#include <math.h>
#include <nav_msgs/Odometry.h>
#include <ros/console.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
#include <std_msgs/Empty.h>
#include <std_msgs/Int32.h>
#include <visualization_msgs/MarkerArray.h>
#include <Eigen/Eigen>
#include <algorithm>
#include <random>

using namespace std;

// pcl::search::KdTree<pcl::PointXYZ> kdtreeLocalMap;
pcl::KdTreeFLANN<pcl::PointXYZ> kdtreeLocalMap;
vector<int> pointIdxRadiusSearch;
vector<float> pointRadiusSquaredDistance;

random_device rd;
default_random_engine eng(rd());
uniform_real_distribution<double> rand_x;
uniform_real_distribution<double> rand_y;
uniform_real_distribution<double> rand_w;
uniform_real_distribution<double> rand_h;

ros::Publisher _local_map_pub;
ros::Publisher _all_map_pub;
ros::Publisher click_map_pub_;
ros::Publisher glass_marker_pub_;
ros::Publisher interaction_marker_pub_;
ros::Publisher contact_count_pub_;
ros::Publisher touch_count_pub_;
ros::Publisher semantic_occupied_pub_;
ros::Publisher resolution_event_pub_;
ros::Publisher replan_signal_pub_;
ros::Publisher replan_request_pub_;
ros::Publisher passive_contact_event_pub_;
ros::Subscriber _odom_sub;
ros::Subscriber active_candidate_sub_;
ros::Subscriber geometric_collision_request_sub_;

vector<double> _state;

int _obs_num;
double _x_size, _y_size, _z_size;
double _x_l, _x_h, _y_l, _y_h, _w_l, _w_h, _h_l, _h_h;
double _z_limit, _sensing_range, _resolution, _sense_rate, _init_x, _init_y;
double _goal_x, _goal_y;

bool _map_ok = false;
bool _has_odom = false;

int circle_num_;
double radius_l_, radius_h_, z_l_, z_h_;
double theta_;
int seed_;

double wall_thickness_, wall_height_;

double glass_sill_height_, glass_height_;
double glass_thickness_;
double glass_post_size_;
double glass_seal_margin_;
bool glass_detectable_;
string benchmark_method_;
double contact_patch_size_;
double contact_safety_margin_;
int max_contact_attempts_;
int active_candidate_id_ = -1;
double active_touch_start_sign_ = 1.0;
bool active_touch_sign_initialized_ = false;

// Square enclosure split into three connected room bands.
constexpr int kRoomBands = 3;
constexpr double kOuterSide = 16.0;
constexpr double kDoorWidth = 1.5;
constexpr double kDoorHeight = 2.25;
// Top-view door positions: the lower partition keeps its left passage, while
// the first partition counted from the top uses the requested right passage.
constexpr double kLowerDoorCenter = -5.4;
constexpr double kUpperDoorCenter = 5.4;
// A wider framed square leaves room for the contact-based baseline to route
// around one inflated local patch and touch a different part of the pane.
constexpr double kCandidateWidth = 2.2;

uniform_real_distribution<double> rand_radius_;
uniform_real_distribution<double> rand_radius2_;
uniform_real_distribution<double> rand_theta_;
uniform_real_distribution<double> rand_z_;

sensor_msgs::PointCloud2 globalMap_pcd;
pcl::PointCloud<pcl::PointXYZ> cloudMap;
pcl::PointCloud<pcl::PointXYZ> semantic_occupied_cloud_;

sensor_msgs::PointCloud2 localMap_pcd;
pcl::PointCloud<pcl::PointXYZ> clicked_cloud_;
visualization_msgs::MarkerArray glass_markers_;
visualization_msgs::MarkerArray interaction_markers_;

enum BenchmarkMethod { STANDARD, NON_CONTACT, CONTACT_BASED, PROPOSED };
BenchmarkMethod benchmark_mode_ = STANDARD;

struct GlassSurface {
  double cx;
  double cy;
  double width;
  double height;
  double yaw;
  double z_bottom;
  bool is_real_glass;
  bool resolved;
  bool approach_started;
  bool contact_latched;
  int contact_attempts;
  int marker_id;
  struct ContactSample {
    double along;
    double z;
  };
  vector<ContactSample> contact_samples;
};

vector<GlassSurface> glass_surfaces_;
int contact_count_ = 0;
int touch_count_ = 0;

// Add a solid, yaw-rotated box to a selected collision cloud.
void addBoxToCloud(pcl::PointCloud<pcl::PointXYZ>& target_cloud,
                   const double cx, const double cy, const double length,
                   const double width, const double height, const double yaw,
                   const double z_bottom) {
  const double c = cos(yaw);
  const double s = sin(yaw);
  const int nx = max(1, static_cast<int>(ceil(length / _resolution)));
  const int ny = max(1, static_cast<int>(ceil(width / _resolution)));
  const int nz = max(1, static_cast<int>(ceil(height / _resolution)));

  for (int ix = 0; ix <= nx; ++ix) {
    const double lx = -0.5 * length + length * ix / nx;
    for (int iy = 0; iy <= ny; ++iy) {
      const double ly = -0.5 * width + width * iy / ny;
      for (int iz = 0; iz <= nz; ++iz) {
        pcl::PointXYZ point;
        point.x = cx + c * lx - s * ly;
        point.y = cy + s * lx + c * ly;
        point.z = z_bottom + height * iz / nz;
        target_cloud.push_back(point);
      }
    }
  }
}

void addBoxToCloud(const double cx, const double cy, const double length,
                   const double width, const double height, const double yaw,
                   const double z_bottom = 0.0) {
  addBoxToCloud(cloudMap, cx, cy, length, width, height, yaw, z_bottom);
}

// Glass is physically thin, so sample it as a dense plane even when its real
// thickness is smaller than the map resolution.
void addGlassToCloud(pcl::PointCloud<pcl::PointXYZ>& target_cloud, const double cx,
                     const double cy, const double width, const double height,
                     const double yaw, const double z_bottom) {
  const double c = cos(yaw);
  const double s = sin(yaw);
  const int nw = max(1, static_cast<int>(ceil(width / _resolution)));
  const int nh = max(1, static_cast<int>(ceil(height / _resolution)));

  for (int iw = 0; iw <= nw; ++iw) {
    const double local_x = -0.5 * width + width * iw / nw;
    for (int ih = 0; ih <= nh; ++ih) {
      pcl::PointXYZ point;
      point.x = cx + c * local_x;
      point.y = cy + s * local_x;
      point.z = z_bottom + height * ih / nh;
      target_cloud.push_back(point);
    }
  }
}

void addSealedSurfaceToCloud(pcl::PointCloud<pcl::PointXYZ>& target_cloud,
                             const GlassSurface& surface) {
  const double sealed_bottom = max(0.0, surface.z_bottom - glass_seal_margin_);
  const double sealed_top = min(wall_height_, surface.z_bottom + surface.height +
                                                  glass_seal_margin_);
  addGlassToCloud(target_cloud, surface.cx, surface.cy,
                  surface.width + 2.0 * glass_seal_margin_,
                  sealed_top - sealed_bottom, surface.yaw, sealed_bottom);
}

void addGlassMarker(const GlassSurface& surface) {
  if (benchmark_mode_ == STANDARD && !surface.is_real_glass) return;
  visualization_msgs::Marker marker;
  marker.header.frame_id = "world";
  marker.ns = surface.is_real_glass ? "true_glass_candidates" : "false_positive_candidates";
  marker.id = surface.marker_id;
  marker.type = visualization_msgs::Marker::CUBE;
  marker.action = visualization_msgs::Marker::ADD;
  marker.pose.position.x = surface.cx;
  marker.pose.position.y = surface.cy;
  const double sealed_bottom = max(0.0, surface.z_bottom - glass_seal_margin_);
  const double sealed_top = min(wall_height_, surface.z_bottom + surface.height +
                                                  glass_seal_margin_);
  marker.pose.position.z = 0.5 * (sealed_bottom + sealed_top);
  marker.pose.orientation.z = sin(0.5 * surface.yaw);
  marker.pose.orientation.w = cos(0.5 * surface.yaw);
  marker.scale.x = surface.width + 2.0 * glass_seal_margin_;
  marker.scale.y = glass_thickness_;
  marker.scale.z = sealed_top - sealed_bottom;
  marker.color.r = surface.is_real_glass ? 0.15 : 1.0;
  marker.color.g = surface.is_real_glass ? 0.75 : 0.15;
  marker.color.b = surface.is_real_glass ? 1.0 : 0.1;
  // Marker text is also machine-readable state.  Unlike the transient
  // resolution event, this marker array is latched and periodically
  // republished, so a late runner can still recover the authoritative state.
  marker.text = surface.resolved ? "resolved" : "unresolved";
  if (benchmark_mode_ == PROPOSED && surface.resolved &&
      !surface.is_real_glass)
    marker.color.a = 0.08;
  else if (benchmark_mode_ == CONTACT_BASED && surface.resolved)
    marker.color.a = 0.85;
  else
    marker.color.a = 0.35;
  marker.lifetime = ros::Duration(0.0);
  glass_markers_.markers.push_back(marker);
}

void refreshGlassMarkers() {
  glass_markers_.markers.clear();
  for (const GlassSurface& surface : glass_surfaces_) addGlassMarker(surface);
}

enum OpeningType { DOOR, GLASS_WINDOW, OPEN_WINDOW };

struct WallOpening {
  double center;
  double width;
  double bottom;
  double height;
  OpeningType type;
};

void registerGlassSurface(const double cx, const double cy,
                          const WallOpening& opening, const double yaw,
                          const int marker_id) {
  GlassSurface surface;
  surface.cx = cx;
  surface.cy = cy;
  surface.width = opening.width;
  surface.height = opening.height;
  surface.yaw = yaw;
  surface.z_bottom = opening.bottom;
  surface.is_real_glass = opening.type == GLASS_WINDOW;
  surface.resolved = benchmark_mode_ == STANDARD || benchmark_mode_ == NON_CONTACT;
  surface.approach_started = false;
  surface.contact_latched = false;
  surface.contact_attempts = 0;
  surface.marker_id = marker_id;
  glass_surfaces_.push_back(surface);
}

bool isInsideOpening(const double local_x, const double z,
                     const vector<WallOpening>& openings) {
  for (const WallOpening& opening : openings) {
    const bool inside_width = fabs(local_x - opening.center) <= 0.5 * opening.width;
    const bool inside_height =
        z >= opening.bottom && z <= opening.bottom + opening.height;
    if (inside_width && inside_height) return true;
  }
  return false;
}

// Generate one continuous wall. Candidate window volumes are left out of the
// wall point cloud; each is registered separately as either real glass or a
// traversable false positive.
void addWallWithOpenings(const double cx, const double cy, const double length,
                         const double yaw, const vector<WallOpening>& openings,
                         int& glass_marker_id) {
  const double c = cos(yaw);
  const double s = sin(yaw);
  const int nx = max(1, static_cast<int>(ceil(length / _resolution)));
  const int ny = max(1, static_cast<int>(ceil(wall_thickness_ / _resolution)));
  const int nz = max(1, static_cast<int>(ceil(wall_height_ / _resolution)));

  for (int ix = 0; ix <= nx; ++ix) {
    const double local_x = -0.5 * length + length * ix / nx;
    for (int iz = 0; iz <= nz; ++iz) {
      const double z = wall_height_ * iz / nz;
      if (isInsideOpening(local_x, z, openings)) continue;

      for (int iy = 0; iy <= ny; ++iy) {
        const double local_y =
            -0.5 * wall_thickness_ + wall_thickness_ * iy / ny;
        pcl::PointXYZ point;
        point.x = cx + c * local_x - s * local_y;
        point.y = cy + s * local_x + c * local_y;
        point.z = z;
        cloudMap.push_back(point);
      }
    }
  }

  for (const WallOpening& opening : openings) {
    if (opening.type != GLASS_WINDOW && opening.type != OPEN_WINDOW) continue;

    const double window_x = cx + c * opening.center;
    const double window_y = cy + s * opening.center;
    registerGlassSurface(window_x, window_y, opening, yaw, glass_marker_id++);

    // Both real glass and empty window frames have fixed side posts.
    const double post_directions[2] = {-1.0, 1.0};
    for (const double direction : post_directions) {
      const double post_local =
          opening.center + direction * 0.5 * (opening.width + glass_post_size_);
      const double post_x = cx + c * post_local;
      const double post_y = cy + s * post_local;
      addBoxToCloud(post_x, post_y, glass_post_size_, wall_thickness_, wall_height_,
                    yaw);
    }
  }
}

bool shouldInitiallyOccupy(const GlassSurface& surface) {
  if (benchmark_mode_ == NON_CONTACT) return true;
  if (benchmark_mode_ == STANDARD)
    return surface.is_real_glass && glass_detectable_;
  return false;
}

void addInitialGlassSurfaces() {
  for (GlassSurface& surface : glass_surfaces_) {
    if (!shouldInitiallyOccupy(surface)) continue;
    pcl::PointCloud<pcl::PointXYZ> surface_cloud;
    addSealedSurfaceToCloud(surface_cloud, surface);
    cloudMap += surface_cloud;
  }
  refreshGlassMarkers();
}

void buildInitialSemanticLayer() {
  semantic_occupied_cloud_.clear();
  if (benchmark_mode_ == STANDARD) return;

  pcl::VoxelGrid<pcl::PointXYZ> voxel_filter;
  voxel_filter.setInputCloud(cloudMap.makeShared());
  voxel_filter.setLeafSize(0.25f, 0.25f, 0.25f);
  voxel_filter.filter(semantic_occupied_cloud_);
  semantic_occupied_cloud_.width = semantic_occupied_cloud_.points.size();
  semantic_occupied_cloud_.height = 1;
  semantic_occupied_cloud_.is_dense = true;
  ROS_INFO("Persistent fixed/semantic layer contains %zu points",
           semantic_occupied_cloud_.points.size());
}

void publishDynamicCloud(const pcl::PointCloud<pcl::PointXYZ>& delta) {
  if (delta.empty()) return;

  cloudMap += delta;
  semantic_occupied_cloud_ += delta;
  cloudMap.width = cloudMap.points.size();
  cloudMap.height = 1;
  cloudMap.is_dense = true;

  sensor_msgs::PointCloud2 msg;
  pcl::toROSMsg(delta, msg);
  msg.header.frame_id = "world";
  msg.header.stamp = ros::Time::now();
  // pcl_render_node appends this message to its already cached global map.
  click_map_pub_.publish(msg);

  semantic_occupied_cloud_.width = semantic_occupied_cloud_.points.size();
  semantic_occupied_cloud_.height = 1;
  semantic_occupied_cloud_.is_dense = true;
  pcl::toROSMsg(semantic_occupied_cloud_, msg);
  msg.header.frame_id = "world";
  msg.header.stamp = ros::Time::now();
  semantic_occupied_pub_.publish(msg);
}

void publishResolutionEvent(const GlassSurface& surface) {
  std_msgs::Int32 event;
  event.data = surface.is_real_glass ? surface.marker_id + 1
                                     : -(surface.marker_id + 1);
  resolution_event_pub_.publish(event);
}

void addInteractionMarker(const GlassSurface& surface, const double along,
                          const double z, const bool collision_detected) {
  const double c = cos(surface.yaw);
  const double s = sin(surface.yaw);
  visualization_msgs::Marker marker;
  marker.header.frame_id = "world";
  marker.header.stamp = ros::Time::now();
  marker.ns = benchmark_mode_ == PROPOSED ? "active_touches" : "passive_contacts";
  marker.id = interaction_markers_.markers.size();
  const bool passive_safety_cube =
      benchmark_mode_ == CONTACT_BASED && collision_detected;
  marker.type = passive_safety_cube ? visualization_msgs::Marker::CUBE
                                    : visualization_msgs::Marker::SPHERE;
  marker.action = visualization_msgs::Marker::ADD;
  marker.pose.position.x = surface.cx + c * along;
  marker.pose.position.y = surface.cy + s * along;
  marker.pose.position.z = z;
  marker.pose.orientation.w = 1.0;
  const double marker_size = passive_safety_cube
      ? contact_patch_size_ + 2.0 * contact_safety_margin_
      : (collision_detected ? 0.22 : 0.16);
  marker.scale.x = marker.scale.y = marker.scale.z = marker_size;
  marker.color.r = collision_detected ? 1.0 : 0.2;
  marker.color.g = collision_detected ? 0.55 : 1.0;
  marker.color.b = collision_detected ? 0.0 : 0.25;
  marker.color.a = 1.0;
  marker.lifetime = ros::Duration(0.0);
  interaction_markers_.markers.push_back(marker);
}

void recordPassiveContactCube(GlassSurface& surface, const double along,
                              const double z) {
  if (surface.resolved) return;

  const double half_width = 0.5 * surface.width;
  const double patch_along = max(-half_width, min(half_width, along));
  const double patch_z = max(surface.z_bottom,
      min(surface.z_bottom + surface.height, z));

  surface.contact_latched = true;
  ++surface.contact_attempts;
  surface.contact_samples.push_back({patch_along, patch_z});

  pcl::PointCloud<pcl::PointXYZ> delta;
  const double c = cos(surface.yaw);
  const double s = sin(surface.yaw);
  const double patch_cx = surface.cx + c * patch_along;
  const double patch_cy = surface.cy + s * patch_along;
  // Every event comes from the measured safety-cube intersection during
  // ordinary A* execution. There is no predefined contact point. Seed exactly
  // one raw map voxel here; sampling all eight corners of a 0.10 m box can
  // quantize into several neighboring voxels and make the patch unexpectedly
  // large. SDFMap still expands this voxel by the vehicle safety radius.
  pcl::PointXYZ contact_voxel;
  contact_voxel.x = patch_cx;
  contact_voxel.y = patch_cy;
  contact_voxel.z = patch_z;
  delta.push_back(contact_voxel);

  if (surface.contact_attempts >= max_contact_attempts_) {
    // Several independent passive contacts are treated as sufficient evidence
    // that the visual candidate is a continuous glass pane. Keep the final
    // local cube and conservatively fill the rest of the candidate.
    addSealedSurfaceToCloud(delta, surface);
    surface.resolved = true;
    refreshGlassMarkers();
  }
  ++contact_count_;
  ++touch_count_;
  addInteractionMarker(surface, patch_along, patch_z, true);
  // Enter collision post-processing before publishing the new semantic map.
  // This prevents a fresh mission trajectory from racing the normal retreat.
  std_msgs::Empty stop_msg;
  replan_signal_pub_.publish(stop_msg);
  std_msgs::Int32 event;
  event.data = surface.marker_id;
  passive_contact_event_pub_.publish(event);
  if (!delta.empty()) publishDynamicCloud(delta);

  if (surface.resolved)
    ROS_WARN("[Fig7 contact_based] geometric collision %d/%d: maximum reached; closed the remaining candidate",
             surface.contact_attempts, max_contact_attempts_);
  else
    ROS_WARN("[Fig7 contact_based] geometric collision %d/%d at "
             "(along=%.2f, z=%.2f): added one %.2f m contact voxel "
             "(%.2f m displayed safety footprint)",
             surface.contact_attempts, max_contact_attempts_,
             patch_along, patch_z,
             contact_patch_size_,
             contact_patch_size_ + 2.0 * contact_safety_margin_);
}

void resolveWholeCandidate(GlassSurface& surface, const double along,
                           const double z) {
  if (surface.resolved) return;

  ++touch_count_;
  if (surface.is_real_glass) {
    pcl::PointCloud<pcl::PointXYZ> delta;
    addSealedSurfaceToCloud(delta, surface);
    publishDynamicCloud(delta);
    ++contact_count_;
    addInteractionMarker(surface, along, z, true);
    ROS_WARN("[Fig7 proposed] touch %d confirmed real glass; added the whole surface",
             touch_count_);
  } else {
    addInteractionMarker(surface, along, z, false);
    ROS_WARN("[Fig7 proposed] touch %d found no contact; removed a visual false positive",
             touch_count_);
  }
  surface.resolved = true;
  refreshGlassMarkers();

  publishResolutionEvent(surface);
  active_candidate_id_ = -1;
}

void activeCandidateCallback(const std_msgs::Int32ConstPtr& msg) {
  active_candidate_id_ = msg->data;
  active_touch_sign_initialized_ = false;
  if (active_candidate_id_ < 0) return;

  for (GlassSurface& surface : glass_surfaces_) {
    if (surface.marker_id != active_candidate_id_) continue;
    surface.approach_started = true;
    if (_state.size() >= 3) {
      const double dx = _state[0] - surface.cx;
      const double dy = _state[1] - surface.cy;
      const double signed_distance =
          -sin(surface.yaw) * dx + cos(surface.yaw) * dy;
      active_touch_start_sign_ = signed_distance >= 0.0 ? 1.0 : -1.0;
      active_touch_sign_initialized_ = true;
    }
    ROS_INFO("[Fig7 proposed] active touch selected candidate %d",
             active_candidate_id_);
    return;
  }
}

// The trajectory runner is the only real-glass collision detector. This map
// callback only commits the result: a local cube for contact_based, or the
// complete visual surface after one proposed active touch.
void geometricCollisionRequestCallback(const std_msgs::Int32ConstPtr& msg) {
  if ((benchmark_mode_ != CONTACT_BASED && benchmark_mode_ != PROPOSED) ||
      !_map_ok || _state.size() < 3)
    return;

  for (GlassSurface& surface : glass_surfaces_) {
    if (surface.marker_id != msg->data) continue;
    // A collision request is idempotent.  If the map already committed this
    // proposed candidate, replay its result instead of silently dropping the
    // request and leaving the runner in an unresolved loop.
    if (surface.resolved) {
      if (benchmark_mode_ == PROPOSED) publishResolutionEvent(surface);
      ROS_WARN("[%s map] candidate %d was already committed; replayed state",
               benchmark_method_.c_str(), surface.marker_id);
      return;
    }
    if (!surface.is_real_glass) return;

    const double c = cos(surface.yaw);
    const double s = sin(surface.yaw);
    const double dx = _state[0] - surface.cx;
    const double dy = _state[1] - surface.cy;
    const double along = c * dx + s * dy;
    if (benchmark_mode_ == CONTACT_BASED) {
      ROS_WARN("[contact_based map] candidate %d at (%.2f, %.2f, %.2f); "
               "recording one local occupied cube",
               surface.marker_id, _state[0], _state[1], _state[2]);
      recordPassiveContactCube(surface, along, _state[2]);
    } else {
      ROS_WARN("[proposed map] one active collision confirmed candidate %d at "
               "(%.2f, %.2f, %.2f); occupying the complete surface",
               surface.marker_id, _state[0], _state[1], _state[2]);
      resolveWholeCandidate(surface, along, _state[2]);
    }
    return;
  }
}

void processGlassInteractions(const nav_msgs::Odometry& odom) {
  // Real-glass confirmation is request-driven by the runner's virtual cube.
  // This odometry path only resolves a proposed false positive after the
  // active touch trajectory has crossed the empty candidate plane.
  if (!_map_ok || benchmark_mode_ != PROPOSED) return;

  const double x = odom.pose.pose.position.x;
  const double y = odom.pose.pose.position.y;
  const double z = odom.pose.pose.position.z;

  for (GlassSurface& surface : glass_surfaces_) {
    if (benchmark_mode_ == PROPOSED && surface.resolved) continue;
    if (benchmark_mode_ == PROPOSED &&
        surface.marker_id != active_candidate_id_)
      continue;

    const double c = cos(surface.yaw);
    const double s = sin(surface.yaw);
    const double dx = x - surface.cx;
    const double dy = y - surface.cy;
    const double along = c * dx + s * dy;
    const double normal_distance = -s * dx + c * dy;
    if (benchmark_mode_ == PROPOSED && !active_touch_sign_initialized_) {
      active_touch_start_sign_ = normal_distance >= 0.0 ? 1.0 : -1.0;
      active_touch_sign_initialized_ = true;
    }
    const bool inside_surface =
        fabs(along) <= 0.5 * surface.width + 0.12 &&
        z >= surface.z_bottom - 0.12 &&
        z <= surface.z_bottom + surface.height + 0.12;
    if (!inside_surface) continue;

    if (!surface.approach_started) continue;

    if (!surface.is_real_glass &&
        normal_distance * active_touch_start_sign_ <= -0.60) {
      // No contact after crossing the candidate plane: invalidate the whole
      // visual surface only after the touch trajectory reaches the far side.
      resolveWholeCandidate(surface, along, z);
    }
  }
}

void GenerateStructuredObstacles() {
  int glass_marker_id = 0;

  const WallOpening lower_door =
      {kLowerDoorCenter, kDoorWidth, 0.0, kDoorHeight, DOOR};
  const WallOpening upper_door =
      {kUpperDoorCenter, kDoorWidth, 0.0, kDoorHeight, DOOR};
  const WallOpening true_left =
      {-3.2, kCandidateWidth, glass_sill_height_, glass_height_, GLASS_WINDOW};
  const WallOpening true_center =
      {0.0, kCandidateWidth, glass_sill_height_, glass_height_, GLASS_WINDOW};
  const WallOpening true_right =
      {3.2, kCandidateWidth, glass_sill_height_, glass_height_, GLASS_WINDOW};
  const WallOpening false_left =
      {-3.2, kCandidateWidth, glass_sill_height_, glass_height_, OPEN_WINDOW};
  const WallOpening false_center =
      {0.0, kCandidateWidth, glass_sill_height_, glass_height_, OPEN_WINDOW};
  const WallOpening false_right =
      {3.2, kCandidateWidth, glass_sill_height_, glass_height_, OPEN_WINDOW};

  // Closed square outer room. Vertical flight limits are enforced directly by
  // SDFMap queries, so no floor/ceiling point-cloud planes are generated.
  addWallWithOpenings(0.0, -0.5 * kOuterSide, kOuterSide, 0.0, {},
                      glass_marker_id);
  addWallWithOpenings(0.0, 0.5 * kOuterSide, kOuterSide, 0.0, {},
                      glass_marker_id);
  addWallWithOpenings(-0.5 * kOuterSide, 0.0, kOuterSide, M_PI_2, {},
                      glass_marker_id);
  addWallWithOpenings(0.5 * kOuterSide, 0.0, kOuterSide, M_PI_2, {},
                      glass_marker_id);
  // Two full internal partitions form three room bands. Every framed square is
  // visually suspected glass. In top view the upper passage is on the right
  // and the lower passage remains on the left.
  addWallWithOpenings(0.0, -2.7, kOuterSide, 0.0,
                      {lower_door, true_left, false_center, true_right},
                      glass_marker_id);
  addWallWithOpenings(0.0, 2.7, kOuterSide, 0.0,
                      {upper_door, false_left, true_center, false_right},
                      glass_marker_id);

  addInitialGlassSurfaces();

  const int true_glass_count = count_if(
      glass_surfaces_.begin(), glass_surfaces_.end(),
      [](const GlassSurface& surface) { return surface.is_real_glass; });
  ROS_INFO("Generated a square indoor map: %d room bands, 2 doors, %d true "
           "glass surfaces, %d visual false positives (Fig7 method: %s)",
           kRoomBands, true_glass_count,
           static_cast<int>(glass_surfaces_.size()) - true_glass_count,
           benchmark_method_.c_str());
}

void RandomMapGenerate() {
  pcl::PointXYZ pt_random;

  rand_x = uniform_real_distribution<double>(_x_l, _x_h);
  rand_y = uniform_real_distribution<double>(_y_l, _y_h);
  rand_w = uniform_real_distribution<double>(_w_l, _w_h);
  rand_h = uniform_real_distribution<double>(_h_l, _h_h);

  rand_radius_ = uniform_real_distribution<double>(radius_l_, radius_h_);
  rand_radius2_ = uniform_real_distribution<double>(radius_l_, 1.2);
  rand_theta_ = uniform_real_distribution<double>(-theta_, theta_);
  rand_z_ = uniform_real_distribution<double>(z_l_, z_h_);

  GenerateStructuredObstacles();

  // generate polar obs
  for (int i = 0; i < _obs_num; i++) {
    double x, y, w, h;
    x = rand_x(eng);
    y = rand_y(eng);
    w = rand_w(eng);

    if (sqrt(pow(x - _init_x, 2) + pow(y - _init_y, 2)) < 2.0) {
      i--;
      continue;
    }

    if (hypot(x - _goal_x, y - _goal_y) < 2.0) {
      i--;
      continue;
    }

    x = floor(x / _resolution) * _resolution + _resolution / 2.0;
    y = floor(y / _resolution) * _resolution + _resolution / 2.0;

    int widNum = ceil(w / _resolution);

    for (int r = -widNum / 2.0; r < widNum / 2.0; r++)
      for (int s = -widNum / 2.0; s < widNum / 2.0; s++) {
        h = rand_h(eng);
        int heiNum = ceil(h / _resolution);
        for (int t = -30; t < heiNum; t++) {
          pt_random.x = x + (r + 0.5) * _resolution + 1e-2;
          pt_random.y = y + (s + 0.5) * _resolution + 1e-2;
          pt_random.z = (t + 0.5) * _resolution + 1e-2;
          cloudMap.points.push_back(pt_random);
        }
      }
  }

  // generate circle obs
  for (int i = 0; i < circle_num_; ++i) {
    double x, y, z;
    x = rand_x(eng);
    y = rand_y(eng);
    z = rand_z_(eng);

    if (sqrt(pow(x - _init_x, 2) + pow(y - _init_y, 2)) < 2.0) {
      i--;
      continue;
    }

    if (hypot(x - _goal_x, y - _goal_y) < 2.0) {
      i--;
      continue;
    }

    x = floor(x / _resolution) * _resolution + _resolution / 2.0;
    y = floor(y / _resolution) * _resolution + _resolution / 2.0;
    z = floor(z / _resolution) * _resolution + _resolution / 2.0;

    Eigen::Vector3d translate(x, y, z);

    double theta = rand_theta_(eng);
    Eigen::Matrix3d rotate;
    rotate << cos(theta), -sin(theta), 0.0, sin(theta), cos(theta), 0.0, 0, 0,
        1;

    double radius1 = rand_radius_(eng);
    double radius2 = rand_radius2_(eng);

    // draw a circle centered at (x,y,z)
    Eigen::Vector3d cpt;
    for (double angle = 0.0; angle < 6.282; angle += _resolution / 2) {
      cpt(0) = 0.0;
      cpt(1) = radius1 * cos(angle);
      cpt(2) = radius2 * sin(angle);

      // inflate
      Eigen::Vector3d cpt_if;
      for (int ifx = -0; ifx <= 0; ++ifx)
        for (int ify = -0; ify <= 0; ++ify)
          for (int ifz = -0; ifz <= 0; ++ifz) {
            cpt_if = cpt + Eigen::Vector3d(ifx * _resolution, ify * _resolution,
                                           ifz * _resolution);
            cpt_if = rotate * cpt_if + Eigen::Vector3d(x, y, z);
            pt_random.x = cpt_if(0);
            pt_random.y = cpt_if(1);
            pt_random.z = cpt_if(2);
            cloudMap.push_back(pt_random);
          }
    }
  }

  cloudMap.width = cloudMap.points.size();
  cloudMap.height = 1;
  cloudMap.is_dense = true;
  buildInitialSemanticLayer();

  ROS_WARN("Finished generate random map ");

  kdtreeLocalMap.setInputCloud(cloudMap.makeShared());

  _map_ok = true;
}

void rcvOdometryCallbck(const nav_msgs::Odometry odom) {
  if (odom.child_frame_id == "X" || odom.child_frame_id == "O") return;
  _has_odom = true;

  _state = {odom.pose.pose.position.x,
            odom.pose.pose.position.y,
            odom.pose.pose.position.z,
            odom.twist.twist.linear.x,
            odom.twist.twist.linear.y,
            odom.twist.twist.linear.z,
            0.0,
            0.0,
            0.0};
  processGlassInteractions(odom);
}

void pubSensedPoints() {
  // if (i < 10) {
  pcl::toROSMsg(cloudMap, globalMap_pcd);
  globalMap_pcd.header.frame_id = "world";
  _all_map_pub.publish(globalMap_pcd);
  glass_marker_pub_.publish(glass_markers_);
  interaction_marker_pub_.publish(interaction_markers_);
  std_msgs::Int32 contact_msg;
  contact_msg.data = contact_count_;
  contact_count_pub_.publish(contact_msg);
  std_msgs::Int32 touch_msg;
  touch_msg.data = touch_count_;
  touch_count_pub_.publish(touch_msg);
  sensor_msgs::PointCloud2 semantic_msg;
  pcl::toROSMsg(semantic_occupied_cloud_, semantic_msg);
  semantic_msg.header.frame_id = "world";
  semantic_msg.header.stamp = ros::Time::now();
  semantic_occupied_pub_.publish(semantic_msg);
  // }

  return;

  /* ---------- only publish points around current position ---------- */
  if (!_map_ok || !_has_odom) return;

  pcl::PointCloud<pcl::PointXYZ> localMap;

  pcl::PointXYZ searchPoint(_state[0], _state[1], _state[2]);
  pointIdxRadiusSearch.clear();
  pointRadiusSquaredDistance.clear();

  pcl::PointXYZ pt;

  if (isnan(searchPoint.x) || isnan(searchPoint.y) || isnan(searchPoint.z))
    return;

  if (kdtreeLocalMap.radiusSearch(searchPoint, _sensing_range,
                                  pointIdxRadiusSearch,
                                  pointRadiusSquaredDistance) > 0) {
    for (size_t i = 0; i < pointIdxRadiusSearch.size(); ++i) {
      pt = cloudMap.points[pointIdxRadiusSearch[i]];
      localMap.points.push_back(pt);
    }
  } else {
    ROS_ERROR("[Map server] No obstacles .");
    return;
  }

  localMap.width = localMap.points.size();
  localMap.height = 1;
  localMap.is_dense = true;

  pcl::toROSMsg(localMap, localMap_pcd);
  localMap_pcd.header.frame_id = "world";
  _local_map_pub.publish(localMap_pcd);
}

void clickCallback(const geometry_msgs::PoseStamped& msg) {
  double x = msg.pose.position.x;
  double y = msg.pose.position.y;
  double w = rand_w(eng);
  double h;
  pcl::PointXYZ pt_random;

  x = floor(x / _resolution) * _resolution + _resolution / 2.0;
  y = floor(y / _resolution) * _resolution + _resolution / 2.0;

  int widNum = ceil(w / _resolution);

  for (int r = -widNum / 2.0; r < widNum / 2.0; r++)
    for (int s = -widNum / 2.0; s < widNum / 2.0; s++) {
      h = rand_h(eng);
      int heiNum = ceil(h / _resolution);
      for (int t = -1; t < heiNum; t++) {
        pt_random.x = x + (r + 0.5) * _resolution + 1e-2;
        pt_random.y = y + (s + 0.5) * _resolution + 1e-2;
        pt_random.z = (t + 0.5) * _resolution + 1e-2;
        clicked_cloud_.points.push_back(pt_random);
        cloudMap.points.push_back(pt_random);
      }
    }
  clicked_cloud_.width = clicked_cloud_.points.size();
  clicked_cloud_.height = 1;
  clicked_cloud_.is_dense = true;

  pcl::toROSMsg(clicked_cloud_, localMap_pcd);
  localMap_pcd.header.frame_id = "world";
  click_map_pub_.publish(localMap_pcd);

  cloudMap.width = cloudMap.points.size();

  return;
}

int main(int argc, char** argv) {
  ros::init(argc, argv, "random_map_sensing");
  ros::NodeHandle n("~");

  _local_map_pub = n.advertise<sensor_msgs::PointCloud2>("/map_generator/local_cloud", 1);
  _all_map_pub = n.advertise<sensor_msgs::PointCloud2>("/map_generator/global_cloud", 1);
  glass_marker_pub_ =
      n.advertise<visualization_msgs::MarkerArray>("/map_generator/glass", 1, true);
  interaction_marker_pub_ =
      n.advertise<visualization_msgs::MarkerArray>("/fig7/interactions", 1, true);
  contact_count_pub_ = n.advertise<std_msgs::Int32>("/fig7/contact_count", 1, true);
  touch_count_pub_ = n.advertise<std_msgs::Int32>("/fig7/touch_count", 1, true);
  semantic_occupied_pub_ =
      n.advertise<sensor_msgs::PointCloud2>("/fig7/occupied_surfaces", 1, true);
  resolution_event_pub_ =
      n.advertise<std_msgs::Int32>("/fig7/resolution_event", 10, true);
  replan_signal_pub_ = n.advertise<std_msgs::Empty>("/planning/replan", 10);
  replan_request_pub_ =
      n.advertise<std_msgs::Empty>("/fig7/replan_request", 10);
  passive_contact_event_pub_ =
      n.advertise<std_msgs::Int32>("/fig7/passive_contact_event", 10);

  // Collision detection needs the newest pose, not a backlog of stale poses.
  _odom_sub = n.subscribe("odometry", 1, rcvOdometryCallbck);
  active_candidate_sub_ =
      n.subscribe("/fig7/active_candidate", 1, activeCandidateCallback);
  click_map_pub_ =
      n.advertise<sensor_msgs::PointCloud2>("/pcl_render_node/local_map", 1);
  // ros::Subscriber click_sub = n.subscribe("/goal", 10, clickCallback);

  n.param("init_state_x", _init_x, 0.0);
  n.param("init_state_y", _init_y, 0.0);

  n.param("map/x_size", _x_size, 50.0);
  n.param("map/y_size", _y_size, 50.0);
  n.param("map/z_size", _z_size, 5.0);
  n.param("map/obs_num", _obs_num, 30);
  n.param("map/resolution", _resolution, 0.1);
  n.param("map/circle_num", circle_num_, 30);

  n.param("ObstacleShape/seed", seed_, -1);

  n.param("Wall/thickness", wall_thickness_, 0.2);
  n.param("Wall/height", wall_height_, 2.6);

  n.param("Glass/sill_height", glass_sill_height_, 0.5);
  n.param("Glass/height", glass_height_, 1.5);
  n.param("Glass/thickness", glass_thickness_, 0.012);
  n.param("Glass/post_size", glass_post_size_, 0.15);
  n.param("Glass/seal_margin", glass_seal_margin_, 0.15);
  n.param("Glass/detectable", glass_detectable_, true);
  n.param<string>("Benchmark/method", benchmark_method_, "standard");
  n.param("Benchmark/contact_patch_size", contact_patch_size_, 0.45);
  n.param("Benchmark/contact_safety_margin", contact_safety_margin_, 0.25);
  n.param("Benchmark/max_contact_attempts", max_contact_attempts_, 3);

  if (benchmark_method_ == "non_contact") {
    benchmark_mode_ = NON_CONTACT;
  } else if (benchmark_method_ == "contact_based") {
    benchmark_mode_ = CONTACT_BASED;
  } else if (benchmark_method_ == "proposed") {
    benchmark_mode_ = PROPOSED;
  } else {
    if (benchmark_method_ != "standard")
      ROS_WARN("Unknown Benchmark/method '%s'; falling back to standard",
               benchmark_method_.c_str());
    benchmark_method_ = "standard";
    benchmark_mode_ = STANDARD;
  }

  // Both contact strategies receive geometric decisions from the runner;
  // non_contact has no collision-detection ROS path at all.
  if (benchmark_mode_ == CONTACT_BASED || benchmark_mode_ == PROPOSED) {
    geometric_collision_request_sub_ = n.subscribe(
        "/fig7/geometric_collision_request", 10,
        geometricCollisionRequestCallback);
    ROS_INFO("[%s] map commit receiver enabled (geometric detector is in the runner)",
             benchmark_method_.c_str());
  }

  wall_thickness_ = max(_resolution, wall_thickness_);
  wall_height_ = max(_resolution, min(_z_size, wall_height_));
  glass_sill_height_ = max(0.0, min(wall_height_ - _resolution, glass_sill_height_));
  glass_height_ =
      max(_resolution, min(wall_height_ - glass_sill_height_, glass_height_));
  glass_thickness_ = max(0.001, glass_thickness_);
  glass_post_size_ = max(_resolution, glass_post_size_);
  glass_seal_margin_ = max(_resolution, glass_seal_margin_);
  contact_patch_size_ = max(_resolution, contact_patch_size_);
  contact_safety_margin_ = max(0.0, contact_safety_margin_);
  max_contact_attempts_ = max(1, max_contact_attempts_);

  n.param("ObstacleShape/lower_rad", _w_l, 0.3);
  n.param("ObstacleShape/upper_rad", _w_h, 0.8);
  n.param("ObstacleShape/lower_hei", _h_l, 3.0);
  n.param("ObstacleShape/upper_hei", _h_h, 7.0);

  n.param("ObstacleShape/radius_l", radius_l_, 7.0);
  n.param("ObstacleShape/radius_h", radius_h_, 7.0);
  n.param("ObstacleShape/z_l", z_l_, 7.0);
  n.param("ObstacleShape/z_h", z_h_, 7.0);
  n.param("ObstacleShape/theta", theta_, 7.0);

  n.param("sensing/radius", _sensing_range, 10.0);
  n.param("sensing/rate", _sense_rate, 10.0);
  _sense_rate = max(1.0, _sense_rate);

  _x_l = -_x_size / 2.0;
  _x_h = +_x_size / 2.0;

  _y_l = -_y_size / 2.0;
  _y_h = +_y_size / 2.0;
  _goal_x = _x_h - 2.0;
  _goal_y = 2.5;

  _obs_num = min(_obs_num, (int)_x_size * 10);
  _z_limit = _z_size;

  if (seed_ < 0) {
    eng.seed(rd());
  } else {
    eng.seed(static_cast<unsigned int>(seed_));
  }

  ros::Duration(0.5).sleep();

  RandomMapGenerate();

  const double callback_rate = _sense_rate;
  ros::Rate loop_rate(callback_rate);
  ros::Time next_map_publish(0);

  while (ros::ok()) {
    ros::spinOnce();
    const ros::Time now = ros::Time::now();
    if (next_map_publish.isZero() || now >= next_map_publish) {
      pubSensedPoints();
      next_map_publish = now + ros::Duration(1.0 / _sense_rate);
    }
    loop_rate.sleep();
  }
}
