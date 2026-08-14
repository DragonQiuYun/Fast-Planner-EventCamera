#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
// #include <pcl/search/kdtree.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl_conversions/pcl_conversions.h>
#include <iostream>

#include <geometry_msgs/PoseStamped.h>
#include <geometry_msgs/Vector3.h>
#include <math.h>
#include <nav_msgs/Odometry.h>
#include <ros/console.h>
#include <ros/ros.h>
#include <sensor_msgs/PointCloud2.h>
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
ros::Subscriber _odom_sub;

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
bool glass_detectable_;

// Fixed indoor layout: three columns by two rows form six connected rooms.
constexpr int kRoomColumns = 3;
constexpr int kRoomRows = 2;
constexpr double kDoorWidth = 1.4;
constexpr double kDoorHeight = 2.1;
constexpr double kOpenWindowWidth = 1.4;

uniform_real_distribution<double> rand_radius_;
uniform_real_distribution<double> rand_radius2_;
uniform_real_distribution<double> rand_theta_;
uniform_real_distribution<double> rand_z_;

sensor_msgs::PointCloud2 globalMap_pcd;
pcl::PointCloud<pcl::PointXYZ> cloudMap;

sensor_msgs::PointCloud2 localMap_pcd;
pcl::PointCloud<pcl::PointXYZ> clicked_cloud_;
visualization_msgs::MarkerArray glass_markers_;

// Add a solid, yaw-rotated box to the collision/sensor point cloud.
void addBoxToCloud(const double cx, const double cy, const double length,
                   const double width, const double height, const double yaw,
                   const double z_bottom = 0.0) {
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
        cloudMap.push_back(point);
      }
    }
  }
}

// Glass is physically thin, so sample it as a dense plane even when its real
// thickness is smaller than the map resolution.
void addGlassToCloud(const double cx, const double cy, const double width,
                     const double height, const double yaw, const double z_bottom) {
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
      cloudMap.push_back(point);
    }
  }
}

void addGlassMarker(const double cx, const double cy, const double width,
                    const double height, const double yaw, const double z_bottom,
                    const int id) {
  visualization_msgs::Marker marker;
  marker.header.frame_id = "world";
  marker.ns = "glass_panels";
  marker.id = id;
  marker.type = visualization_msgs::Marker::CUBE;
  marker.action = visualization_msgs::Marker::ADD;
  marker.pose.position.x = cx;
  marker.pose.position.y = cy;
  marker.pose.position.z = z_bottom + 0.5 * height;
  marker.pose.orientation.z = sin(0.5 * yaw);
  marker.pose.orientation.w = cos(0.5 * yaw);
  marker.scale.x = width;
  marker.scale.y = glass_thickness_;
  marker.scale.z = height;
  marker.color.r = 0.15;
  marker.color.g = 0.75;
  marker.color.b = 1.0;
  marker.color.a = 0.35;
  marker.lifetime = ros::Duration(0.0);
  glass_markers_.markers.push_back(marker);
}

enum OpeningType { DOOR, GLASS_WINDOW, OPEN_WINDOW };

struct WallOpening {
  double center;
  double width;
  double bottom;
  double height;
  OpeningType type;
};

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

// Generate one continuous wall. Door and open-window volumes are left empty;
// glass-window volumes are replaced by a thin detectable glass plane.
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
    if (opening.type != GLASS_WINDOW) continue;

    const double window_x = cx + c * opening.center;
    const double window_y = cy + s * opening.center;
    if (glass_detectable_)
      addGlassToCloud(window_x, window_y, opening.width, opening.height, yaw,
                      opening.bottom);
    addGlassMarker(window_x, window_y, opening.width, opening.height, yaw,
                   opening.bottom, glass_marker_id++);

    // Fixed vertical posts on both sides of each pane.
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

void GenerateStructuredObstacles() {
  const double horizontal_length = 18.0;
  const double vertical_length = 10.0;
  const double glass_width = 1.5;
  int glass_marker_id = 0;

  const WallOpening glass_left =
      {-4.0, glass_width, glass_sill_height_, glass_height_, GLASS_WINDOW};
  const WallOpening glass_right =
      {4.0, glass_width, glass_sill_height_, glass_height_, GLASS_WINDOW};
  const WallOpening glass_center =
      {0.0, glass_width, glass_sill_height_, glass_height_, GLASS_WINDOW};
  const WallOpening open_left =
      {-4.0, kOpenWindowWidth, glass_sill_height_, glass_height_, OPEN_WINDOW};
  const WallOpening open_right =
      {4.0, kOpenWindowWidth, glass_sill_height_, glass_height_, OPEN_WINDOW};
  const WallOpening door_left = {-6.0, kDoorWidth, 0.0, kDoorHeight, DOOR};
  const WallOpening door_center = {0.0, kDoorWidth, 0.0, kDoorHeight, DOOR};
  const WallOpening door_right = {6.0, kDoorWidth, 0.0, kDoorHeight, DOOR};
  const WallOpening door_lower = {-2.0, kDoorWidth, 0.0, kDoorHeight, DOOR};
  const WallOpening door_upper = {2.0, kDoorWidth, 0.0, kDoorHeight, DOOR};

  // Outer enclosure. These panes face the exterior and remain obstacles.
  addWallWithOpenings(0.0, -5.0, horizontal_length, 0.0,
                      {glass_left, glass_right}, glass_marker_id);
  addWallWithOpenings(0.0, 5.0, horizontal_length, 0.0,
                      {glass_left, glass_right}, glass_marker_id);
  addWallWithOpenings(-9.0, 0.0, vertical_length, M_PI_2, {glass_center},
                      glass_marker_id);
  addWallWithOpenings(9.0, 0.0, vertical_length, M_PI_2, {glass_center},
                      glass_marker_id);

  // Horizontal partition connects the lower and upper row through three doors.
  // It also contains one glass window and one freely traversable open window.
  addWallWithOpenings(0.0, 0.0, horizontal_length, 0.0,
                      {door_left, door_center, door_right, glass_left, open_right},
                      glass_marker_id);

  // Two vertical partitions connect adjacent columns. Each has two doors plus
  // one glass window and one open window as alternative elevated passages.
  addWallWithOpenings(-3.0, 0.0, vertical_length, M_PI_2,
                      {door_lower, door_upper, glass_left, open_right},
                      glass_marker_id);
  addWallWithOpenings(3.0, 0.0, vertical_length, M_PI_2,
                      {door_lower, door_upper, open_left, glass_right},
                      glass_marker_id);

  ROS_INFO("Generated a %d x %d indoor map: %d rooms, 7 doors, %d glass windows, "
           "3 open windows (glass detection: %s)",
           kRoomColumns, kRoomRows, kRoomColumns * kRoomRows, glass_marker_id,
           glass_detectable_ ? "on" : "off");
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
}

void pubSensedPoints() {
  // if (i < 10) {
  pcl::toROSMsg(cloudMap, globalMap_pcd);
  globalMap_pcd.header.frame_id = "world";
  _all_map_pub.publish(globalMap_pcd);
  glass_marker_pub_.publish(glass_markers_);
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

  _odom_sub = n.subscribe("odometry", 50, rcvOdometryCallbck);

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
  n.param("Glass/detectable", glass_detectable_, true);

  wall_thickness_ = max(_resolution, wall_thickness_);
  wall_height_ = max(_resolution, min(_z_size, wall_height_));
  glass_sill_height_ = max(0.0, min(wall_height_ - _resolution, glass_sill_height_));
  glass_height_ =
      max(_resolution, min(wall_height_ - glass_sill_height_, glass_height_));
  glass_thickness_ = max(0.001, glass_thickness_);
  glass_post_size_ = max(_resolution, glass_post_size_);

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

  ros::Rate loop_rate(_sense_rate);

  while (ros::ok()) {
    pubSensedPoints();
    ros::spinOnce();
    loop_rate.sleep();
  }
}
