# Multi-room indoor map

The `random_forest` node now creates a deterministic indoor floor plan instead
of scattered random walls. The default map is a 3-column by 2-row layout with
six rooms inside a closed outer wall.

The rooms are connected by seven door openings. A door is represented only as
a collision-free wall opening from ground level to 2.1 m, with a width of
1.4 m. No door leaf or frame is simulated.

The walls also contain:

- nine finite glass windows (1.5 m wide, 0.5--2.0 m above the ground), rendered
  as transparent blue RViz markers;
- three open windows with the same vertical range and no glass/collision
  points, which a suitably sized trajectory may pass through.

All solid walls and detectable glass are published in
`/map_generator/global_cloud`. Glass is also published as
`/map_generator/glass` (`visualization_msgs/MarkerArray`). The simulated depth
sensor consumes the global cloud, so Fast-Planner treats glass as an obstacle
when `Glass/detectable` is true.

The floor-plan geometry and placement of doors/windows are defined in
`GenerateStructuredObstacles()` in `random_forest_sensing.cpp`. Wall and window
dimensions are configured in `plan_manage/launch/simulator.xml`.

Run the observable-glass simulation with:

```bash
roslaunch plan_manage kino_replan.launch glass_detectable:=true
```

Set `glass_detectable:=false` to keep the blue RViz visualization while
removing glass from the simulated sensor/collision point cloud. Doors and open
windows remain free in both modes.

This is a geometric model. It does not simulate refraction, reflection,
texture, lighting, or a visual-inertial odometry pipeline.
