cmake_minimum_required(VERSION 3.16)
project(auv_description)

find_package(ament_cmake REQUIRED)

find_package(gz-sim8 QUIET)
if(gz-sim8_FOUND)
  find_package(gz-plugin2 REQUIRED)
  find_package(gz-transport13 REQUIRED)
  find_package(gz-msgs10 REQUIRED)
  find_package(gz-math7 REQUIRED)
  set(GZ_LIBS
    gz-sim8::gz-sim8
    gz-plugin2::gz-plugin2
    gz-transport13::gz-transport13
    gz-msgs10::gz-msgs10
    gz-math7::gz-math7
  )
else()
  # ROS 2 Lyrical / Gazebo Jetty uses unversioned gz-* vendor packages
  find_package(gz-sim REQUIRED)
  find_package(gz-plugin REQUIRED)
  find_package(gz-transport REQUIRED)
  find_package(gz-msgs REQUIRED)
  find_package(gz-math REQUIRED)
  set(GZ_LIBS
    gz-sim::gz-sim
    gz-plugin::gz-plugin
    gz-transport::gz-transport
    gz-msgs::gz-msgs
    gz-math::gz-math
  )
endif()

add_library(auv_dvl_sensor_system SHARED src/dvl_sensor_system.cpp)
target_link_libraries(auv_dvl_sensor_system PUBLIC ${GZ_LIBS})
set_target_properties(auv_dvl_sensor_system PROPERTIES
  OUTPUT_NAME auv-dvl-sensor-system
)

add_library(auv_depth_pressure_system SHARED src/depth_pressure_system.cpp)
target_link_libraries(auv_depth_pressure_system PUBLIC ${GZ_LIBS})
set_target_properties(auv_depth_pressure_system PROPERTIES
  OUTPUT_NAME auv-depth-pressure-system
)

install(TARGETS
  auv_dvl_sensor_system
  auv_depth_pressure_system
  LIBRARY DESTINATION lib
)

install(DIRECTORY
  urdf
  meshes
  config
  launch
  worlds
  DESTINATION share/${PROJECT_NAME}
)

ament_environment_hooks(
  "${CMAKE_CURRENT_SOURCE_DIR}/hooks/auv_description.sh.in"
  "${CMAKE_CURRENT_SOURCE_DIR}/hooks/auv_description.dsv.in"
)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_model_contract test/test_model_contract.py TIMEOUT 30)
endif()

ament_package()
