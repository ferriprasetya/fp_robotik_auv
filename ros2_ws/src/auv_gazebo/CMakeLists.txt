cmake_minimum_required(VERSION 3.16)
project(auv_gazebo)

if(POLICY CMP0100)
  cmake_policy(SET CMP0100 NEW)
endif()

find_package(ament_cmake REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(GENERATED_WORLD_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/worlds")
set(GENERATED_PIER_WORLD "${GENERATED_WORLD_DIR}/submerged_pier.sdf")
set(GENERATED_RIG_WORLD "${GENERATED_WORLD_DIR}/oil_rig.sdf")
add_custom_target(generate_coral_world ALL
  COMMAND ${Python3_EXECUTABLE}
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_coral_environment.py"
    --source "${CMAKE_CURRENT_SOURCE_DIR}/worlds/submerged_pier.sdf"
    --output "${GENERATED_PIER_WORLD}"
    --site submerged_pier
  COMMAND ${Python3_EXECUTABLE}
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_coral_environment.py"
    --source "${CMAKE_CURRENT_SOURCE_DIR}/worlds/oil_rig.sdf"
    --output "${GENERATED_RIG_WORLD}"
    --site oil_rig
  BYPRODUCTS "${GENERATED_PIER_WORLD}" "${GENERATED_RIG_WORLD}"
  COMMENT "Generating randomized seabed coral layouts for submerged_pier and oil_rig"
  VERBATIM
)

find_package(gz-gui8 QUIET)
if(gz-gui8_FOUND)
  find_package(gz-plugin2 REQUIRED)
  find_package(gz-transport13 REQUIRED)
  find_package(gz-msgs10 REQUIRED)
  find_package(gz-math7 REQUIRED)
  find_package(gz-common5 REQUIRED)
  set(GZ_GUI_LIBS
    gz-gui8::gz-gui8
    gz-plugin2::gz-plugin2
    gz-transport13::gz-transport13
    gz-msgs10::gz-msgs10
    gz-math7::gz-math7
    gz-common5::gz-common5
  )
else()
  find_package(gz-gui QUIET)
  if(gz-gui_FOUND)
    find_package(gz-plugin REQUIRED)
    find_package(gz-transport REQUIRED)
    find_package(gz-msgs REQUIRED)
    find_package(gz-math REQUIRED)
    find_package(gz-common REQUIRED)
    set(GZ_GUI_LIBS
      gz-gui::gz-gui
      gz-plugin::gz-plugin
      gz-transport::gz-transport
      gz-msgs::gz-msgs
      gz-math::gz-math
      gz-common::gz-common
    )
  endif()
endif()

if(GZ_GUI_LIBS)
  set(CMAKE_AUTOMOC ON)
  set(CMAKE_AUTORCC ON)
  add_library(CameraFollowToggle SHARED
    src/CameraFollowToggle.hh
    src/CameraFollowToggle.cc
    src/CameraFollowToggle.qrc
  )
  target_link_libraries(CameraFollowToggle ${GZ_GUI_LIBS})
  if(gz-gui8_FOUND)
    target_compile_definitions(CameraFollowToggle PRIVATE AUV_USE_CAMERA_TRACK_TOPIC)
  endif()

  add_library(PidLidarMonitor SHARED
    src/PidLidarMonitor.hh
    src/PidLidarMonitor.cc
    src/PidLidarMonitor.qrc
  )
  target_link_libraries(PidLidarMonitor ${GZ_GUI_LIBS})

  install(TARGETS CameraFollowToggle PidLidarMonitor
    LIBRARY DESTINATION lib/${PROJECT_NAME}
  )
endif()

install(PROGRAMS
  scripts/current_disturbance_node.py
  scripts/dvl_stamp_relay.py
  scripts/robot_response_recorder.py
  scripts/generate_defect_meshes.py
  scripts/generate_defect_textures.py
  scripts/generate_sdnet_underwater_textures.py
  scripts/measure_sensor_rates.py
  scripts/thruster_surge_probe.py
  scripts/thruster_channel_probe.py
  scripts/wave_surface_animator.py
  scripts/marine_life_manager_node.py
  DESTINATION lib/${PROJECT_NAME}
)

install(FILES
  scripts/current_profile.py
  scripts/dave_offshore_current.py
  scripts/marine_life_engine.py
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY
  models
  config
  launch
  test
  DESTINATION share/${PROJECT_NAME}
)

install(DIRECTORY worlds/ DESTINATION share/${PROJECT_NAME}/worlds
  PATTERN "submerged_pier.sdf" EXCLUDE
  PATTERN "oil_rig.sdf" EXCLUDE
)
install(FILES "${GENERATED_PIER_WORLD}" "${GENERATED_RIG_WORLD}" DESTINATION share/${PROJECT_NAME}/worlds)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_environment_contract test/test_environment_contract.py TIMEOUT 30)
  ament_add_pytest_test(test_dave_offshore_current test/test_dave_offshore_current.py TIMEOUT 30)
  ament_add_pytest_test(test_marine_life test/test_marine_life.py TIMEOUT 30)
endif()

ament_package()

