cmake_minimum_required(VERSION 3.8)
project(auv_gazebo)

find_package(ament_cmake REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)

set(GENERATED_WORLD_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/worlds")
set(GENERATED_WORLD "${GENERATED_WORLD_DIR}/submerged_pier.sdf")
add_custom_target(generate_coral_world ALL
  COMMAND ${Python3_EXECUTABLE}
    "${CMAKE_CURRENT_SOURCE_DIR}/scripts/generate_coral_environment.py"
    --source "${CMAKE_CURRENT_SOURCE_DIR}/worlds/submerged_pier.sdf"
    --output "${GENERATED_WORLD}"
  BYPRODUCTS "${GENERATED_WORLD}"
  COMMENT "Generating a random seabed coral layout"
  VERBATIM
)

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
)
install(FILES "${GENERATED_WORLD}" DESTINATION share/${PROJECT_NAME}/worlds)

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_environment_contract test/test_environment_contract.py TIMEOUT 30)
  ament_add_pytest_test(test_dave_offshore_current test/test_dave_offshore_current.py TIMEOUT 30)
  ament_add_pytest_test(test_marine_life test/test_marine_life.py TIMEOUT 30)
endif()

ament_package()

