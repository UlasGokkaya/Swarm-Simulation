cmake_minimum_required(VERSION 3.8)
project(swarm_formation_cpp)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()

if(CMAKE_BUILD_TYPE STREQUAL "Release")
  add_compile_options(-O3)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(swarm_interfaces REQUIRED)

include_directories(include)

add_executable(follower_node src/follower_node.cpp)
ament_target_dependencies(follower_node
  rclcpp
  std_msgs
  geometry_msgs
  nav_msgs
  visualization_msgs
  swarm_interfaces
)
install(TARGETS follower_node
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_cmake_gtest REQUIRED)
  ament_add_gtest(test_parity test/test_parity.cpp)
  if(TARGET test_parity)
    target_include_directories(test_parity PUBLIC include)
  endif()
endif()

ament_package()
