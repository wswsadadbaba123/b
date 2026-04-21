cmake_minimum_required(VERSION 3.14)
project(VectorDB VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(MSVC)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} /W4 /WX-")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} /O2")
else()
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -Wpedantic")
    set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -march=native")
    set(CMAKE_CXX_FLAGS_DEBUG "${CMAKE_CXX_FLAGS_DEBUG} -g -O0")
endif()

include_directories(${CMAKE_SOURCE_DIR}/include)

add_library(vectordb INTERFACE)
target_include_directories(vectordb INTERFACE
    $<BUILD_INTERFACE:${CMAKE_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    target_compile_definitions(vectordb INTERFACE _CRT_SECURE_NO_WARNINGS)
endif()

find_package(Threads REQUIRED)
target_link_libraries(vectordb INTERFACE Threads::Threads)

option(BUILD_EXAMPLES "Build example programs" ON)
option(BUILD_TESTS "Build test programs" ON)

if(BUILD_EXAMPLES)
    add_executable(basic_example examples/basic_example.cpp)
    target_link_libraries(basic_example PRIVATE vectordb)
    
    add_executable(hnsw_example examples/hnsw_example.cpp)
    target_link_libraries(hnsw_example PRIVATE vectordb)
    
    add_executable(persistence_example examples/persistence_example.cpp)
    target_link_libraries(persistence_example PRIVATE vectordb)
    
    add_executable(concurrent_example examples/concurrent_example.cpp)
    target_link_libraries(concurrent_example PRIVATE vectordb)
endif()

if(BUILD_TESTS)
    enable_testing()
    
    add_executable(test_vector_store tests/test_vector_store.cpp)
    target_link_libraries(test_vector_store PRIVATE vectordb)
    add_test(NAME VectorStoreTest COMMAND test_vector_store)
    
    add_executable(test_distance tests/test_distance.cpp)
    target_link_libraries(test_distance PRIVATE vectordb)
    add_test(NAME DistanceTest COMMAND test_distance)
    
    add_executable(test_brute_force tests/test_brute_force.cpp)
    target_link_libraries(test_brute_force PRIVATE vectordb)
    add_test(NAME BruteForceTest COMMAND test_brute_force)
    
    add_executable(test_hnsw tests/test_hnsw.cpp)
    target_link_libraries(test_hnsw PRIVATE vectordb)
    add_test(NAME HNSWTest COMMAND test_hnsw)
    
    add_executable(test_database tests/test_database.cpp)
    target_link_libraries(test_database PRIVATE vectordb)
    add_test(NAME DatabaseTest COMMAND test_database)
endif()

install(TARGETS vectordb
    EXPORT VectorDBTargets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
    INCLUDES DESTINATION include
)

install(DIRECTORY include/vectordb
    DESTINATION include
    FILES_MATCHING PATTERN "*.h"
)

install(EXPORT VectorDBTargets
    FILE VectorDBTargets.cmake
    NAMESPACE VectorDB::
    DESTINATION lib/cmake/VectorDB
)
