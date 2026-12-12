cmake_minimum_required(VERSION 3.16)
project(aco_policy LANGUAGES CXX)

# Independent entry point. Do not initialize llama, GGML, CUDA or a server.
add_library(aco_policy aco.cpp ../src/llama-kv-policy.cpp)
target_compile_features(aco_policy PRIVATE cxx_std_17)
target_include_directories(aco_policy PRIVATE ../src PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../ggml/include>"
    "$<INSTALL_INTERFACE:include>")
set_target_properties(aco_policy PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN YES
    POSITION_INDEPENDENT_CODE ON SOVERSION 1)
if(BUILD_SHARED_LIBS)
    target_compile_definitions(aco_policy PUBLIC ACO_SHARED PRIVATE ACO_BUILD)
endif()

install(TARGETS aco_policy EXPORT acoTargets)
install(FILES include/aco.h ../ggml/include/aco-row.h DESTINATION include)
install(EXPORT acoTargets NAMESPACE aco:: DESTINATION lib/cmake/aco)
