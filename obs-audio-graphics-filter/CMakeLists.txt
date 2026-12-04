cmake_minimum_required(VERSION 3.16)
project(obs-audio-graphics-filter VERSION 0.1.0 LANGUAGES CXX)

find_package(PkgConfig REQUIRED)
pkg_check_modules(LIBOBS REQUIRED libobs)

add_library(obs-audio-graphics-filter MODULE plugin.cpp)
target_compile_features(obs-audio-graphics-filter PRIVATE cxx_std_17)
target_compile_options(obs-audio-graphics-filter PRIVATE -Wall -Wextra -Wpedantic)
target_include_directories(obs-audio-graphics-filter PRIVATE ${LIBOBS_INCLUDE_DIRS})
target_link_directories(obs-audio-graphics-filter PRIVATE ${LIBOBS_LIBRARY_DIRS})
target_link_libraries(obs-audio-graphics-filter PRIVATE ${LIBOBS_LIBRARIES} m)

set_target_properties(obs-audio-graphics-filter PROPERTIES
    PREFIX ""
    OUTPUT_NAME "obs-audio-graphics-filter"
)

include(GNUInstallDirs)
install(TARGETS obs-audio-graphics-filter LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}/obs-plugins)
install(FILES audio-spectrum.effect DESTINATION ${CMAKE_INSTALL_DATADIR}/obs/obs-plugins/obs-audio-graphics-filter)
