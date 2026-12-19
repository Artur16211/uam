# uam without meson: the static library 'uamlib' (compiler core + uam_api.h), for programs that compile
# GLSL to DKSH at run time (desktop and Switch). Mirrors meson.build and its subdir()s; the bison, flex and
# mako outputs are committed in generated/ (tools/generate.sh). See LIBRARY.md.
# Used from another project (add_subdirectory) or on its own (cmake -S <uam>):
#   the 'uam' command line tool (target uam_tool) is defined on desktop builds, built only on request
cmake_minimum_required(VERSION 3.20)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  project(uam C CXX)
  if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
  endif()
endif()

set(UAM_DIR ${CMAKE_CURRENT_SOURCE_DIR})
set(UAM_MESA ${UAM_DIR}/mesa-imported)
set(UAM_GEN ${UAM_DIR}/generated)

set(UAM_SOURCES
  ${UAM_DIR}/source/compiler_iface.cpp
  ${UAM_DIR}/source/glsl_frontend.cpp
  ${UAM_DIR}/source/mini-os.c
  ${UAM_DIR}/source/tgsi_support.cpp
  ${UAM_DIR}/uam_api.cpp
  # generated (glsl/meson.build, glsl/glcpp/meson.build)
  ${UAM_GEN}/glsl/glsl_parser.cpp
  ${UAM_GEN}/glsl/glsl_lexer.cpp
  ${UAM_GEN}/glsl/glcpp/glcpp-parse.c
  ${UAM_GEN}/glsl/glcpp/glcpp-lex.c
  ${UAM_MESA}/glsl/glcpp/pp.c)

# the plain file lists of mesa-imported/*/meson.build
foreach(sub codegen tgsi util cso_cache glsl compiler program state_tracker main)
  file(READ ${UAM_MESA}/${sub}/meson.build _mb)
  string(REGEX MATCHALL "files\\(([^)]*)\\)" _blocks "${_mb}")
  foreach(_block IN LISTS _blocks)
    string(REGEX MATCHALL "'[^']+'" _names "${_block}")
    foreach(_n IN LISTS _names)
      string(REPLACE "'" "" _n "${_n}")
      if(_n MATCHES "\\.(c|cpp)$")
        list(APPEND UAM_SOURCES ${UAM_MESA}/${sub}/${_n})
      endif()
    endforeach()
  endforeach()
  # a source list change must re-run the configure
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${UAM_MESA}/${sub}/meson.build)
endforeach()

add_library(uamlib STATIC ${UAM_SOURCES})
target_include_directories(uamlib PUBLIC ${UAM_DIR})  # uam_api.h
target_include_directories(uamlib PRIVATE ${UAM_DIR}/source ${UAM_MESA} ${UAM_GEN} ${UAM_GEN}/glsl ${UAM_GEN}/glsl/glcpp)
# meson.build's project options: c99 / c++11 (flex output uses 'register', gone in C++17), release asserts
set_target_properties(uamlib PROPERTIES C_STANDARD 99 C_EXTENSIONS OFF CXX_STANDARD 11 CXX_EXTENSIONS OFF
                                        POSITION_INDEPENDENT_CODE ON)
target_compile_definitions(uamlib PRIVATE "PACKAGE_STRING=\"uam 1.1.0\"" DESKTOP _USE_MATH_DEFINES _GNU_SOURCE
                                          $<$<NOT:$<BOOL:${WIN32}>>:HAVE_POSIX_MEMALIGN>
                                          # always: Mesa's asserts abort, and a Debug build of the program must not
                                          NDEBUG)
# Windows hosts (MinGW): strchrnul from compat/windows.h, aligned memory from
# _aligned_malloc (PIPE_OS_WINDOWS) instead of posix_memalign.
if(WIN32)
  target_compile_options(uamlib PRIVATE -include ${UAM_DIR}/compat/windows.h)
endif()
target_compile_options(uamlib PRIVATE -ffunction-sections -fdata-sections -w -O2
                                      $<$<COMPILE_LANGUAGE:C>:-Werror=implicit-function-declaration>)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Windows" AND NOT DEFINED NX_ROOT AND NOT NINTENDO_SWITCH)
  find_package(Threads REQUIRED)
  target_link_libraries(uamlib PUBLIC Threads::Threads)  # c11/threads.h: pthread mutexes
endif()

if(NOT DEFINED NX_ROOT AND NOT NINTENDO_SWITCH)
  # the uam command line tool, linked against uamlib
  add_executable(uam_tool EXCLUDE_FROM_ALL ${UAM_DIR}/source/main.cpp)
  target_include_directories(uam_tool PRIVATE ${UAM_DIR}/source ${UAM_MESA} ${UAM_GEN} ${UAM_GEN}/glsl)
  target_compile_definitions(uam_tool PRIVATE "PACKAGE_STRING=\"uam 1.1.0\"" DESKTOP NDEBUG)
  set_target_properties(uam_tool PROPERTIES OUTPUT_NAME uam CXX_STANDARD 11)
  target_compile_options(uam_tool PRIVATE -w)
  target_link_libraries(uam_tool PRIVATE uamlib)
endif()
