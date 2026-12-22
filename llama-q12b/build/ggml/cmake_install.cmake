# Install script for directory: /c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml

# Set the install prefix
if(NOT DEFINED CMAKE_INSTALL_PREFIX)
  set(CMAKE_INSTALL_PREFIX "/usr/local")
endif()
string(REGEX REPLACE "/$" "" CMAKE_INSTALL_PREFIX "${CMAKE_INSTALL_PREFIX}")

# Set the install configuration name.
if(NOT DEFINED CMAKE_INSTALL_CONFIG_NAME)
  if(BUILD_TYPE)
    string(REGEX REPLACE "^[^A-Za-z0-9_]+" ""
           CMAKE_INSTALL_CONFIG_NAME "${BUILD_TYPE}")
  else()
    set(CMAKE_INSTALL_CONFIG_NAME "Release")
  endif()
  message(STATUS "Install configuration: \"${CMAKE_INSTALL_CONFIG_NAME}\"")
endif()

# Set the component getting installed.
if(NOT CMAKE_INSTALL_COMPONENT)
  if(COMPONENT)
    message(STATUS "Install component: \"${COMPONENT}\"")
    set(CMAKE_INSTALL_COMPONENT "${COMPONENT}")
  else()
    set(CMAKE_INSTALL_COMPONENT)
  endif()
endif()

# Is this installation the result of a crosscompile?
if(NOT DEFINED CMAKE_CROSSCOMPILING)
  set(CMAKE_CROSSCOMPILING "FALSE")
endif()

# Set path to fallback-tool for dependency-resolution.
if(NOT DEFINED CMAKE_OBJDUMP)
  set(CMAKE_OBJDUMP "/usr/bin/objdump.exe")
endif()

if(NOT CMAKE_INSTALL_LOCAL_ONLY)
  # Include the install script for the subdirectory.
  include("/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/ggml/src/cmake_install.cmake")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE STATIC_LIBRARY OPTIONAL FILES "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/ggml/src/libggml.dll.a")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE SHARED_LIBRARY FILES "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/bin/msys-ggml-1.dll")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/msys-ggml-1.dll" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/msys-ggml-1.dll")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip.exe" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/msys-ggml-1.dll")
    endif()
  endif()
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/include" TYPE FILE FILES
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-cpu.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-alloc.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-backend.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-blas.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-cann.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-cpp.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-cuda.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-opt.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-metal.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-rpc.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-virtgpu.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-sycl.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-vulkan.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-webgpu.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-zendnn.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/ggml-openvino.h"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/ggml/include/gguf.h"
    )
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib" TYPE STATIC_LIBRARY OPTIONAL FILES "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/ggml/src/libggml-base.dll.a")
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/bin" TYPE SHARED_LIBRARY FILES "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/bin/msys-ggml-base-1.dll")
  if(EXISTS "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/msys-ggml-base-1.dll" AND
     NOT IS_SYMLINK "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/msys-ggml-base-1.dll")
    if(CMAKE_INSTALL_DO_STRIP)
      execute_process(COMMAND "/usr/bin/strip.exe" "$ENV{DESTDIR}${CMAKE_INSTALL_PREFIX}/bin/msys-ggml-base-1.dll")
    endif()
  endif()
endif()

if(CMAKE_INSTALL_COMPONENT STREQUAL "Unspecified" OR NOT CMAKE_INSTALL_COMPONENT)
  file(INSTALL DESTINATION "${CMAKE_INSTALL_PREFIX}/lib/cmake/ggml" TYPE FILE FILES
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/ggml/ggml-config.cmake"
    "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/ggml/ggml-config-version.cmake"
    )
endif()

string(REPLACE ";" "\n" CMAKE_INSTALL_MANIFEST_CONTENT
       "${CMAKE_INSTALL_MANIFEST_FILES}")
if(CMAKE_INSTALL_LOCAL_ONLY)
  file(WRITE "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/ggml/install_local_manifest.txt"
     "${CMAKE_INSTALL_MANIFEST_CONTENT}")
endif()
