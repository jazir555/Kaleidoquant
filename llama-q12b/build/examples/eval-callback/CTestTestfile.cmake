# CMake generated Testfile for 
# Source directory: /c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/examples/eval-callback
# Build directory: /c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/examples/eval-callback
# 
# This file includes the relevant testing commands required for 
# testing this directory and lists subdirectories to be tested as well.
add_test("test-eval-callback-download-model" "/usr/bin/cmake.exe" "-DREPO=ggml-org-dev/stories15M" "-DDEST=/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/stories15M-q4_0.gguf" "-DNAME=stories15M-q4_0.gguf" "-DHASH=SHA256=66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739" "-P" "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/cmake/download-models.cmake")
set_tests_properties("test-eval-callback-download-model" PROPERTIES  FIXTURES_SETUP "test-eval-callback-download-model" _BACKTRACE_TRIPLES "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/examples/eval-callback/CMakeLists.txt;17;add_test;/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/examples/eval-callback/CMakeLists.txt;0;")
add_test("test-eval-callback" "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/bin/llama-eval-callback.exe" "-m" "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/build/stories15M-q4_0.gguf" "--prompt" "hello" "--seed" "42" "-ngl" "0")
set_tests_properties("test-eval-callback" PROPERTIES  FIXTURES_REQUIRED "test-eval-callback-download-model" _BACKTRACE_TRIPLES "/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/examples/eval-callback/CMakeLists.txt;25;add_test;/c/Users/mmeadow/AppData/Local/Temp/kilo/llama-q12b/examples/eval-callback/CMakeLists.txt;0;")
