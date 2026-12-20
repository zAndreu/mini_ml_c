cmake_minimum_required(VERSION 3.16)
project(mini_ml_c VERSION 1.1.0 LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(ML_USE_FLOAT "Compilar usando float en lugar de double" OFF)
option(ML_OPENMP    "Habilitar paralelismo con OpenMP" ON)
option(ML_SANITIZE  "Habilitar AddressSanitizer y UndefinedBehaviorSanitizer" OFF)
option(ML_NATIVE    "Optimizar para la CPU local (-march=native)" ON)

add_library(mini_ml STATIC
    src/matrix.c
    src/mini_ml.c
    src/rng.c
    src/memory.c
)

target_include_directories(mini_ml PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)

if(ML_USE_FLOAT)
  target_compile_definitions(mini_ml PUBLIC ML_USE_FLOAT)
endif()

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(mini_ml PUBLIC -Wall -Wextra -Wpedantic)
  if(ML_SANITIZE)
    target_compile_options(mini_ml PUBLIC -g -O0 -fno-omit-frame-pointer -fsanitize=address,undefined)
    target_link_options(mini_ml PUBLIC -fsanitize=address,undefined)
  else()
    target_compile_options(mini_ml PUBLIC -O3)
    if(ML_NATIVE)
      target_compile_options(mini_ml PUBLIC -march=native)
    endif()
  endif()
endif()

if(NOT MSVC)
  target_link_libraries(mini_ml PUBLIC m)
endif()

if(ML_OPENMP AND NOT ML_SANITIZE)
  find_package(OpenMP)
  if(OpenMP_C_FOUND)
    target_link_libraries(mini_ml PUBLIC OpenMP::OpenMP_C)
  elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(mini_ml PUBLIC -Wno-unknown-pragmas)
  endif()
elseif(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(mini_ml PUBLIC -Wno-unknown-pragmas)
endif()

add_executable(main src/main.c)
target_link_libraries(main PRIVATE mini_ml)

enable_testing()
set(ML_TEST_NAMES
    test_scalar
    test_linear_matrix
    test_multi_linear_matrix
    test_logistic_matrix
    test_neuronal_network
    test_nn_funciones
)

foreach(test_name IN LISTS ML_TEST_NAMES)
  add_executable(${test_name} test/${test_name}.c)
  target_link_libraries(${test_name} PRIVATE mini_ml)
  add_test(NAME ${test_name} COMMAND ${test_name})
endforeach()

add_executable(test_core test/test_score.c)
target_link_libraries(test_core PRIVATE mini_ml)
add_test(NAME test_core COMMAND test_core)
