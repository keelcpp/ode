cmake_minimum_required(VERSION 3.21)
project(keel_ode VERSION 0.1.0 LANGUAGES CXX)

option(KEEL_ODE_NO_EXCEPTIONS_RTTI "Compile keel_ode without C++ exceptions and RTTI" OFF)
option(KEEL_ODE_BUILD_TESTS "Build keel_ode unit tests and header purity checks" ${PROJECT_IS_TOP_LEVEL})

if(NOT TARGET keel::keel)
    find_package(keel QUIET CONFIG)
endif()
if(NOT TARGET keel::keel)
    include(FetchContent)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/../keel/CMakeLists.txt" AND NOT DEFINED FETCHCONTENT_SOURCE_DIR_KEEL)
        set(FETCHCONTENT_SOURCE_DIR_KEEL "${CMAKE_CURRENT_SOURCE_DIR}/../keel" CACHE PATH "Local keel checkout")
    endif()
    if(KEEL_ODE_NO_EXCEPTIONS_RTTI)
        set(KEEL_NO_EXCEPTIONS_RTTI ON CACHE BOOL "" FORCE)
    endif()
    FetchContent_Declare(
        keel
        GIT_REPOSITORY https://github.com/keelcpp/keel.git
        GIT_TAG        [main 09b2db0] Standardize keel core API 1.0  16 files changed, 202 insertions(+), 229 deletions(-) PUSHED keel -> 09b2db03456bb1ca0f59d2fdd08c4ba3b3ed7623 09b2db03456bb1ca0f59d2fdd08c4ba3b3ed7623
    )
    FetchContent_MakeAvailable(keel)
endif()

add_library(keel_ode STATIC
    src/ode.cpp
)
add_library(keel::ode ALIAS keel_ode)

target_link_libraries(keel_ode PUBLIC keel::keel)

target_compile_features(keel_ode PUBLIC cxx_std_20)
set_target_properties(keel_ode PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
    POSITION_INDEPENDENT_CODE ON
)

target_include_directories(keel_ode PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

if(MSVC)
    target_compile_options(keel_ode PRIVATE /W4 /utf-8)
    if(KEEL_ODE_NO_EXCEPTIONS_RTTI)
        string(REGEX REPLACE "/EH[a-z]+" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        string(REGEX REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        target_compile_options(keel_ode PUBLIC /EHs-c- /GR-)
        target_compile_definitions(keel_ode PUBLIC _HAS_EXCEPTIONS=0)
    endif()
else()
    target_compile_options(keel_ode PRIVATE -Wall -Wextra -Wpedantic)
    if(KEEL_ODE_NO_EXCEPTIONS_RTTI)
        target_compile_options(keel_ode PUBLIC -fno-exceptions -fno-rtti)
    endif()
endif()

if(KEEL_ODE_BUILD_TESTS)
    enable_testing()
endif()

if(COMMAND keel_enforce_guidelines)
    keel_enforce_guidelines(keel_ode
        SCOPE ALL
        BAN_RAW_INTS ALL
        BAN_RAW_FLOATS ALL
        HEADERS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/include"
        STANDALONE_HEADERS ${KEEL_ODE_BUILD_TESTS}
        TEST_NAME test_guidelines_headers
        WARNINGS OFF
    )
endif()

include(CMakePackageConfigHelpers)
install(TARGETS keel_ode EXPORT keel_odeTargets
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)
install(DIRECTORY include/keel DESTINATION include)
install(EXPORT keel_odeTargets
    FILE keel_odeTargets.cmake
    NAMESPACE keel::
    DESTINATION lib/cmake/keel_ode
)
configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/keel_odeConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_odeConfig.cmake"
    INSTALL_DESTINATION lib/cmake/keel_ode
)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/keel_odeConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)
install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/keel_odeConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/keel_odeConfigVersion.cmake"
    DESTINATION lib/cmake/keel_ode
)

if(KEEL_ODE_BUILD_TESTS)
    enable_testing()

    add_executable(test_ode tests/test_ode.cpp)
    target_link_libraries(test_ode PRIVATE keel::ode)
    if(MSVC)
        target_compile_options(test_ode PRIVATE /W4 /utf-8)
    else()
        target_compile_options(test_ode PRIVATE -Wall -Wextra -Wpedantic)
    endif()
    if(COMMAND keel_enforce_guidelines)
        keel_enforce_guidelines(test_ode
            SCOPE ALL
            BAN_RAW_INTS ALL
            BAN_RAW_FLOATS ALL
            WARNINGS OFF
        )
    endif()
    add_test(NAME test_ode COMMAND test_ode)

    get_target_property(KEEL_CORE_INC_DIRS keel::keel INTERFACE_INCLUDE_DIRECTORIES)
    set(KEEL_CORE_INC_CLEAN "")
    foreach(IDIR IN LISTS KEEL_CORE_INC_DIRS)
        string(REGEX REPLACE "\\$<BUILD_INTERFACE:([^>]+)>" "\\1" IDIR_STRIPPED "${IDIR}")
        if(NOT IDIR_STRIPPED MATCHES "\\$<INSTALL_INTERFACE:" AND EXISTS "${IDIR_STRIPPED}")
            list(APPEND KEEL_CORE_INC_CLEAN "${IDIR_STRIPPED}")
        endif()
    endforeach()
    string(REPLACE ";" "|" KEEL_DEP_INC_JOINED "${KEEL_CORE_INC_CLEAN}")
    string(REPLACE ";" "|" KEEL_STD_INC_JOINED "${CMAKE_CXX_STANDARD_INCLUDE_DIRECTORIES}")

    add_test(
        NAME test_header_purity
        COMMAND ${CMAKE_COMMAND}
            "-DKEEL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include"
            "-DKEEL_DEP_INC_DIRS=${KEEL_DEP_INC_JOINED}"
            "-DCOMPILER_PATH=${CMAKE_CXX_COMPILER}"
            "-DCOMPILER_ID=${CMAKE_CXX_COMPILER_ID}"
            "-DSTD_INC_DIRS=${KEEL_STD_INC_JOINED}"
            "-DCMAKE_BINARY_DIR=${CMAKE_CURRENT_BINARY_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderPurity.cmake"
    )
endif()
