cmake_minimum_required(VERSION 3.20)
project(DACTI LANGUAGES CXX)

## for vscode language server
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

## build options
option(ENABLE_NLSS "Enable nlss" OFF)
option(ENABLE_TEST "Enable test" OFF)

# a checkout without lib-nlss/ or test/ builds without them
if(ENABLE_NLSS AND NOT EXISTS ${CMAKE_SOURCE_DIR}/lib-nlss)
    message(WARNING "ENABLE_NLSS ignored: no lib-nlss/ in this checkout")
    set(ENABLE_NLSS OFF)
endif()
if(ENABLE_TEST AND NOT EXISTS ${CMAKE_SOURCE_DIR}/test)
    message(WARNING "ENABLE_TEST ignored: no test/ in this checkout")
    set(ENABLE_TEST OFF)
endif()

## external dependencies
include(FetchContent)
# ----- toml++ -----
FetchContent_Declare(
    tomlplusplus
    GIT_REPOSITORY https://github.com/marzer/tomlplusplus.git
    GIT_TAG v3.4.0
)
FetchContent_MakeAvailable(tomlplusplus)
# ----- spdlog -----
FetchContent_Declare(
    spdlog
    GIT_REPOSITORY https://github.com/gabime/spdlog.git
    GIT_TAG v1.13.0
)
FetchContent_MakeAvailable(spdlog)
# ----- libigl -----
FetchContent_Declare(
    libigl
    GIT_REPOSITORY https://github.com/libigl/libigl.git
    GIT_TAG v2.6.0
)
FetchContent_MakeAvailable(libigl)
# ----- vtk --------
find_package(VTK 9.4 REQUIRED COMPONENTS
    CommonCore
    CommonDataModel
    FiltersCore
    FiltersGeneral
    FiltersModeling
    FiltersFlowPaths
    FiltersSources
    IOGeometry
    IOXML
)
# ----- MPI ---------
find_package(MPI REQUIRED)
# ----- torch -------
if(ENABLE_NLSS)
    find_package(Torch REQUIRED)
endif()

## build libraries
add_subdirectory(lib-dacti)

if(ENABLE_NLSS)
    add_subdirectory(lib-nlss)
endif()

## build tests or examples
if(ENABLE_TEST)
    enable_testing()
    add_subdirectory(test)
else()
    add_subdirectory(example)
endif()