## build dacti library
add_library(dacti)

target_sources(dacti
    PRIVATE
        src/driver/driver.cpp
        src/io/load_csv.cpp
        src/io/load_vts.cpp
        src/mesh/face.cpp
        src/mesh/mesh.cpp
        src/mesh/object.cpp
        src/physics/fluid.cpp
        src/solver/solver.cpp
        src/tree/tree.cpp
)

target_include_directories(dacti
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_compile_features(dacti PUBLIC cxx_std_20)

target_compile_options(dacti
    PRIVATE
        $<$<CXX_COMPILER_ID:GNU,Clang>: -Wall -Wextra -Wpedantic>
)

## link to extern libs
target_link_libraries(dacti
    PUBLIC
        Eigen3::Eigen
        igl::core
        MPI::MPI_CXX
        spdlog::spdlog
        tomlplusplus::tomlplusplus
        VTK::CommonCore
        VTK::CommonDataModel
        VTK::FiltersCore
        VTK::FiltersGeneral
        VTK::FiltersModeling
        VTK::FiltersFlowPaths
        VTK::FiltersSources
        VTK::IOGeometry
        VTK::IOXML
)
