if(NOT DEFINED TARGET_NAME)
    message(FATAL_ERROR "TARGET_NAME is required. Pass -DTARGET_NAME=<target> to cmake.")
endif()

set(name ${TARGET_NAME})

# ----------------------------------------------------------------------------------
# Every .cpp in the example directory becomes its own executable, named after
# the file. Most examples are a single main(); a case that also ships a study
# (shock_tube / shock_tube_study) gets both built from one -DTARGET_NAME.
# ----------------------------------------------------------------------------------
file(GLOB example_sources CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/${name}/*.cpp)

if(NOT example_sources)
    message(FATAL_ERROR "No .cpp found in example/${name}")
endif()

# the commit a timed run records (driver/profile.hpp), stamped at every build:
# a header rewritten when the commit changes, which the sources then depend on
set(commit_dir ${CMAKE_BINARY_DIR}/generated)
add_custom_target(dacti_commit ALL
    COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_SOURCE_DIR} -DOUT=${commit_dir}/dacti_commit.hpp
            -P ${CMAKE_SOURCE_DIR}/cmake/commit_stamp.cmake
    BYPRODUCTS ${commit_dir}/dacti_commit.hpp
    COMMENT "Stamping the commit"
    VERBATIM)

foreach(src ${example_sources})
    get_filename_component(exe ${src} NAME_WE)

    add_executable(${exe} ${src})
    target_link_libraries(${exe} PRIVATE dacti)
    target_include_directories(${exe} PRIVATE ${commit_dir} ${CMAKE_CURRENT_SOURCE_DIR}/_common)    # options.hpp
    add_dependencies(${exe} dacti_commit)

    if(ENABLE_NLSS)
        target_link_libraries(${exe} PRIVATE nlss)    # also defines ENABLE_NLSS
    endif()
endforeach()
