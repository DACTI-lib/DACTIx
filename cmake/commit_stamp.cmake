# ----------------------------------------------------------------------------------
# Writes <OUT>, a header that defines DACTI_GIT_COMMIT as the commit the source
# tree <SRC> is at, with "-dirty" when tracked files differ from it. Run by the
# dacti_commit target at every build, not at configure, so a rebuild after a
# pull carries the new commit; the header is rewritten only when its content
# changes, so nothing recompiles otherwise.
#
#   cmake -DSRC=<source dir> -DOUT=<header> -P cmake/commit_stamp.cmake
# ----------------------------------------------------------------------------------
execute_process(COMMAND git rev-parse --short HEAD
                WORKING_DIRECTORY ${SRC}
                OUTPUT_VARIABLE commit OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
execute_process(COMMAND git status --porcelain --untracked-files=no
                WORKING_DIRECTORY ${SRC}
                OUTPUT_VARIABLE dirty OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
if(NOT commit)
    set(commit "unknown")
elseif(dirty)
    set(commit "${commit}-dirty")
endif()

set(text "// written at every build by cmake/commit_stamp.cmake\n#define DACTI_GIT_COMMIT \"${commit}\"\n")
if(EXISTS ${OUT})
    file(READ ${OUT} old)
else()
    set(old "")
endif()
if(NOT old STREQUAL text)
    file(WRITE ${OUT} "${text}")
    message(STATUS "commit stamp: ${commit}")
endif()
