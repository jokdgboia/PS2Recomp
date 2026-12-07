# Applies PATCH (a git diff) to the current directory, a FetchContent source,
# once: a source that already has it is left alone (re-configures run the
# patch step again).
#   cmake -DPATCH=<file> -P apply_patch.cmake
execute_process(COMMAND git apply --reverse --check "${PATCH}"
                RESULT_VARIABLE already_applied OUTPUT_QUIET ERROR_QUIET)
if(NOT already_applied EQUAL 0)
    execute_process(COMMAND git apply "${PATCH}" RESULT_VARIABLE failed)
    if(NOT failed EQUAL 0)
        message(FATAL_ERROR "Could not apply ${PATCH}")
    endif()
endif()
