cmake_minimum_required(VERSION 3.24)
project(nanorecon_native LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${OUTPUT_DIR}/nabuxx")

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module NumPy)
find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP REQUIRED COMPONENTS CXX)
find_package(Threads REQUIRED)
find_package(CUDAToolkit REQUIRED)

add_library(hdf5_dependencies INTERFACE)
add_library(fftw_dependencies INTERFACE)
if(APT_ROOT)
    set(apt_include "${APT_ROOT}/usr/include")
    set(apt_lib "${APT_ROOT}/usr/lib/${CMAKE_LIBRARY_ARCHITECTURE}")
    target_include_directories(hdf5_dependencies SYSTEM INTERFACE "${apt_include}/hdf5/serial")
    target_link_libraries(hdf5_dependencies INTERFACE "${apt_lib}/libhdf5_serial.so")
    target_include_directories(fftw_dependencies SYSTEM INTERFACE "${apt_include}")
    target_link_libraries(fftw_dependencies INTERFACE
        "${apt_lib}/libfftw3.so" "${apt_lib}/libfftw3f.so" "${apt_lib}/libfftw3f_threads.so"
    )
else()
    find_package(HDF5 REQUIRED COMPONENTS C)
    find_package(PkgConfig REQUIRED)
    pkg_check_modules(FFTW REQUIRED IMPORTED_TARGET fftw3 fftw3f)
    find_library(FFTW_THREADS NAMES fftw3f_threads HINTS ${FFTW_LIBRARY_DIRS} REQUIRED)
    target_link_libraries(hdf5_dependencies INTERFACE HDF5::HDF5)
    target_link_libraries(fftw_dependencies INTERFACE PkgConfig::FFTW "${FFTW_THREADS}")
endif()
target_link_libraries(fftw_dependencies INTERFACE Threads::Threads)

set(accumulator "${NABUXX_SRC}/gridded_accumulator/gridded_accumulator")
set(etf "${NABUXX_SRC}/gridded_accumulator/etfscan")
set(ghbp "${NABUXX_SRC}/ghbp")
set(ccd "${NABUXX_SRC}/ccd/ccd")
set(paganin "${NABUXX_SRC}/paganin/paganin")

add_library(nabuxx_headers INTERFACE)
foreach(dep IN ITEMS HighFive fmt xtensor xtensor-python xtl)
    target_include_directories(nabuxx_headers SYSTEM INTERFACE "${NABUXX_SRC}/external/${dep}/include")
endforeach()

add_library(ccd_core STATIC "${ccd}/ccd_filter.cpp" "${ccd}/log_filter.cpp")
target_include_directories(ccd_core PUBLIC "${ccd}")
target_link_libraries(ccd_core PUBLIC nabuxx_headers OpenMP::OpenMP_CXX)

add_library(paganin_core STATIC "${paganin}/paganin_filter.cpp")
target_include_directories(paganin_core PUBLIC "${paganin}")
target_link_libraries(paganin_core PUBLIC fftw_dependencies OpenMP::OpenMP_CXX)

add_library(etfscan_lib SHARED "${etf}/etfscan.cpp" "${etf}/span_info.cpp" "${etf}/build_all_merits.cpp")
target_include_directories(etfscan_lib PUBLIC "${etf}")
target_link_libraries(etfscan_lib
    PUBLIC nabuxx_headers hdf5_dependencies OpenMP::OpenMP_CXX
    PRIVATE fftw_dependencies pybind11::module Python::NumPy ${CMAKE_DL_LIBS}
)
pybind11_add_module(etfscan NO_EXTRAS "${etf}/etfscan_wrapper.cpp")
target_link_libraries(etfscan PRIVATE etfscan_lib Python::NumPy)

pybind11_add_module(gridded_accumulator NO_EXTRAS
    "${accumulator}/gridded_accumulator.cpp"
    "${accumulator}/gridded_accumulator_wrap.cpp"
    "${accumulator}/utilities.cpp"
    "${accumulator}/rebalance.cpp"
    "${accumulator}/fbp_ramp_mirror_fftw_omp.cpp"
    "${accumulator}/beam_profile_epr_retrieval.cpp"
    "${accumulator}/beam_profile_epr_retrieval_cuda.cu"
)
set_target_properties(gridded_accumulator PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
target_link_libraries(gridded_accumulator PRIVATE
    etfscan_lib ccd_core paganin_core Python::NumPy CUDA::cudart CUDA::cufft
)

function(add_ghbp name sources output)
    add_library("${name}" SHARED "${sources}/ghbp_cuda.cu" "${sources}/fbp_cuda.cu")
    set_target_properties("${name}" PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON
        LIBRARY_OUTPUT_DIRECTORY "${output}"
        OUTPUT_NAME ghbp_cuda
    )
    target_include_directories("${name}" PUBLIC "${ghbp}" "${accumulator}" PRIVATE "${sources}")
    target_link_libraries("${name}" PUBLIC CUDA::cudart CUDA::cuda_driver)
endfunction()

add_ghbp(ghbp_cuda "${ghbp}" "${OUTPUT_DIR}/nabuxx")
pybind11_add_module(ghbp_cuda_py NO_EXTRAS "${ghbp}/ghbp_cuda_wrap.cpp")
target_link_libraries(ghbp_cuda_py PRIVATE ghbp_cuda)
# Use a runpath so a child process can pick a variant using LD_LIBRARY_PATH.
set_target_properties(ghbp_cuda_py PROPERTIES BUILD_RPATH "$ORIGIN")

foreach(kind IN ITEMS keys_cubic lanczos3)
    set(target "ghbp_cuda_${kind}")
    add_ghbp("${target}" "${VARIANT_SRC}" "${OUTPUT_DIR}/${kind}")
    string(TOUPPER "${kind}" kind_upper)
    target_compile_definitions("${target}" PRIVATE "NANORECON_${kind_upper}")
    target_include_directories("${target}" PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
endforeach()

foreach(helper IN ITEMS rectify forward)
    add_library("${helper}" SHARED "${helper}.cpp")
    set_target_properties("${helper}" PROPERTIES PREFIX "" LIBRARY_OUTPUT_DIRECTORY "${OUTPUT_DIR}")
    target_compile_options("${helper}" PRIVATE -march=native)
    target_link_libraries("${helper}" PRIVATE OpenMP::OpenMP_CXX)
endforeach()

foreach(projector IN ITEMS roi_bp roi_ghbp)
    foreach(target IN ITEMS ${projector} ${projector}_lanczos3)
        add_library(${target} SHARED ${projector}.cu)
        set_target_properties(${target} PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${OUTPUT_DIR}")
        target_include_directories(${target} PRIVATE "${VARIANT_SRC}" "${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(${target} PRIVATE CUDA::cudart)
    endforeach()
    target_compile_definitions(${projector}_lanczos3 PRIVATE NANORECON_LANCZOS3)
endforeach()

add_executable(phase_impulse phase_impulse.cpp)
target_link_libraries(phase_impulse PRIVATE paganin_core)
set_target_properties(phase_impulse PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${OUTPUT_DIR}")
