cmake_minimum_required ( VERSION 3.16 )
project ( fortran-saasbo LANGUAGES Fortran )

set ( CMAKE_Fortran_MODULE_DIRECTORY ${CMAKE_BINARY_DIR}/mod )
if ( NOT CMAKE_BUILD_TYPE )
  set ( CMAKE_BUILD_TYPE Release )
endif ()
# The RNG needs wrapping integer arithmetic; without this the optimizer folds
# splitmix64 to a constant and every seed yields an identical stream.
if ( CMAKE_Fortran_COMPILER_ID MATCHES "Intel" )
  set ( WRAP_FLAG "-fno-strict-overflow" )
else ()
  set ( WRAP_FLAG "-fwrapv" )
endif ()
set ( CMAKE_Fortran_FLAGS_RELEASE "-O3 ${WRAP_FLAG}" )
set ( CMAKE_Fortran_FLAGS "${CMAKE_Fortran_FLAGS} ${WRAP_FLAG}" )
set ( CMAKE_Fortran_FLAGS_DEBUG   "-g -O0 -check all -traceback" )

add_library ( saasbo STATIC
  src/rng_mo.f90
  src/gp_mo.f90
  src/nuts_mo.f90
  src/saasbo_mo.f90
)

#
# Linear algebra: the Fortran-95 BLAS/LAPACK interfaces (gemm, syrk, potrf, ...)
# rather than the F77 ones (dgemm, dsyrk, dpotrf, ...). They carry array shapes
# themselves, so the n / lda / ldb arguments vanish along with the commonest
# source of silent errors in this kind of code.
#
# MKL ships these as libmkl_{blas,lapack}95_lp64 plus blas95.mod / lapack95.mod.
# netlib LAPACK95 provides the same interfaces if MKL is unavailable; point
# LAPACK95_ROOT at it in that case.
#
set ( MKL_ROOT_DIR "$ENV{MKLROOT}" CACHE PATH "MKL installation root" )

if ( MKL_ROOT_DIR AND EXISTS "${MKL_ROOT_DIR}/include/mkl/intel64/lp64/lapack95.mod" )

  message ( STATUS "linear algebra: MKL f95 interfaces at ${MKL_ROOT_DIR}" )
  target_include_directories ( saasbo PUBLIC "${MKL_ROOT_DIR}/include/mkl/intel64/lp64" )
  target_link_directories ( saasbo PUBLIC "${MKL_ROOT_DIR}/lib/intel64" "${MKL_ROOT_DIR}/lib" )
  target_link_libraries ( saasbo PUBLIC
    mkl_lapack95_lp64
    mkl_blas95_lp64
    mkl_intel_lp64
    mkl_sequential
    mkl_core
    pthread m dl
  )

else ()

  message ( STATUS "linear algebra: MKL not found -- looking for netlib LAPACK95" )
  find_path ( LAPACK95_MOD_DIR lapack95.mod HINTS "$ENV{LAPACK95_ROOT}/include" /usr/include /usr/local/include )
  find_library ( LAPACK95_LIB NAMES lapack95 HINTS "$ENV{LAPACK95_ROOT}/lib" )
  find_package ( BLAS REQUIRED )
  find_package ( LAPACK REQUIRED )
  if ( NOT LAPACK95_MOD_DIR OR NOT LAPACK95_LIB )
    message ( FATAL_ERROR
      "The Fortran-95 BLAS/LAPACK interfaces are required.\n"
      "Install Intel MKL (and set MKLROOT), or netlib LAPACK95 (and set LAPACK95_ROOT)." )
  endif ()
  target_include_directories ( saasbo PUBLIC ${LAPACK95_MOD_DIR} )
  target_link_libraries ( saasbo PUBLIC ${LAPACK95_LIB} ${LAPACK_LIBRARIES} ${BLAS_LIBRARIES} )

endif ()

enable_testing ()

foreach ( t test_gradient test_nuts test_parity test_branin test_sampling test_simplex_bo )
  if ( EXISTS ${CMAKE_SOURCE_DIR}/test/${t}.f90 )
    add_executable ( ${t} test/${t}.f90 )
    target_link_libraries ( ${t} PRIVATE saasbo )
    add_test ( NAME ${t} COMMAND ${t} WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/test )
  endif ()
endforeach ()
