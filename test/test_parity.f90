!
! Parity of the Fortran implementation against the Python reference, plus a
! like-for-like speed comparison.
!
! Both sides evaluate the SAME test set at the SAME hyperparameter points, and
! the timing loop runs the identical workload, so the speed numbers come from
! one benchmark rather than two loosely comparable ones.
!
program test_parity

  use, intrinsic :: iso_fortran_env, only: real64, int64
  use gp_mo,     only: gp_ty
  use saasbo_mo, only: saas_target_ty

  implicit none

  integer, parameter :: dp = real64

  ! Parity tolerance. The two implementations use different BLAS paths -- the
  ! Fortran side forms r2 from a Gram product, Python from explicit
  ! differences -- so agreement is expected near, not at, machine epsilon.
  real(dp), parameter :: TOL_REL = 1.0e-10_dp

  integer  :: n, d, n_theta, repeats
  real(dp) :: tau0
  real(dp), allocatable :: x(:,:), y(:), thetas(:,:)
  real(dp), allocatable :: rho(:), grad(:), g_prior(:)
  real(dp), allocatable :: py_glml(:), py_glp(:)
  real(dp) :: s2, noise, lml, lp, py_lml, py_lp
  real(dp) :: err, worst_lml, worst_glml, worst_lp, worst_glp
  integer  :: i, j, u, nfail
  integer(int64) :: c0, c1, rate
  real(dp) :: t_fortran, t_python
  type(gp_ty)          :: gp
  type(saas_target_ty) :: tgt
  logical  :: ok

  ! ---- read the shared test set -------------------------------------------
  open( newunit = u, file = 'parity_input.txt', status = 'old', action = 'read' )
  read( u, * ) n, d, n_theta, tau0, repeats
  allocate( x(n,d), y(n), thetas(n_theta,d+3) )
  do i = 1, n
    read( u, * ) x(i,:)
  end do
  read( u, * ) y
  do i = 1, n_theta
    read( u, * ) thetas(i,:)
  end do
  close( u )

  allocate( rho(d), grad(d+2), g_prior(d+3), py_glml(d+2), py_glp(d+3) )

  call gp%set_data( x, y )
  tgt%d    = d
  tgt%tau0 = tau0

  write( *, '(a)' ) 'parity: Fortran vs Python reference'
  write( *, '(a,i0,a,i0,a,i0,a)' ) '  test set n=', n, ' d=', d, ', ', n_theta, ' hyperparameter points'
  write( *, '(a,es9.2)' ) '  relative tolerance ', TOL_REL
  write( *, '(a)' ) ''

  ! ---- compare against the Python values ----------------------------------
  open( newunit = u, file = 'parity_python.txt', status = 'old', action = 'read' )
  nfail      = 0
  worst_lml  = 0.0_dp
  worst_glml = 0.0_dp
  worst_lp   = 0.0_dp
  worst_glp  = 0.0_dp

  do i = 1, n_theta
    read( u, * ) py_lml
    read( u, * ) py_glml
    read( u, * ) py_lp
    read( u, * ) py_glp

    s2    = exp( thetas(i,1) )
    noise = exp( thetas(i,2) )
    do j = 1, d
      rho(j) = exp( thetas(i,3+j) )
    end do

    call gp%logml( rho, s2, noise, lml, grad, ok )
    if ( .not. ok ) then
      write( *, '(a,i0)' ) '  FAIL  non positive-definite K at point ', i
      nfail = nfail + 1
      cycle
    end if
    call tgt%log_prior( thetas(i,:), lp, g_prior )

    err = abs( lml - py_lml ) / max( abs( py_lml ), 1.0_dp )
    worst_lml = max( worst_lml, err )
    err = maxval( abs( grad - py_glml ) / max( abs( py_glml ), 1.0_dp ) )
    worst_glml = max( worst_glml, err )
    err = abs( lp - py_lp ) / max( abs( py_lp ), 1.0_dp )
    worst_lp = max( worst_lp, err )
    err = maxval( abs( g_prior - py_glp ) / max( abs( py_glp ), 1.0_dp ) )
    worst_glp = max( worst_glp, err )

    write( *, '(a,i0,a,f16.8,a,f16.8)' ) &
      '  point ', i, '   logML fortran ', lml, '   python ', py_lml
  end do
  close( u )

  write( *, '(a)' ) ''
  call report( 'logML          ', worst_lml,  nfail )
  call report( 'd logML/dtheta ', worst_glml, nfail )
  call report( 'log prior      ', worst_lp,   nfail )
  call report( 'd prior/dtheta ', worst_glp,  nfail )

  ! ---- speed, identical workload ------------------------------------------
  s2    = exp( thetas(1,1) )
  noise = exp( thetas(1,2) )
  do j = 1, d
    rho(j) = exp( thetas(1,3+j) )
  end do

  call gp%logml( rho, s2, noise, lml, grad, ok )        ! warm up

  call system_clock( c0, rate )
  do i = 1, repeats
    call gp%logml( rho, s2, noise, lml, grad, ok )
  end do
  call system_clock( c1 )
  t_fortran = real( c1 - c0, dp ) / real( rate, dp ) / real( repeats, dp )

  open( newunit = u, file = 'parity_python_timing.txt', status = 'old', action = 'read' )
  read( u, * ) t_python
  close( u )

  write( *, '(a)' ) ''
  write( *, '(a)' ) 'speed: logML + gradient, identical workload'
  write( *, '(a,i0)' )      '  repeats           ', repeats
  write( *, '(a,f12.5,a)' ) '  python            ', t_python  * 1.0e3_dp, ' ms per call'
  write( *, '(a,f12.5,a)' ) '  fortran           ', t_fortran * 1.0e3_dp, ' ms per call'
  write( *, '(a,f12.2,a)' ) '  speed-up          ', t_python / t_fortran, ' x'

  write( *, '(a)' ) ''
  if ( nfail == 0 .and. max( worst_lml, worst_glml, worst_lp, worst_glp ) < TOL_REL ) then
    write( *, '(a)' ) '  PARITY PASSED'
  else
    write( *, '(a)' ) '  PARITY FAILED'
    error stop 1
  end if

contains

  subroutine report( label, err, nf )
    character(*), intent(in)    :: label
    real(dp),     intent(in)    :: err
    integer,      intent(inout) :: nf
    character(4) :: verdict
    if ( err < TOL_REL ) then
      verdict = 'PASS'
    else
      verdict = 'FAIL'
      nf = nf + 1
    end if
    write( *, '(a,a,a,a,es12.4)' ) '  ', verdict, '  ', label, err
  end subroutine

end program test_parity
