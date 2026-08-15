!
! Branin embedded in a high-dimensional space -- the benchmark from the paper,
! exercising the full ask/tell loop.
!
! Branin is a 2-D function. Embedding it in D dimensions leaves D-2 axes with
! no effect on the objective at all. This is the test SAASBO exists to pass:
!
!   1. does it optimize well when most dimensions are noise?
!   2. does relevance() actually IDENTIFY which two dimensions matter?
!
! The second question is what makes SAASBO worth its cost over ordinary BO. A
! method that optimizes well but cannot say which axes mattered gives you a
! number; this gives a number and an explanation.
!
! The active dimensions are deliberately not 1 and 2 -- a bug that merely
! favoured early indices would pass that version of the test.
!
program test_branin

  use, intrinsic :: iso_fortran_env, only: real64
  use rng_mo,    only: rng_ty
  use saasbo_mo, only: saasbo_ty

  implicit none

  integer, parameter  :: dp = real64
  integer, parameter  :: D = 22, ACT1 = 4, ACT2 = 12
  integer, parameter  :: BUDGET = 50, N_INIT = 10
  real(dp), parameter :: BRANIN_MIN = 0.397887_dp

  type(saasbo_ty) :: opt
  type(rng_ty)    :: rng
  real(dp) :: lo(D), hi(D), x(D), xb(D), y, best, rel(D)
  real(dp) :: x0(N_INIT,D), y0(N_INIT), rnd_best(20), rnd_mean, rnd_sd
  integer  :: i, j, k, order(D), tmp
  real(dp) :: t0, t1
  logical  :: found, beat_random

  lo = 0.0_dp
  hi = 1.0_dp

  write( *, '(a,i0,a,i0,a,i0,a,i0)' ) &
    'Branin embedded in D=', D, ', active dims ', ACT1, ' and ', ACT2, ', budget ', BUDGET
  write( *, '(a,f10.6)' ) 'global minimum = ', BRANIN_MIN
  write( *, '(a)' ) ''

  call opt%init( ndim = D, lo = lo, hi = hi, seed = 0, &
                 n_draws = 32, n_warmup = 128, n_candidates = 1500 )
  call rng%seed( 7 )

  do i = 1, N_INIT
    do j = 1, D
      x0(i,j) = rng%uniform()
    end do
    y0(i) = branin( x0(i,:) )
  end do
  call opt%tell( x0, y0 )
  best = minval( y0 )

  call cpu_time( t0 )
  do i = 1, BUDGET - N_INIT
    x = opt%ask()
    y = branin( x )
    call opt%tell( reshape( x, [ 1, D ] ), [ y ] )
    best = min( best, y )
    if ( mod( i, 10 ) == 0 ) then
      write( *, '(a,i4,a,f10.4)' ) '    eval ', N_INIT + i, '   best ', best
      flush( 6 )
    end if
  end do
  call cpu_time( t1 )

  ! Random search at the same budget, averaged over restarts.
  do k = 1, 20
    call rng%seed( 100 + k )
    rnd_best(k) = huge( 1.0_dp )
    do i = 1, BUDGET
      do j = 1, D
        x(j) = rng%uniform()
      end do
      rnd_best(k) = min( rnd_best(k), branin( x ) )
    end do
  end do
  rnd_mean = sum( rnd_best ) / 20.0_dp
  rnd_sd   = sqrt( sum( ( rnd_best - rnd_mean )**2 ) / 20.0_dp )

  write( *, '(a)' ) ''
  write( *, '(a,f12.4,a,f8.1,a)' ) '  SAASBO best   ', best, '   (', t1 - t0, ' s)'
  write( *, '(a,f12.4,a,f8.4)' )   '  random best   ', rnd_mean, '  +/- ', rnd_sd
  write( *, '(a,f12.4)' )          '  regret SAASBO ', best - BRANIN_MIN
  write( *, '(a,f12.4)' )          '  regret random ', rnd_mean - BRANIN_MIN

  rel = opt%relevance()
  do j = 1, D
    order(j) = j
  end do
  do i = 1, D - 1
    do j = i + 1, D
      if ( rel(order(j)) > rel(order(i)) ) then
        tmp = order(i); order(i) = order(j); order(j) = tmp
      end if
    end do
  end do

  write( *, '(a)' ) ''
  write( *, '(a)' ) '  relevance (posterior mean inverse squared lengthscale)'
  write( *, '(a)' ) '  rank  dim   relevance   active?'
  do i = 1, 8
    if ( order(i) == ACT1 .or. order(i) == ACT2 ) then
      write( *, '(i6,i5,f12.4,a)' ) i, order(i), rel(order(i)), '   YES'
    else
      write( *, '(i6,i5,f12.4)' ) i, order(i), rel(order(i))
    end if
  end do

  found = ( order(1) == ACT1 .or. order(1) == ACT2 ) .and. &
          ( order(2) == ACT1 .or. order(2) == ACT2 )
  beat_random = best < rnd_mean

  write( *, '(a)' ) ''
  if ( found ) then
    write( *, '(a)' ) '  PASS  sparsity recovered (top-2 relevance == active dims)'
  else
    write( *, '(a)' ) '  FAIL  sparsity NOT recovered'
  end if
  if ( beat_random ) then
    write( *, '(a)' ) '  PASS  beats random search at equal budget'
  else
    write( *, '(a)' ) '  FAIL  does not beat random search'
  end if

  call opt%best( xb, y )
  if ( .not. ( found .and. beat_random ) ) error stop 1

contains

  real(dp) function branin( xin ) result( f )
    real(dp), intent(in) :: xin(:)
    real(dp) :: x1, x2, a, b, c, r, s, t
    real(dp), parameter :: PI = acos( -1.0_dp )
    x1 = -5.0_dp + 15.0_dp * xin(ACT1)      ! -> [-5, 10]
    x2 = 15.0_dp * xin(ACT2)                ! -> [0, 15]
    a = 1.0_dp
    b = 5.1_dp / ( 4.0_dp * PI**2 )
    c = 5.0_dp / PI
    r = 6.0_dp
    s = 10.0_dp
    t = 1.0_dp / ( 8.0_dp * PI )
    f = a * ( x2 - b * x1**2 + c * x1 - r )**2 + s * ( 1.0_dp - t ) * cos( x1 ) + s
  end function

end program test_branin
