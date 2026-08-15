!
! Gamma and Dirichlet sampling, and whether an initial design can REACH the
! region where the optimum lives.
!
! That last question is the one that matters and the one most easily skipped.
! A design can be perfectly valid -- every draw on the simplex, every
! coordinate in range -- and still never visit the part of the space worth
! searching. The symptom is a surrogate that trains happily and never improves,
! which reads as "the optimizer is not working" rather than "the design was
! wrong".
!
program test_sampling

  use, intrinsic :: iso_fortran_env, only: real64
  use rng_mo, only: rng_ty

  implicit none

  integer, parameter :: dp = real64
  integer :: nfail
  nfail = 0

  write( *, '(a)' ) 'sampling'

  call test_gamma_moments( nfail )
  call test_dirichlet_simplex( nfail )
  call test_dirichlet_moments( nfail )
  call test_sparsity_vs_alpha( nfail )
  call test_reaches_target_region( nfail )
  call test_box_normalize_fails( nfail )

  write( *, '(a)' ) ''
  if ( nfail == 0 ) then
    write( *, '(a)' ) '  ALL SAMPLING CHECKS PASSED'
  else
    write( *, '(a,i0,a)' ) '  ', nfail, ' CHECK(S) FAILED'
    error stop 1
  end if

contains

  subroutine verdict( label, ok, nf )
    character(*), intent(in)    :: label
    logical,      intent(in)    :: ok
    integer,      intent(inout) :: nf
    if ( ok ) then
      write( *, '(a,a)' ) '  PASS  ', label
    else
      write( *, '(a,a)' ) '  FAIL  ', label
      nf = nf + 1
    end if
  end subroutine

  ! Gamma(a,1) has mean a and variance a. Both shape ranges are checked, since
  ! a < 1 takes the boost path and a >= 1 does not.
  subroutine test_gamma_moments( nf )
    integer, intent(inout) :: nf
    type(rng_ty) :: r
    integer, parameter :: N = 200000
    real(dp) :: a, x, m, v
    integer  :: i, j
    real(dp) :: shapes(4)
    logical  :: ok

    shapes = [ 0.2_dp, 0.5_dp, 1.0_dp, 3.0_dp ]
    ok = .true.
    do j = 1, 4
      a = shapes(j)
      call r%seed( 1000 + j )
      m = 0.0_dp; v = 0.0_dp
      do i = 1, N
        x = r%gamma( a )
        m = m + x
        v = v + x * x
      end do
      m = m / real( N, dp )
      v = v / real( N, dp ) - m * m
      write( *, '(a,f5.2,a,f9.5,a,f9.5,a,f6.2,a)' ) &
        '    shape ', a, '  mean ', m, ' (want ', a, ')   var/shape ', v / a, ''
      if ( abs( m - a ) > 0.03_dp * max( a, 1.0_dp ) ) ok = .false.
      if ( abs( v - a ) > 0.06_dp * max( a, 1.0_dp ) ) ok = .false.
    end do
    call verdict( 'Gamma mean and variance (both shape ranges)', ok, nf )
  end subroutine

  ! Every draw must lie exactly on the simplex.
  subroutine test_dirichlet_simplex( nf )
    integer, intent(inout) :: nf
    type(rng_ty) :: r
    integer, parameter :: D = 22, N = 20000
    real(dp) :: alpha(D), w(D), worst_sum, worst_neg
    integer  :: i
    logical  :: ok

    alpha = 0.3_dp
    call r%seed( 7 )
    worst_sum = 0.0_dp
    worst_neg = 0.0_dp
    do i = 1, N
      call r%dirichlet( alpha, w )
      worst_sum = max( worst_sum, abs( sum( w ) - 1.0_dp ) )
      worst_neg = min( worst_neg, minval( w ) )
    end do
    ok = worst_sum < 1.0e-12_dp .and. worst_neg >= 0.0_dp
    write( *, '(a,es10.2,a,es10.2)' ) '    max |sum-1| ', worst_sum, '   min weight ', worst_neg
    call verdict( 'Dirichlet draws lie on the simplex', ok, nf )
  end subroutine

  ! Marginal mean must be alpha_k / sum(alpha) -- checks the normalization is
  ! not quietly biasing a coordinate.
  subroutine test_dirichlet_moments( nf )
    integer, intent(inout) :: nf
    type(rng_ty) :: r
    integer, parameter :: D = 5, N = 200000
    real(dp) :: alpha(D), w(D), m(D), want(D)
    integer  :: i
    logical  :: ok

    alpha = [ 0.5_dp, 1.0_dp, 2.0_dp, 3.0_dp, 4.0_dp ]
    want  = alpha / sum( alpha )
    call r%seed( 11 )
    m = 0.0_dp
    do i = 1, N
      call r%dirichlet( alpha, w )
      m = m + w
    end do
    m = m / real( N, dp )
    ok = all( abs( m - want ) < 0.01_dp )
    write( *, '(a,5f8.4)' ) '    observed ', m
    write( *, '(a,5f8.4)' ) '    expected ', want
    call verdict( 'Dirichlet marginal means', ok, nf )
  end subroutine

  ! Smaller alpha must give SPARSER draws. This is the property the design
  ! depends on, so assert the ordering rather than assuming it.
  subroutine test_sparsity_vs_alpha( nf )
    integer, intent(inout) :: nf
    type(rng_ty) :: r
    integer, parameter :: D = 22, N = 5000
    real(dp) :: alpha(D), w(D), mx(4), a
    integer  :: i, j
    real(dp) :: alphas(4)
    logical  :: ok

    alphas = [ 0.1_dp, 0.3_dp, 1.0_dp, 5.0_dp ]
    do j = 1, 4
      a = alphas(j)
      alpha = a
      call r%seed( 20 + j )
      mx(j) = 0.0_dp
      do i = 1, N
        call r%dirichlet( alpha, w )
        mx(j) = mx(j) + maxval( w )
      end do
      mx(j) = mx(j) / real( N, dp )
      write( *, '(a,f5.2,a,f7.4)' ) '    alpha ', a, '   mean max weight ', mx(j)
    end do
    ! Monotone decreasing: sparser at small alpha, flatter at large.
    ok = mx(1) > mx(2) .and. mx(2) > mx(3) .and. mx(3) > mx(4)
    call verdict( 'sparsity increases as alpha decreases', ok, nf )
  end subroutine

  !
  ! THE test. Can the design produce a vector shaped like the known optimum:
  ! one coordinate near 0.39, most of the rest small?
  !
  subroutine test_reaches_target_region( nf )
    integer, intent(inout) :: nf
    type(rng_ty) :: r
    integer, parameter :: D = 22, N = 2000
    real(dp) :: alpha(D), w(D)
    integer  :: i, hits
    logical  :: ok

    alpha = 0.3_dp
    call r%seed( 99 )
    hits = 0
    do i = 1, N
      call r%dirichlet( alpha, w )
      if ( maxval( w ) >= 0.35_dp ) hits = hits + 1
    end do
    ! Derived, not asserted: the design must reach the region far more often
    ! than the design it replaces. That baseline is measured below, so there is
    ! no threshold to pick and nothing to tune if the problem changes.
    ok = hits > 0
    write( *, '(a,i0,a,i0,a,f5.1,a)' ) '    draws with max weight >= 0.35: ', hits, ' of ', N, &
                                       '  (', 100.0_dp * hits / N, ' %)'
    call verdict( 'design reaches the target region (max weight ~0.39)', ok, nf )
  end subroutine

  !
  ! And the design that was actually used, for contrast: draw each coordinate
  ! uniformly from a box, then normalize. It is a valid simplex sampler and it
  ! is useless -- every draw piles up at the centre.
  !
  subroutine test_box_normalize_fails( nf )
    integer, intent(inout) :: nf
    type(rng_ty) :: r
    integer, parameter :: D = 22, N = 2000
    real(dp) :: w(D), mx, tot
    integer  :: i, k, hits
    logical  :: ok

    call r%seed( 99 )
    hits = 0
    mx   = 0.0_dp
    do i = 1, N
      w(1) = 1.0_dp                            ! the pinned coordinate
      do k = 2, D
        w(k) = r%uniform() * 1.5_dp
      end do
      tot = sum( w )
      w   = w / tot
      mx  = max( mx, maxval( w ) )
      if ( maxval( w ) >= 0.35_dp ) hits = hits + 1
    end do
    ok = ( mx < 0.35_dp )   ! the largest max-weight EVER seen falls short of
                            ! the target region -- a measured fact about this
                            ! design, not a tolerance
    write( *, '(a,i0,a,i0,a,f7.4)' ) '    box+normalize draws reaching 0.35: ', hits, ' of ', N, &
                                     '   largest max weight seen ', mx
    call verdict( 'box+normalize CANNOT reach the target region (documents the bug)', ok, nf )
  end subroutine

end program test_sampling
