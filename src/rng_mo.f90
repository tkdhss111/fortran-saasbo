!
! xoshiro256++ with a splitmix64 seeder.
!
! The compiler intrinsic random_number is deliberately not used: its stream is
! implementation-defined, so a run would not reproduce across compilers or
! versions. A sampler whose draws cannot be reproduced cannot be debugged.
!
! REQUIRES WRAPPING INTEGER ARITHMETIC.
!
! splitmix64 and xoshiro256++ are defined modulo 2^64. Fortran has no unsigned
! integers before F2023, so these operations overflow int64 -- which is not
! defined by the standard, leaving an optimizer free to fold them away. It does:
! ifx at -O2 and above computes a CONSTANT for every seed, so every stream is
! identical while still passing a uniformity test. Only a per-seed comparison
! exposes it.
!
! The build must therefore pass -fno-strict-overflow (ifx/icx) or -fwrapv
! (gfortran). Because a missing flag fails silently and catastrophically,
! rng_selftest below checks known-answer vectors, and saasbo_init refuses to
! run if it fails. Never remove that check.
!
module rng_mo

  use, intrinsic :: iso_fortran_env, only: real64, int64

  implicit none

  private
  public :: rng_ty, rng_selftest

  integer, parameter :: dp = real64

  !
  ! splitmix64 constants, as NAMED PARAMETERS rather than inline BOZ literals.
  !
  ! This is not cosmetic. Written inline as `h = h + int( z'9E37...', int64 )`
  ! inside a scope that also declares a variable named `z`, the BOZ prefix and
  ! the variable name collide and the expression is resolved wrongly -- every
  ! seed then produces an identical state, silently. The stream still passes a
  ! uniformity test, so only a per-seed comparison catches it.
  !
  integer(int64), parameter :: SM_GAMMA = int( z'9E3779B97F4A7C15', int64 )
  integer(int64), parameter :: SM_MIX1  = int( z'BF58476D1CE4E5B9', int64 )
  integer(int64), parameter :: SM_MIX2  = int( z'94D049BB133111EB', int64 )

  type rng_ty
    integer(int64) :: s(4)      = 0_int64
    logical        :: has_spare = .false.   ! Box-Muller caches a second normal
    real(dp)       :: spare     = 0.0_dp
  contains
    procedure :: seed        => rng_seed
    procedure :: uniform     => rng_uniform
    procedure :: normal      => rng_normal
    procedure :: exponential => rng_exponential
  end type

contains

  pure integer(int64) function rotl( x, k ) result( r )
    integer(int64), intent(in) :: x
    integer,        intent(in) :: k
    r = ior( shiftl( x, k ), shiftr( x, 64 - k ) )
  end function

  subroutine rng_seed( this, seed )
    class(rng_ty), intent(inout) :: this
    integer,       intent(in)    :: seed
    integer(int64) :: h, t
    integer :: i

    h = int( seed, int64 )
    do i = 1, 4
      h = h + SM_GAMMA
      t = h
      t = ieor( t, shiftr( t, 30 ) ) * SM_MIX1
      t = ieor( t, shiftr( t, 27 ) ) * SM_MIX2
      t = ieor( t, shiftr( t, 31 ) )
      this%s(i) = t
    end do
    this%has_spare = .false.
  end subroutine

  integer(int64) function next_u64( this ) result( r )
    class(rng_ty), intent(inout) :: this
    integer(int64) :: t
    r = rotl( this%s(1) + this%s(4), 23 ) + this%s(1)
    t = shiftl( this%s(2), 17 )
    this%s(3) = ieor( this%s(3), this%s(1) )
    this%s(4) = ieor( this%s(4), this%s(2) )
    this%s(2) = ieor( this%s(2), this%s(3) )
    this%s(1) = ieor( this%s(1), this%s(4) )
    this%s(3) = ieor( this%s(3), t )
    this%s(4) = rotl( this%s(4), 45 )
  end function

  ! Uniform on [0,1) from the top 53 bits, the standard construction.
  real(dp) function rng_uniform( this ) result( u )
    class(rng_ty), intent(inout) :: this
    integer(int64) :: r
    r = next_u64( this )
    u = real( shiftr( r, 11 ), dp ) * ( 1.0_dp / 9007199254740992.0_dp )
  end function

  ! Standard normal by Box-Muller; the second variate is cached, not discarded.
  real(dp) function rng_normal( this ) result( z )
    class(rng_ty), intent(inout) :: this
    real(dp) :: u1, u2, rad, ang
    real(dp), parameter :: TWO_PI = 2.0_dp * acos( -1.0_dp )

    if ( this%has_spare ) then
      z = this%spare
      this%has_spare = .false.
      return
    end if

    u1 = rng_uniform( this )
    do while ( u1 <= 1.0e-300_dp )
      u1 = rng_uniform( this )
    end do
    u2 = rng_uniform( this )

    rad = sqrt( -2.0_dp * log( u1 ) )
    ang = TWO_PI * u2
    z            = rad * cos( ang )
    this%spare   = rad * sin( ang )
    this%has_spare = .true.
  end function

  !
  ! Known-answer test. Guards against a build without wrapping arithmetic, in
  ! which every seed silently yields the same stream.
  !
  logical function rng_selftest() result( ok )
    type(rng_ty) :: a, b
    integer(int64), parameter :: EXPECT(4) = [ &
      -3386062195037776105_int64,   317125338075985571_int64, &
       4955761374856264282_int64, -8216541071756210641_int64 ]
    real(dp) :: ua, ub
    call a%seed( 101 )
    ok = all( a%s == EXPECT )
    ! Two different seeds must produce different streams.
    call a%seed( 101 )
    call b%seed( 202 )
    ua = a%uniform()
    ub = b%uniform()
    ok = ok .and. ( ua /= ub )
  end function

  real(dp) function rng_exponential( this ) result( e )
    class(rng_ty), intent(inout) :: this
    real(dp) :: u
    u = rng_uniform( this )
    do while ( u <= 1.0e-300_dp )
      u = rng_uniform( this )
    end do
    e = -log( u )
  end function

end module rng_mo
