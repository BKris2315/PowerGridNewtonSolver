! Program newton_sparse.f90
! María Martínez Barbeito.
!
! This program is based on grid_implicit_sparse.f90 written by Maria Martinez Barbeito and Pere Colet,
! and pantagruel_implicit_sparse.f90 written by Maria Martinez Barbeito.
!
! IMPORTANT: theta_N=0, i.e., we eliminate one of the phases! This is just to
! calculate the fixed point with higher precision. The matrix is no longer singular
! so we can calculate the inverse. However, for the dynamics (and eigenvalues),
! we need to use the original jacobian.
!
! Calculates the Jacobian: d ( F(x) ) / d ( x )
!
! Takes advantage of the sparse structure of the grid (<2% non-zero terms in Jacobian).
! The program uses PARDISO routines included in Intel Math Kernel Libraries (MKL) to
! solve the sparse linear set of equations. There is also an open source version as
! part of the PARDISO project: https://www.pardiso-project.org/
!
! Original program pantagruel_implicit_sparse.f90 has been modified to calculate
! the Jacobian and diagonalize it.
!
!
! Pantagruel grid has N buses and L lines:
! A bus can be a generator or a load: N_gen, N_load.
! A line is a transmission line connecting two buses (undirected network).
!
! GENERATORS: 2 equations and 2 variables (phase,frequency)
! LOADS: 1 equation, and 1 variable (phase)
!
! Variables stored in one vector x:
! x = ( phase_1, ..., phase_N, freq_1, ..., freq_Ngen)
!
! Parameters and input data read from input_file.csv
!
! IMPORTANT:
!   - The first N_gen nodes are generators. Generators must always be the first nodes.
!   - There can only be a single line between two nodes.
!
!-------------------------------------------------------------------------------
!
!-------------------------------------------------------------------------------
!
program newton_sparse
implicit none
!
type input_param
  integer :: number_nodes
  integer :: number_gen
  integer :: number_lines
end type input_param
!
type input_nodes
  character(len=32) :: name
  double precision :: theta
  double precision :: power
  double precision :: load_damping
  double precision :: gen_damping
  double precision :: inertia
end type input_nodes
!
type input_lines
  integer :: nodei
  integer :: nodej
  double precision :: bij
end type input_lines
!
!
type input_param_extraP
  integer :: nodes_add
  integer :: nodes_dim
end type input_param_extraP
!
type nodes_extra_power
  character(len=32) :: name
end type nodes_extra_power
!
integer :: N,N_gen,L,Nt ! number of: buses, generators, transmission lines, variables
integer :: LgenA,LgenB ! number of lines which start at generators and number of lines which end at generators
integer :: i,j,k
integer :: ntrial
double precision :: start,finish    !cpu time counters
double precision :: tolf,errf
!
integer :: NaddP,NdimP
double precision :: Ppc,dPpc,Ppc0,dPpc0,dPpclimit,Ppc_write1,Ppc_write2 ! factor by which we increase the power
double precision :: Pextra,Pref
integer :: check
!
type(input_param), dimension(1) :: param   ! number of nodes, generators, lines
type(input_lines), dimension(:), allocatable :: lines   ! initial node, final node, line capacity
type(input_nodes), dimension(:), allocatable :: nodes   ! bus name,initial voltage phase angle, power, damping, inertia
!
type(nodes_extra_power), dimension(:), allocatable :: nodes_addP,nodes_dimP   ! name of node
type(input_param_extraP), dimension(1) :: param_extraP ! number of nodes add P, number of nodes dim P
!
double precision, dimension(:), allocatable :: x,F  ! vector of variables and vector of functions (equations)
double precision, dimension(:), allocatable :: xfixed  ! fixed point
double precision, dimension(:), allocatable :: deltax,deltaxs  ! F*dt and dx given by pardiso
double precision, dimension(:), allocatable :: p,p0,d,dinv,minv ! power, transmitted power, damping, inverse damping, inverse inertia
!
double precision, dimension(:), allocatable :: Jmatrix  ! nonzero coefficients of Jacobian matrix by rows.
integer, dimension(:), allocatable :: idxcol  ! col index: Jmatrix(k) belongs to column idxcol(k) of Jacobian matrix
integer, dimension(:), allocatable :: idxrow  ! row index: VIJ(idxrow(i))) is the first element in row i of Jacobian matrix
integer, dimension(:), allocatable :: idxPhaseEqPhase,idxFreqEqPhase !,idxFreqEqFreq  ! idxFreqEqPhase(i) and idxFreqEqFreq(i) locate in Jmatrix partial freq-eq_i respect to phase_i and freq_i
integer, dimension(:), allocatable :: idxLineA,idxLineB !for line l connecting i and j, idxLineA(l) locates in Jmatrix partial freq-eq_i respect to phase_j and idxLineB(l) partial freq-eq_j respect to phase_i
integer, dimension(:), allocatable :: idxLineAgen,idxLineBgen ! lines which start at generators and lines which end at generators
integer, dimension(:), allocatable :: idxLineAload,idxLineBload ! lines which start at loads and lines which end at loads
!
! For the full/original jacobian
integer :: Nt0,nzcoeffs0
double precision, dimension(:), allocatable :: x0,Jmatrix0
integer, dimension(:), allocatable :: idxcol0,idxrow0
integer, dimension(:), allocatable :: idxPhaseEqPhase0,idxFreqEqPhase0
integer, dimension(:), allocatable :: idxLineA0,idxLineB0
!
integer :: iyear,imonth,iday,ihour ! date and time
character (len=4) :: num1char,yy !year
character (len=2) :: num2char,mm !month
character (len=2) :: num3char,dd !day
character (len=2) :: num4char,hh !hour
!
character (len=140) :: extraPfile,dispFile,resFile1,resFile2 !
!
include 'mkl_pardiso.fi'   ! definitions needed by MKL pardiso.
TYPE(MKL_PARDISO_HANDLE) pt(64)   ! internal solver memory pointer (integer*8 vector with 64 elements).
integer :: maxfct, mnum, mtype, phase, error, msglvl,nrhs
integer, dimension (64) :: iparm  ! array of parameters for pardiso options
integer :: nzcoeffs    ! number of non-zero coefficients of I-dtJ
integer :: idum(1)
double precision ::  ddum(1)
!
!-------------------------------------------------------------------------------
!
call cpu_time(start)
!
!----------------- Command line arguments: select data dates -------------------
!
if (command_argument_count().ne.4) then
  write(*,*) 'Error, 4 command-line arguments required: yyyy mm dd hh.'
  stop
endif

call get_command_argument(1,num1char) !year     !first, read in the 4 values
call get_command_argument(2,num2char) !month
call get_command_argument(3,num3char) !day
call get_command_argument(4,num4char) !hour

read(num1char,*)iyear                           !then, convert them to integers
read(num2char,*)imonth
read(num3char,*)iday
read(num4char,*)ihour

write (yy,'(I4.4)') iyear                       !finally, create the labels
write (mm,'(I2.2)') imonth
write (dd,'(I2.2)') iday
write (hh,'(I2.2)') ihour

write(*,*) trim(yy),'-',trim(mm),'-',trim(dd),' ',trim(hh),':00'
!
!-------------------------------------------------------------------------------
!
call parameters_pardiso
phase=13 ! Pardiso has 3 phases: analysis, factorization, and solving. phase=13 means go from analysis to solving. Analysis is slow and only neded for the first call with a given matrix. After it is fine do only factorization+solving (phase=23).
!
call read_and_allocate ! read inFile: parameters and input data
!
call initialization ! initialize variables and time
!
call build_sparse_reduced ! build sparse structure for the (reduced) Jacobian matrix
!
call build_sparse_original ! build sparse structure (Jacobian matrix)
!
Ppc=Ppc0
dPpc=dPpc0
xfixed=x
p0=p
check=0 ! check for writing
!
Pref=0.d0 ! Calculate initial power of nodes where I will increase generation
do i=1,NaddP
  do j=1,N_gen
    if (nodes_addP(i)%name==nodes(j)%name) then
      Pref=Pref+nodes(j)%power ! nodes(j)%power should be positive because these are generators
      exit
    endif
  enddo
enddo
write(*,*) 'Pref=',Pref
!
do while (dPpc.gt.dPpclimit) ! .or. Ppc.le.Ppc_write2)

  ! Decrease/Increase power in some generators
  x=xfixed
  Pextra=0.d0
  do i=1,NdimP ! Decrease generation in some nodes (proportional to initial generation)
    do j=1,N_gen
      if (nodes_dimP(i)%name==nodes(j)%name) then
        Pextra=Pextra+nodes(j)%power*Ppc*0.01d0 ! nodes(j)%power should be positive because these are generators
        p(j)=nodes(j)%power*(1.d0-Ppc*0.01d0)
        exit
      endif
    enddo
  enddo

  do i=1,NaddP ! Increase generation in some nodes (proportional to initial generation)
    do j=1,N_gen
      if (nodes_addP(i)%name==nodes(j)%name) then
        p(j)=nodes(j)%power*(1.d0+Pextra/Pref)
        exit
      endif
    enddo
  enddo

  write(*,*) 'Ppc=',Ppc
  write(*,*) 'Pextra=',Pextra
  write(*,*) 'sum(p)=',sum(p)
  ! write(*,*) 'p=',p
  !
  ! Newton's method
  do k=1,ntrial

    call build_deltax_jacobian_reduced ! deltax = -F where F is the vector of functions which we want to make 0

    errf=0.0d0
    do i=1,Nt
      errf=errf+abs(deltax(i)) ! calculate the error
    enddo !i
    if (errf.le.tolf) then
      write(*,*) 'Errf=',errf,'is smaller than Tol=',tolf
      write(*,*) 'Converges. ',k,'trials. ERROR PARDISO = ',error
      write(*,*) ''
      !
      xfixed=x ! save latest fixed point to xfixed
      call build_jacobian_original

      if (Ppc.ge.Ppc_write1 .and. Ppc.lt.Ppc_write2) call write_data ! save fixed point to file

      exit ! Iteration stops once we reach an error smaller than the specified tolerance.
    endif
    !
    deltaxs=0.d0
    ! Solve equation J*deltaX = -F
    call pardiso (pt,maxfct,mnum,mtype,phase,Nt,Jmatrix,idxrow,idxcol,idum,nrhs,iparm,msglvl,deltax,deltaxs,error)
    x=x+deltaxs  ! Update variables
  enddo

  ! Check if it has converged or decrease dPpc
  if (errf.gt.tolf) then ! it has not converged, so we decrease the increment of Ppc
    write(*,*) 'Has not converged. We decrease dPpc.'
    Ppc=Ppc-dPpc ! back to the previous value of Ppc where it had converged
    dPpc=dPpc/5.d0
  endif
  Ppc=Ppc+dPpc ! increase the value of Ppc

enddo ! do while


!
!-------------------------------------------------------------------------------
!
call cpu_time(finish)
write(*,*) ' '
write(*,*) 'Finished in',real(finish-start), 'seconds.'
!
!-------------------------------------------------------------------------------

contains


!------------------ pardiso parameters setting ---------------------------------
!
subroutine parameters_pardiso
  implicit none
! Values can be overwritten in parameters1.dat
! Parameters 7,9,12,15-17 and 21-64 not in use.
!
  iparm = 0  ! Set to 0 all but those set below
  iparm(1) = 1 ! no solver default
  iparm(2) = 2 ! fill-in reordering from METIS
  iparm(3) = 1 ! number of cores          <------------------------
  iparm(4) = 80 ! 81 = Use CGS iteration with precision 10^-8.   <------
  iparm(5) = 0 ! no user fill-in reducing permutation
  iparm(6) = 0 ! =0 solution on the first n components of x
  iparm(8) = 2 ! numbers of iterative refinement steps: 2    <------
  iparm(10) = 13 ! perturb the pivot elements with 1E-13 (1E-iparm) <------
  iparm(11) = 1 ! use nonsymmetric permutation and scaling MPS
  iparm(13) = 1 ! maximum weighted matching algorithm is switched-on (default for non-symmetric)
  iparm(14) = 0 ! Output: number of perturbed pivots
  iparm(18) = 0 ! Output: number of nonzeros in factor LU (reported if negative)
  iparm(19) = 0 ! Output: Mflops for LU factorization (reported if negative)
  iparm(20) = 0 ! Output: Numbers of CG Iterations
  error = 0 ! initialize error flag
  msglvl = 0 ! If 1 prints statistical information, If 0 does not.
  mtype = 11 ! Type of matrix. 11 corresponds to real unsymmetric
  maxfct=1   ! Number factorizations of identical sparse structures used simultaneously the same handle pt.
  mnum=1     ! structure used among maxfct structures with the same handle.
  nrhs=1     ! number of rhs to be solved. We only solve for one rhs, deltax
!  Initialize internal memory pointer. Only needed for FIRST call to PARDISO.
  do i = 1, 64
    pt(i)%DUMMY = 0
  enddo

  iparm(27) = 1 ! to get more information on errors when calling pardiso

  return
end subroutine parameters_pardiso
!
!-------------------------------------------------------------------------------

!----------------------- Read original dispatch file  --------------------------
!
subroutine read_and_allocate
  implicit none
  integer :: istat
  integer :: i,il,ni,nj,ilAl,ilAg,ilBl,ilBg
  integer :: LnodeN
  namelist /Parameters/Ppc0,Ppc_write1,Ppc_write2,dPpc0,dPpclimit
  namelist /Newton/ntrial,tolf
  namelist /fileName/extraPfile,dispFile,resFile1,resFile2 ! input and output files names


  open(10,file='newton_parameters.dat',action='read')
  read (nml=Parameters,unit=10)
  read (nml=Newton,unit=10)
  read (nml=fileName,unit=10)
  close(10)

  ! Read nodes_extra_power.csv
  open(10,file=trim(extraPfile)//'_'//trim(yy)//'-'//trim(mm)//'-'//trim(dd)//'_'//trim(hh)//'.00.csv',action='read',iostat=istat)
  if (istat.ne.0) then
    write(*,*) 'Error: ',extraPfile,' not found.'
    STOP ! program stops in case the file is not found
  endif
  read(10,*) ! skip file header
  read(10,*) param_extraP
  NaddP=param_extraP(1)%nodes_add
  NdimP=param_extraP(1)%nodes_dim
  !
  allocate(nodes_addP(NaddP),nodes_dimP(NdimP))
  read(10,*) ! skip file header
  do i=1,NaddP
    read(10,*) nodes_addP(i)
  enddo
  read(10,*) ! skip file header
  do i=1,NdimP
    read(10,*) nodes_dimP(i)
  enddo
  close(10)


  ! Read dispatch file
  open(10,file=trim(dispFile)//'_'//trim(yy)//'-'//trim(mm)//'-'//trim(dd)//'_'//trim(hh)//'.00.csv',action='read',iostat=istat)

  if (istat.ne.0) then
    write(*,*) 'Original dispatch file not found.'
    STOP ! program stops in case the dispatch file is not found
  endif

  ! Read network parameters
  read(10,*) ! skip file header
  read(10,*) param
  N=param(1)%number_nodes
  N_gen=param(1)%number_gen
  L=param(1)%number_lines

  ! Allocation of arrays for lines and nodes
  allocate(nodes(N),lines(L))

  ! Read nodes from file
  read(10,*) ! skip file header
  do i=1,N
    read(10,*) nodes(i)
  enddo

  ! Read lines from file
  read(10,*) ! skip file header
  do il=1,L
    read(10,*) lines(il)
  enddo

  Nt=N-1+N_gen ! total number of variables (N-1 because theta_N=0)

  LnodeN = count( lines(:)%nodei.eq.N )+count( lines(:)%nodej.eq.N ) ! number of lines of node N
  nzcoeffs=2*L+N+2*N_gen-1-2*LnodeN ! number of nonzero terms in Jacobian matrix (N-1 because theta_N=0)

  LgenA = count( lines(:)%nodei.le.N_gen ) ! number of lines which start at a generator
  LgenB = count( lines(:)%nodej.le.N_gen ) ! number of lines which end at a generator

! Allocation of arrays for variables and parameters
  allocate(x(Nt),deltax(Nt),deltaxs(Nt))
  allocate(xfixed(Nt))
  allocate(p(N),d(N),dinv(N),minv(N_gen))

! Allocation of arrays associated to the (reduced) jacobian matrix
  allocate(Jmatrix(nzcoeffs),idxcol(nzcoeffs),idxrow(Nt+1))
  allocate(idxLineA(L),idxLineB(L))
  allocate(idxPhaseEqPhase(N-1-N_gen)) ! (-1 because theta_N=0)
  allocate(idxFreqEqPhase(N_gen))
  allocate(idxLineAgen(LgenA),idxLineAload(L-LgenA))
  allocate(idxLineBgen(LgenB),idxLineBload(L-LgenB))

! Allocation of arrays associated to the original jacobian matrix
  Nt0=N+N_gen
  nzcoeffs0=2*L+N+2*N_gen
  allocate(x0(Nt0))
  allocate(Jmatrix0(nzcoeffs0),idxcol0(nzcoeffs0),idxrow0(Nt0+1))
  allocate(idxLineA0(L),idxLineB0(L))
  allocate(idxPhaseEqPhase0(N-N_gen)) ! (-1 because theta_N=0)
  allocate(idxFreqEqPhase0(N_gen))

! Find which lines start and end in generators and loads
  ilAg=0
  ilAl=0
  ilBg=0
  ilBl=0
  do il=1,L        ! Go through list of transmission lines
    ni=lines(il)%nodei    ! Transmission line il connects node ni...
    nj=lines(il)%nodej    ! ... with node nj
    if (ni.le.N_gen) then ! line il starts at generator ...
      ilAg=ilAg+1
      idxLineAgen(ilAg)=il
    else ! ... or starts at load
      ilAl=ilAl+1
      idxLineAload(ilAl)=il
    endif
    if (nj.le.N_gen) then ! line il ends at generator ...
      ilBg=ilBg+1
      idxLineBgen(ilBg)=il
    else ! ... or line il ends at load
      ilBl=ilBl+1
      idxLineBload(ilBl)=il
    endif
  enddo

  if ((ilAg+ilAl).ne.L .or. (ilBg+ilBl).ne.L) then
    write(*,*) 'Error counting number of lines starting at generators and loads'
  endif

  return
end subroutine read_and_allocate
!-------------------------------------------------------------------------------



!------------------ Construction of sparse structure for Jacobian ----------------
!
subroutine build_sparse_reduced
!  Builts Jmatrix structure, a vector with the non-zero coefficients of Jmatrix in format CSR3 (3-array variation of the Compressed Sparse Row format)
!  Evaluates vectors idxcol and idxrow and fills the constant terms of Jmatrix.
!
! idxcol : stores column indices of non-zero elements in Jmatrix
! idxrow(i+1) = idxrow(i) + number of non-zero elements in row i
!
  implicit none
  integer, dimension (:), allocatable :: link !vector to temporarily store lines that connect to a node.
  integer :: ni,nj,il,idx
  allocate (link(N))
!
write(*,*) 'Jacobian matrix as a sparse matrix'
!
! 1. Phase eq. generators: rows 1 to N_gen of Jacobian matrix. One non-zero constant term per row: diagonal, which is 1-dt*1 because the partial phase-eq_i,gen respect to freq_i,gen is equal to 1.
  do i=1,N_gen
    idxrow(i)=i     ! location in Jmatrix of the first term of row i of Jacobian matrix
    Jmatrix(i)=1.0  ! partial phase-eq_i,gen respect to freq_i,gen
    idxcol(i)=N-1+i   ! Jmatrix column containing the partial. ! N-1 because theta_N=0
  !  write(*,*) 'Jmatrix(',i,')=1.0'
  enddo
  idx=N_gen+1      ! location in Jmatrix to start filling the next coefficients.
!
! 2. Phase eq. loads: rows N_gen+1 to N-1 (N-1 because theta_N=0) of Jacobian matrix. Non-zero terms are the diagonal, those related to lines. Evaluate only indexes. Values filled in subroutine dynamics.
  do i=N_gen+1,N-1 ! N-1 because theta_N=0
    idxrow(i)=idx  ! location in Jmatrix of the first term of row i of Jacobian matrix
    link=0
    do il=1,L        ! Go through list of transmission lines
      ni=lines(il)%nodei    ! Transmission line il connects node ni...
      nj=lines(il)%nodej    ! ... with node nj
      if (ni.eq.i) link(nj)=il   ! if line il starts at i, link stores il.
      if (nj.eq.i) link(ni)=-il  ! if line il ends at i, link stores -il.
    enddo
    do j=1,i-1       ! lines connecting node i with node j<i
      if (link(j).eq.0) cycle
      if (link(j).gt.0) then   ! Store location of partial phase-eq_i,load respect to phase_j in Jmatrix...
        idxLineA(link(j))=idx  ! ...in idxLineA if line starts at i...
      else
        idxLineB(-link(j))=idx ! ...or in idxLineB if line ends at i.
      endif
      idxcol(idx)=j  ! Jacobian matrix column containing partial phase-eq_i,load respect to phase_j
      idx=idx+1
    enddo
    idxcol(idx)=i      ! Jacobian matrix column containing partial phase-eq_i,load respect to phase_i
    idxPhaseEqPhase(i-N_gen)=idx  ! location in Jmatrix of partial phase-eq_i,load respect to phase_i
    idx=idx+1
    do j=i+1,N-1         ! lines connecting node i with node j>i ! N-1 because theta_N=0
      if (link(j).eq.0) cycle
      if (link(j).gt.0) then   ! Store location of partial phase-eq_i,load respect to phase_j in Jmatrix...
        idxLineA(link(j))=idx  ! ...in idxLineA if line starts at i...
      else
        idxLineB(-link(j))=idx ! ...or in idxLineB if line end at i.
      endif
      idxcol(idx)=j  ! Jacobian matrix column containing partial phase-eq_i,load respect to phase_j
      idx=idx+1
    enddo
  enddo
!
! 3. Frequency eq. generators: rows N+1-1=N (-1 because theta_N=0) to N-1+N_gen of Jacobian matrix. Non-zero terms are the diagonal, those related to lines and partial respect to frequency. Evaluate only indexes. Values filled in subroutine dynamics.
  do i=1,N_gen
    idxrow(i+N-1)=idx  ! location in Jmatrix of the first term of row i+N(-1 because theta_N=0) of Jacobian matrix
    link=0
    do il=1,L        ! Go through list of transmission lines
      ni=lines(il)%nodei    ! Transmission line il connects node ni...
      nj=lines(il)%nodej    ! ... with node nj
      if (ni.eq.i) link(nj)=il   ! if line il starts at i, link stores il.
      if (nj.eq.i) link(ni)=-il  ! if line il ends at i, link stores -il.
    enddo
    do j=1,i-1       ! lines connecting node i with node j<i
      if (link(j).eq.0) cycle
        if (link(j).gt.0) then   ! Store location of partial freq-eq_i respect to phase_j in Jmatrix...
          idxLineA(link(j))=idx  ! ...in idxLineA if line starts at i...
        else
          idxLineB(-link(j))=idx ! ...or in idxLineB if line ends at i.
        endif
        idxcol(idx)=j  ! Jacobian matrix column containing partial freq-eq_i respect to phase_j
        idx=idx+1
    enddo
    idxcol(idx)=i      ! Jacobian matrix column containing partial freq-eq_i respect to phase_i
    idxFreqEqPhase(i)=idx  ! location in Jmatrix of partial freq-eq_i respect to phase_i
    idx=idx+1
    do j=i+1,N-1         ! lines connecting node i with node i<j<N (j<N because theta_N=0)
      if (link(j).eq.0) cycle
      if (link(j).gt.0) then   ! Store location of partial freq-eq_i respect to phase_j in Jmatrix...
        idxLineA(link(j))=idx  ! ...in idxLineA if line starts at i...
      else
        idxLineB(-link(j))=idx ! ...or in idxLineB if line end at i.
      endif
      idxcol(idx)=j  ! Jacobian matrix column containing partial freq-eq_i respect to phase_j
      idx=idx+1
    enddo
    !
    idxcol(idx)=i+N-1    ! Jacobian matrix column containing partial freq-eq_i respect to freq_i (N-1 because theta_N=0)
    Jmatrix(idx)=-d(i)*minv(i)  ! term in Jmatrix of partial freq-eq_i respect to freq_i
  !  write(*,*) 'Jmatrix(',idx,')=-d(',i,')*minv(',i,')'
    idx=idx+1
  enddo
!
  idxrow(Nt+1)=idx  ! the last term of idxrow(i) is the number of nonzero elements + 1.
!
! Check if the number of non-zero elements is correct
  if (idx.ne.nzcoeffs+1) then
    print *, 'Error counting non-zero elements.',idx,nzcoeffs+1; STOP
  endif
  deallocate (link)
  return
end subroutine build_sparse_reduced
!
!-------------------------------------------------------------------------------

!------------------ Initialization ---------------------------------------------
!
subroutine initialization
  implicit none
  integer :: i

  ! Initialize variables and parameters of each node
  x=0.d0 ! frequencies will remain 0 after the following loop
  do i=1,N_gen
    ! x(i)=nodes(i)%theta ! first N elements are phases, the rest are frequencies from generators
    p(i)=nodes(i)%power ! Increase the original power by some factor (Pfactor)
    d(i)=nodes(i)%load_damping+nodes(i)%gen_damping
    if (p(i).le.0.d0) write(*,*) 'WARNING: generator',i,'(',trim(nodes(i)%name),') has power=',p(i)
    dinv(i)=1.d0/(nodes(i)%load_damping+nodes(i)%gen_damping)
    minv(i)=1.d0/nodes(i)%inertia
  enddo
  do i=N_gen+1,N ! loads do not have any inertia ! (N-1 because theta_N=0)
    ! x(i)=nodes(i)%theta ! first N elements are phases, the rest are frequencies from generators
    p(i)=nodes(i)%power ! Increase the original power by some factor (Pfactor)
    if (p(i).le.0.d0) write(*,*) 'WARNING: generator',i,'(',trim(nodes(i)%name),') has power=',p(i)
    d(i)=nodes(i)%load_damping
    dinv(i)=1.d0/nodes(i)%load_damping
  enddo

 return
end subroutine initialization
!-------------------------------------------------------------------------------

!------------------ Dynamical equations for flow and Jacobian ------------------
!
subroutine build_deltax_jacobian_reduced
! Evaluates deltax and variable-dependent terms of Jacobian matrix (On rows N+1 to 2N associated to freq. eq.: diagonal, line terms and for plants Pm term)
!
! Input/Output: Jmatrix. Nonzero coefficients of Jacobian matrix in format CSR3.
!
!
implicit none
integer :: i,il,ni,nj,k
double precision :: aux
!
! 1. Evaluate Jmatrix terms that depend on dynamic variables
  Jmatrix(idxPhaseEqPhase)=0.d0  ! initializes sum for partial derivative phase-eq_i respect to phase_i to 1 because these terms are in the diagonal of Jmatrix, which is 1-dt*derivative
  Jmatrix(idxFreqEqPhase)=0.d0   ! initializes sum for partial derivative freq-eq_i respect to phase_i (these are not in the diagonal)
!
  deltax=0.d0
!
!write(*,*) 'Lines which start in load'
! Lines which start in load
  do i=1,L-LgenA
    il=idxLineAload(i)
    ni=lines(il)%nodei
    nj=lines(il)%nodej
    if (ni.eq.N) then
      cycle ! do nothing
    else if (nj.eq.N) then
      aux=lines(il)%bij*cos(x(ni))
      Jmatrix(idxPhaseEqPhase(ni-N_gen))=Jmatrix(idxPhaseEqPhase(ni-N_gen))-aux*dinv(ni) !update sum for partial derivative phase-eq_ni respect to phase_ni
      !write(*,*) 'Jmatrix(',idxPhaseEqPhase(ni-N_gen),')-=bij(',il,')*cos(x(',ni,'))*dinv(',ni,')'
      aux=lines(il)%bij*sin(x(ni)) ! Bij sin(theta_i - theta_N) where theta_N=0.
      deltax(ni)=deltax(ni)+aux  ! sum_j Bij sin(theta_i - theta_j) where i is a load.
    else
      aux=lines(il)%bij*cos(x(ni)-x(nj))
      Jmatrix(idxLineA(il))=aux*dinv(ni)  ! partial derivative phase-eq_ni,load respect to phase_nj
      !write(*,*) 'Jmatrix(',idxLineA(il),')=bij(',il,')*cos(x(',ni,')-x(',nj,'))*dinv(',ni,')'
      Jmatrix(idxPhaseEqPhase(ni-N_gen))=Jmatrix(idxPhaseEqPhase(ni-N_gen))-Jmatrix(idxLineA(il)) !update sum for partial derivative phase-eq_ni respect to phase_ni
      !write(*,*) 'Jmatrix(',idxPhaseEqPhase(ni-N_gen),')-=bij(',il,')*cos(x(',ni,')-x(',nj,'))*dinv(',ni,')'
      aux=lines(il)%bij*sin(x(ni)-x(nj))
      deltax(ni)=deltax(ni)+aux  ! sum_j Bij sin(theta_i - theta_j) where i is a load.
    endif

  enddo

  !write(*,*) 'Lines which end in load'
! Lines which end in load
  do i=1,L-LgenB
    il=idxLineBload(i)
    ni=lines(il)%nodei
    nj=lines(il)%nodej

    if (ni.eq.N) then
      aux=lines(il)%bij*cos(x(nj))
      Jmatrix(idxPhaseEqPhase(nj-N_gen))=Jmatrix(idxPhaseEqPhase(nj-N_gen))-aux*dinv(nj) !update sum for partial derivative phase-eq_nj respect to phase_nj
      !write(*,*) 'Jmatrix(',idxPhaseEqPhase(nj-N_gen),')=bij(',il,')*cos(x(',nj,'))*dinv(',nj,')'
      aux=lines(il)%bij*sin(x(nj))
      deltax(nj)=deltax(nj)+aux  ! sum_i Bij sin(theta_j - theta_N) where theta_N=0.
    else if (nj.eq.N) then
      cycle
    else
      aux=lines(il)%bij*cos(x(nj)-x(ni))
      Jmatrix(idxLineB(il))=aux*dinv(nj)  ! partial derivative phase-eq_nj,load respect to phase_ni
      !write(*,*) 'Jmatrix(',idxLineB(il),')=bij(',il,')*cos(x(',nj,')-x(',ni,'))*dinv(',nj,')'
      Jmatrix(idxPhaseEqPhase(nj-N_gen))=Jmatrix(idxPhaseEqPhase(nj-N_gen))-Jmatrix(idxLineB(il)) !update sum for partial derivative phase-eq_ni respect to phase_ni
      !write(*,*) 'Jmatrix(',idxPhaseEqPhase(nj-N_gen),')-=bij(',il,')*cos(x(',nj,')-x(',ni,'))*dinv(',nj,')'
      aux=lines(il)%bij*sin(x(nj)-x(ni))
      deltax(nj)=deltax(nj)+aux  ! sum_i Bij sin(theta_j - theta_i) where j is a load.
    endif
  enddo

  !write(*,*) 'Lines which start in generator'
! Lines which start in generator
  do i=1,LgenA
    il=idxLineAgen(i)
    ni=lines(il)%nodei ! gen
    nj=lines(il)%nodej
    if (nj.eq.N) then
      aux=lines(il)%bij*cos(x(ni))
      Jmatrix(idxFreqEqPhase(ni))=Jmatrix(idxFreqEqPhase(ni))-aux*minv(ni) !update sum for partial derivative freq-eq_ni respect to phase_ni
      !write(*,*) 'Jmatrix(',idxFreqEqPhase(ni),')=bij(',il,')*cos(x(',ni,'))*minv(',ni,')'
      aux=lines(il)%bij*sin(x(ni))
      deltax(N-1+ni)=deltax(N-1+ni)+aux  ! sum_j Bij sin(theta_i - theta_N) where i is a generator and theta_N=0.
    else
      aux=lines(il)%bij*cos(x(ni)-x(nj))
      Jmatrix(idxLineA(il))=aux*minv(ni)  ! partial derivative freq-eq_ni,gen respect to phase_nj
      !write(*,*) 'Jmatrix(',idxLineA(il),')=bij(',il,')*cos(x(',ni,')-x(',nj,'))*minv(',ni,')'
      Jmatrix(idxFreqEqPhase(ni))=Jmatrix(idxFreqEqPhase(ni))-Jmatrix(idxLineA(il)) !update sum for partial derivative freq-eq_nj respect to phase_nj
      !write(*,*) 'Jmatrix(',idxFreqEqPhase(ni),')-=bij(',il,')*cos(x(',ni,')-x(',nj,'))*minv(',ni,')'
      aux=lines(il)%bij*sin(x(ni)-x(nj))
      deltax(N-1+ni)=deltax(N-1+ni)+aux  ! sum_j Bij sin(theta_i - theta_j) where i is a generator.
    endif
  enddo

  !write(*,*) 'Lines which end in generator'

! Lines which end in generator
  do i=1,LgenB
    il=idxLineBgen(i)
    ni=lines(il)%nodei
    nj=lines(il)%nodej ! gen
    if (ni.eq.N) then
      aux=lines(il)%bij*cos(x(nj))
      Jmatrix(idxFreqEqPhase(nj))=Jmatrix(idxFreqEqPhase(nj))-aux*minv(nj) !update sum for partial derivative freq-eq_nj respect to phase_nj
      !write(*,*) 'Jmatrix(',idxFreqEqPhase(nj),')-=bij(',il,')*cos(x(',nj,'))*minv(',nj,')'
      aux=lines(il)%bij*sin(x(nj))
      deltax(N-1+nj)=deltax(N-1+nj)+aux  ! sum_i Bij sin(theta_j - theta_N) where j is a generator and theta_N=0.
    else
      aux=lines(il)%bij*cos(x(nj)-x(ni))
      Jmatrix(idxLineB(il))=aux*minv(nj)  ! partial derivative freq-eq_nj,gen respect to phase_ni
      !write(*,*) 'Jmatrix(',idxLineB(il),')=bij(',il,')*cos(x(',nj,')-x(',ni,'))*minv(',nj,')'
      Jmatrix(idxFreqEqPhase(nj))=Jmatrix(idxFreqEqPhase(nj))-Jmatrix(idxLineB(il)) !update sum for partial derivative freq-eq_nj respect to phase_nj
      !write(*,*) 'Jmatrix(',idxFreqEqPhase(nj),')-=bij(',il,')*cos(x(',nj,')-x(',ni,'))*minv(',nj,')'
      aux=lines(il)%bij*sin(x(nj)-x(ni))
      deltax(N-1+nj)=deltax(N-1+nj)+aux  ! sum_i Bij sin(theta_j - theta_i) where j is a generator.
    endif
  enddo


! The remaining contributions to deltax=-F
  do i=1,N_gen
    deltax(i)=-x(i+N-1) ! N-1 because theta_N=0
    deltax(i+N-1)=-minv(i)*(-d(i)*x(i+N-1)+p(i)-deltax(i+N-1)) ! N-1 because theta_N=0
  enddo
  do i=N_gen+1,N-1 ! N-1 because theta_N=0
    deltax(i)=-dinv(i)*(p(i)-deltax(i))
  enddo

  return
end subroutine build_deltax_jacobian_reduced
!
!-------------------------------------------------------------------------------


!------------------ Construction of sparse structure for Jacobian ----------------
!
subroutine build_sparse_original
!  Builts Jmatrix structure, a vector with the non-zero coefficients of Jmatrix in format CSR3 (3-array variation of the Compressed Sparse Row format)
!  Evaluates vectors idxcol and idxrow and fills the constant terms of Jmatrix.
!
! idxcol : stores column indices of non-zero elements in Jmatrix
! idxrow(i+1) = idxrow(i) + number of non-zero elements in row i
!
  implicit none
  integer, dimension (:), allocatable :: link0 !vector to temporarily store lines that connect to a node.
  integer :: ni,nj,il,idx
  allocate (link0(N))
!
! 1. Phase eq. generators: rows 1 to N_gen of Jacobian matrix. One non-zero constant term per row: diagonal, which is 1-dt*1 because the partial phase-eq_i,gen respect to freq_i,gen is equal to 1.
  do i=1,N_gen
    idxrow0(i)=i     ! location in Jmatrix of the first term of row i of Jacobian matrix
    Jmatrix0(i)=1.0  ! partial phase-eq_i,gen respect to freq_i,gen
    idxcol0(i)=N+i   ! Jmatrix column containing the partial.
  enddo
  idx=N_gen+1      ! location in Jmatrix to start filling the next coefficients.
!
! 2. Phase eq. loads: rows N_gen+1 to N of Jacobian matrix. Non-zero terms are the diagonal, those related to lines. Evaluate only indexes. Values filled in subroutine dynamics.
  do i=N_gen+1,N
    idxrow0(i)=idx  ! location in Jmatrix of the first term of row i of Jacobian matrix
    link0=0
    do il=1,L        ! Go through list of transmission lines
      ni=lines(il)%nodei    ! Transmission line il connects node ni...
      nj=lines(il)%nodej    ! ... with node nj
      if (ni.eq.i) link0(nj)=il   ! if line il starts at i, link stores il.
      if (nj.eq.i) link0(ni)=-il  ! if line il ends at i, link stores -il.
    enddo
    do j=1,i-1       ! lines connecting node i with node j<i
      if (link0(j).eq.0) cycle
      if (link0(j).gt.0) then   ! Store location of partial phase-eq_i,load respect to phase_j in Jmatrix...
        idxLineA0(link0(j))=idx  ! ...in idxLineA if line starts at i...
      else
        idxLineB0(-link0(j))=idx ! ...or in idxLineB if line ends at i.
      endif
      idxcol0(idx)=j  ! Jacobian matrix column containing partial phase-eq_i,load respect to phase_j
      idx=idx+1
    enddo
    idxcol0(idx)=i      ! Jacobian matrix column containing partial phase-eq_i,load respect to phase_i
    idxPhaseEqPhase0(i-N_gen)=idx  ! location in Jmatrix of partial phase-eq_i,load respect to phase_i
    idx=idx+1
    do j=i+1,N         ! lines connecting node i with node j>i
      if (link0(j).eq.0) cycle
      if (link0(j).gt.0) then   ! Store location of partial phase-eq_i,load respect to phase_j in Jmatrix...
        idxLineA0(link0(j))=idx  ! ...in idxLineA if line starts at i...
      else
        idxLineB0(-link0(j))=idx ! ...or in idxLineB if line end at i.
      endif
      idxcol0(idx)=j  ! Jacobian matrix column containing partial phase-eq_i,load respect to phase_j
      idx=idx+1
    enddo
  enddo
!
! 3. Frequency eq. generators: rows N+1 to N+N_gen of Jacobian matrix. Non-zero terms are the diagonal, those related to lines and partial respect to frequency. Evaluate only indexes. Values filled in subroutine dynamics.
  do i=1,N_gen
    idxrow0(i+N)=idx  ! location in Jmatrix of the first term of row i+N of Jacobian matrix
    link0=0
    do il=1,L        ! Go through list of transmission lines
      ni=lines(il)%nodei    ! Transmission line il connects node ni...
      nj=lines(il)%nodej    ! ... with node nj
      if (ni.eq.i) link0(nj)=il   ! if line il starts at i, link stores il.
      if (nj.eq.i) link0(ni)=-il  ! if line il ends at i, link stores -il.
    enddo
    do j=1,i-1       ! lines connecting node i with node j<i
      if (link0(j).eq.0) cycle
      if (link0(j).gt.0) then   ! Store location of partial freq-eq_i respect to phase_j in Jmatrix...
        idxLineA0(link0(j))=idx  ! ...in idxLineA if line starts at i...
      else
        idxLineB0(-link0(j))=idx ! ...or in idxLineB if line ends at i.
      endif
      idxcol0(idx)=j  ! Jacobian matrix column containing partial freq-eq_i respect to phase_j
      idx=idx+1
    enddo
    idxcol0(idx)=i      ! Jacobian matrix column containing partial freq-eq_i respect to phase_i
    idxFreqEqPhase0(i)=idx  ! location in Jmatrix of partial freq-eq_i respect to phase_i
    idx=idx+1
    do j=i+1,N         ! lines connecting node i with node j>i
      if (link0(j).eq.0) cycle
      if (link0(j).gt.0) then   ! Store location of partial freq-eq_i respect to phase_j in Jmatrix...
        idxLineA0(link0(j))=idx  ! ...in idxLineA if line starts at i...
      else
        idxLineB0(-link0(j))=idx ! ...or in idxLineB if line end at i.
      endif
      idxcol0(idx)=j  ! Jacobian matrix column containing partial freq-eq_i respect to phase_j
      idx=idx+1
    enddo
    idxcol0(idx)=i+N    ! Jacobian matrix column containing partial freq-eq_i respect to freq_i
    Jmatrix0(idx)=-d(i)*minv(i)  ! term in Jmatrix of partial freq-eq_i respect to freq_i
    idx=idx+1
  enddo
!
  idxrow0(Nt0+1)=idx  ! the last term of idxrow(i) is the number of nonzero elements + 1.
!
! Check if the number of non-zero elements is correct
  if (idx.ne.nzcoeffs0+1) then
    print *, 'Error counting non-zero elements.'; STOP
  endif
  deallocate (link0)
  return
end subroutine build_sparse_original
!
!-------------------------------------------------------------------------------

!------------------ Dynamical equations for flow and Jacobian ------------------
!
subroutine build_jacobian_original
! Evaluates deltax and variable-dependent terms of Jacobian matrix (On rows N+1 to 2N associated to freq. eq.: diagonal, line terms and for plants Pm term)
!
! Input/Output: Jmatrix. Nonzero coefficients of Jacobian matrix in format CSR3.
!
!
implicit none
integer :: i,il,ni,nj,k
double precision :: aux
!
  do i=1,N-1
    x0(i)=x(i)
  enddo
  x0(N)=0.d0
  do i=N+1,Nt0
    x0(i)=x(i-1)
  enddo
!
! 1. Evaluate Jmatrix terms that depend on dynamic variables
  Jmatrix0(idxPhaseEqPhase0)=0.d0  ! initializes sum for partial derivative phase-eq_i respect to phase_i to 1 because these terms are in the diagonal of Jmatrix, which is 1-dt*derivative
  Jmatrix0(idxFreqEqPhase0)=0.d0   ! initializes sum for partial derivative freq-eq_i respect to phase_i (these are not in the diagonal)
!
! Lines which start in load
  do i=1,L-LgenA
    il=idxLineAload(i)
    ni=lines(il)%nodei
    nj=lines(il)%nodej
    aux=lines(il)%bij*cos(x0(ni)-x0(nj))
    Jmatrix0(idxLineA0(il))=aux*dinv(ni)  ! partial derivative phase-eq_ni,load respect to phase_nj
    Jmatrix0(idxPhaseEqPhase0(ni-N_gen))=Jmatrix0(idxPhaseEqPhase0(ni-N_gen))-Jmatrix0(idxLineA0(il)) !update sum for partial derivative phase-eq_ni respect to phase_ni
  enddo
!
! Lines which end in load
  do i=1,L-LgenB
    il=idxLineBload(i)
    ni=lines(il)%nodei
    nj=lines(il)%nodej
    aux=lines(il)%bij*cos(x0(nj)-x0(ni))
    Jmatrix0(idxLineB0(il))=aux*dinv(nj)  ! partial derivative phase-eq_nj,load respect to phase_ni
    Jmatrix0(idxPhaseEqPhase0(nj-N_gen))=Jmatrix0(idxPhaseEqPhase0(nj-N_gen))-Jmatrix0(idxLineB0(il)) !update sum for partial derivative phase-eq_ni respect to phase_ni
  enddo
!
! Lines which start in generator
  do i=1,LgenA
    il=idxLineAgen(i)
    ni=lines(il)%nodei
    nj=lines(il)%nodej
    aux=lines(il)%bij*cos(x0(ni)-x0(nj))
    Jmatrix0(idxLineA0(il))=aux*minv(ni)  ! partial derivative freq-eq_ni,gen respect to phase_nj
    Jmatrix0(idxFreqEqPhase0(ni))=Jmatrix0(idxFreqEqPhase0(ni))-Jmatrix0(idxLineA0(il)) !update sum for partial derivative freq-eq_nj respect to phase_nj
  enddo
!

! Lines which end in generator
  do i=1,LgenB
    il=idxLineBgen(i)
    ni=lines(il)%nodei
    nj=lines(il)%nodej
    aux=lines(il)%bij*cos(x0(nj)-x0(ni))
    Jmatrix0(idxLineB0(il))=aux*minv(nj)  ! partial derivative freq-eq_ni,gen respect to phase_nj
    Jmatrix0(idxFreqEqPhase0(nj))=Jmatrix0(idxFreqEqPhase0(nj))-Jmatrix0(idxLineB0(il)) !update sum for partial derivative freq-eq_nj respect to phase_nj
  enddo

  return
end subroutine build_jacobian_original
!
!-------------------------------------------------------------------------------


!------------------ Write output data ------------------------------------------
subroutine write_data
  implicit none
  integer :: i,ni,nj,il
  double precision :: balance

  write(*,*) 'Writing data to file'

  open(30,file=trim(resFile1)//'_'//trim(yy)//'-'//trim(mm)//'-'//trim(dd)//'_'//trim(hh)//'.00.csv',action='write')
  write(30,'(*(G0.16,:,","))') Ppc,(x0(i), i=1,Nt0) !

  open(40,file=trim(resFile2)//'_'//trim(yy)//'-'//trim(mm)//'-'//trim(dd)//'_'//trim(hh)//'.00.csv',action='write')
  if (check.eq.0) then
    write(40,'(*(G0.16,:,","))') (idxcol0(i), i=1,nzcoeffs0)
    write(40,'(*(G0.16,:,","))') (idxrow0(i), i=1,Nt0+1)
    check=1
  endif
  write(40,'(*(G0.16,:,","))') Ppc,(Jmatrix0(i), i=1,nzcoeffs0)


  do i=1,N
    balance=p(i)
    write(*,*) 'Node ',i,'=',p(i)
    do il=1,L
      ni=lines(il)%nodei
      nj=lines(il)%nodej
      if (i.eq.ni) then
        write(*,*) 'Line ',ni,'-',nj,' = ',lines(il)%bij*sin(nodes(ni)%theta-nodes(nj)%theta)
        balance=balance-lines(il)%bij*sin(x0(ni)-x0(nj))
      elseif (i.eq.nj) then
          write(*,*) 'Line ',ni,'-',nj,' = ',lines(il)%bij*sin(nodes(ni)%theta-nodes(nj)%theta)
        balance=balance-lines(il)%bij*sin(x0(nj)-x0(ni))
      endif
    enddo
    if (abs(balance).gt.0.01) write(*,*) 'Unbalance: ',i,balance
  enddo

  return
end subroutine write_data
!-------------------------------------------------------------------------------
end program newton_sparse
