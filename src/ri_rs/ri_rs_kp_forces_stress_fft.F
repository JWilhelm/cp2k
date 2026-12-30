!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Forces and stress from the derivative of the three-centre integrals d_lP(q) of periodic
!>        RI-RS, with the lattice Fourier transforms and the indices of ri_rs_kp_compute_d_lP_fft.
!>
!>          E = Re Σ_q Σ_lP B_lP(q)* d_lP(q),   d_lP(q) = w Σ_g ρ_lg(q) V_gP(q)                 (1)
!>
!>        with B_lP(q) given, here with the weight of q included, also of q = 0 if q = 0 is not a
!>        point of the mesh. The chain rule goes backwards through the equations of that module. Eqs. (2)-(6)
!>        give the derivatives of E with respect to the values of the functions on the grid:
!>
!>          U_l(r_g+S)  = dE/d(f_l(r_g+S)²) = w Re Σ_q exp(iq·S) Σ_P B_lP(q)* V_gP(q)            (2)
!>          G_l(r_g+S)  = dE/df_l(r_g+S) = 2 U_l(r_g+S) f_l(r_g+S)                              (3)
!>          dE/dϕ_μ(r_g-R) = 1/N Σ_K exp(iK·R) Σ_l G_lg(K)* X_lμ(K)                             (4)
!>          dE/dϕ_μ(r_l-R) = 1/N Σ_K exp(iK·R) Σ_g G_lg(K) X_gμ(K)                              (5)
!>          dE/dV_P(r_g-S) = w Re Σ_q exp(iq·S) Σ_l B_lP(q)* ρ_lg(q)                            (6)
!>
!>        with G_lg(K) = Σ_S exp(-iK·S) G_l(r_g+S). Then each of (4)-(6) is multiplied with the
!>        gradient of ϕ_μ or V_P. All three functions depend on the difference of two positions,
!>        which gives the forces on the atoms and the stress; w adds E to the diagonal of dE/dε. The
!>        points r_g do not move with the atoms.
!>
!> \author Jan Wilhelm
! **************************************************************************************************
MODULE ri_rs_kp_forces_stress_fft
   USE basis_set_types,                 ONLY: gto_basis_set_type
   USE cell_types,                      ONLY: cell_type
   USE fft_api,                         ONLY: fft_3d_c2r_local,&
                                              fft_3d_r2c_local
   USE fft_tools,                       ONLY: fft_allocate,&
                                              fft_deallocate
   USE kinds,                           ONLY: dp,&
                                              int_8
   USE machine,                         ONLY: m_walltime
   USE mathconstants,                   ONLY: z_one,&
                                              z_zero
   USE message_passing,                 ONLY: mp_comm_type,&
                                              mp_mem_avail_per_rank_GB
   USE omp_lib,                         ONLY: omp_destroy_lock,&
                                              omp_get_num_threads,&
                                              omp_get_thread_num,&
                                              omp_init_lock,&
                                              omp_lock_kind,&
                                              omp_set_lock,&
                                              omp_unset_lock
   USE particle_types,                  ONLY: particle_type
   USE ri_rs_ao_on_grid,                ONLY: evaluate_ao_basis_on_grid
   USE ri_rs_kp_compute_d_lP_fft,       ONLY: &
        allocate_block_arrays, cells_near_points, deallocate_block_arrays, &
        evaluate_functions_of_batch, f_l_of_block, lattice_transform_of_ao_at_r_l, &
        phases_of_translations_of_l, prepare_d_lP_fft, split_ranks_into_groups_of_l, &
        stride_between_blocks, transform_f_l_squared_to_q, transform_q_to_mesh, &
        write_progress_of_batches
   USE ri_rs_kp_compute_d_lP_numeric,   ONLY: mesh_slot,&
                                              signed_mesh_slot,&
                                              tabulate_ri_potentials,&
                                              weighted_ri_potential_gradients
   USE ri_rs_kp_orbitals_on_grid,       ONLY: image_position
   USE ri_rs_kp_types,                  ONLY: d_lP_batch_type,&
                                              d_lP_block_type,&
                                              d_lP_fft_type,&
                                              radial_interpolation_type,&
                                              ri_rs_kp_type
   USE ri_rs_memory_budget,             ONLY: budget_after_reserve,&
                                              bytes_per_GB
   USE ri_rs_types,                     ONLY: rows_of_rank
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

   CHARACTER(LEN=*), PARAMETER, PRIVATE :: moduleN = 'ri_rs_kp_forces_stress_fft'

   ! Largest number of elements of B_lP(q) in one broadcast. All broadcasts use the same buffer: the
   ! network adapter registers the memory of every new buffer, which takes much longer than sending
   INTEGER, PARAMETER :: elements_per_broadcast = 2**20

   PUBLIC :: add_virial, forces_stress_from_d_lP_fft

CONTAINS

! **************************************************************************************************
!> \brief Adds prefactor Re Σ_q w_q Σ_lP B_lP(q)* dd_lP(q) to the forces and the stress.
!> \param ri_rs_kp RI-RS k-point data
!> \param B_lP_q B_lP(q) of the q points owned in para_env, indexed (l, P, q), released on return
!> \param owned_q indices of the q points of B_lP_q
!> \param weighted_q indices of all q points with w_q > 0; N_k + 1 is q = 0 on shifted q meshes
!> \param index_of_minus_q index of -q; w_q = 2 for q /= -q, w_q = 1 for q = -q
!> \param prefactor factor in front of the sum
!> \param dE_dR dE/dR_A of this rank, indexed (Cartesian direction, atom); the term is added
!> \param virial -dE/dε (CP2K convention of pv_virial) is added
! **************************************************************************************************
   SUBROUTINE forces_stress_from_d_lP_fft(ri_rs_kp, B_lP_q, owned_q, weighted_q, index_of_minus_q, &
                                          prefactor, dE_dR, virial)
      TYPE(ri_rs_kp_type), POINTER                       :: ri_rs_kp
      COMPLEX(KIND=dp), ALLOCATABLE, INTENT(INOUT)       :: B_lP_q(:, :, :)
      INTEGER, INTENT(IN)                                :: owned_q(:), weighted_q(:), &
                                                            index_of_minus_q(:)
      REAL(KIND=dp), INTENT(IN)                          :: prefactor
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'forces_stress_from_d_lP_fft'

      COMPLEX(KIND=dp), ALLOCATABLE                      :: B_group(:, :, :), dE_dX_l(:, :, :)
      INTEGER                                            :: first_group_l, half_shift(3), handle, &
                                                            last_group_l
      REAL(KIND=dp)                                      :: available_GB, budget_GB, start_time
      TYPE(d_lP_fft_type)                                :: fft
      TYPE(mp_comm_type)                                 :: group_comm
      TYPE(radial_interpolation_type), ALLOCATABLE       :: ri_potentials(:)

      CALL timeset(routineN, handle)

      start_time = m_walltime()
      ! q_i = (m_i + s_i/2)/N_i with the half shifts s_i = 0 or 1 of the mesh
      half_shift(:) = MODULO(NINT(2.0_dp*ri_rs_kp%kpoints%nkp_grid*ri_rs_kp%qpoints%xkp(:, 1)), 2)
      CALL prepare_d_lP_fft(ri_rs_kp, ri_rs_kp%ri_rs%grid_points, ri_rs_kp%kpoints%nkp_grid, &
                            half_shift, ANY(half_shift /= 0), fft)
      CALL mp_mem_avail_per_rank_GB(ri_rs_kp%ri_rs%para_env, available_GB)
      budget_GB = budget_after_reserve(available_GB)/bytes_per_GB
      IF (available_GB <= 0.0_dp) budget_GB = -1.0_dp
      CALL split_ranks_into_groups_of_l(ri_rs_kp, .TRUE., budget_GB, fft, first_group_l, &
                                        last_group_l, group_comm)

      ! w prefactor w_q B_lP(q) for the rows l of the group and one of each pair q, -q
      CALL collect_B_lP_q_of_group(ri_rs_kp, fft, B_lP_q, owned_q, weighted_q, index_of_minus_q, &
                                   prefactor*fft%points%weight, first_group_l, last_group_l, &
                                   B_group)
      DEALLOCATE (B_lP_q)

      CALL tabulate_ri_potentials(ri_rs_kp, fft%points, ri_potentials)
      CALL lattice_transform_of_ao_at_r_l(ri_rs_kp, fft, first_group_l, last_group_l)

      ! Eqs. (2)-(4) and (6), and Σ_g G_lg(K) X_gμ(K) of Eq. (5)
      CALL integrate_d_lP_derivative(ri_rs_kp, fft, ri_potentials, B_group, first_group_l, &
                                     group_comm, start_time, dE_dX_l, dE_dR, virial)
      DEALLOCATE (B_group, fft%X, ri_potentials)

      ! Eq. (5) times ∇ϕ_μ(r_l - R)
      CALL add_gradient_of_ao_at_r_l(ri_rs_kp, fft, first_group_l, dE_dX_l, dE_dR, virial)
      DEALLOCATE (dE_dX_l)
      CALL group_comm%free()

      IF (ri_rs_kp%ri_rs%unit_nr > 0) THEN
         WRITE (ri_rs_kp%ri_rs%unit_nr, '(T2,A,T69,F10.1,A)') &
            'd_lP derivative on the uniform grid, Exec. time:', m_walltime() - start_time, ' s'
      END IF

      CALL timestop(handle)

   END SUBROUTINE forces_stress_from_d_lP_fft

! **************************************************************************************************
!> \brief Factor times w_q B_lP(q) of the rows l of a group of ranks, for the point q of every pair
!>        q, -q that fft%slot_of_q contains. The rank that owns a q point sends B_lP(q) to all
!>        ranks.
!> \param ri_rs_kp RI-RS k-point data
!> \param fft integration points, translations and q points
!> \param B_lP_q B_lP(q) of the owned q points, indexed (l, P, q)
!> \param owned_q indices of the q points of B_lP_q
!> \param weighted_q indices of all q points with w_q > 0
!> \param index_of_minus_q index of -q
!> \param factor ...
!> \param first_group_l first row l of the group
!> \param last_group_l last row l of the group
!> \param B_group result, indexed (l, P, position of q in fft%slot_of_q)
! **************************************************************************************************
   SUBROUTINE collect_B_lP_q_of_group(ri_rs_kp, fft, B_lP_q, owned_q, weighted_q, &
                                      index_of_minus_q, factor, first_group_l, last_group_l, &
                                      B_group)
      TYPE(ri_rs_kp_type), POINTER                       :: ri_rs_kp
      TYPE(d_lP_fft_type), INTENT(IN)                    :: fft
      COMPLEX(KIND=dp), INTENT(IN)                       :: B_lP_q(:, :, :)
      INTEGER, INTENT(IN)                                :: owned_q(:), weighted_q(:), &
                                                            index_of_minus_q(:)
      REAL(KIND=dp), INTENT(IN)                          :: factor
      INTEGER, INTENT(IN)                                :: first_group_l, last_group_l
      COMPLEX(KIND=dp), ALLOCATABLE, INTENT(OUT)         :: B_group(:, :, :)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'collect_B_lP_q_of_group'

      COMPLEX(KIND=dp), ALLOCATABLE                      :: B(:, :), phases(:)
      INTEGER                                            :: columns, first_P, handle, i_P, i_q, iq, &
                                                            last_P, m, owner, slot
      LOGICAL                                            :: minus_q
      REAL(KIND=dp)                                      :: q_weight

      CALL timeset(routineN, handle)

      CPASSERT(SIZE(weighted_q) == fft%n_q)
      columns = MIN(ri_rs_kp%n_RI, MAX(1, elements_per_broadcast/ri_rs_kp%ri_rs%n_grid_points))
      ALLOCATE (B(ri_rs_kp%ri_rs%n_grid_points, columns))
      ALLOCATE (B_group(last_group_l - first_group_l + 1, ri_rs_kp%n_RI, fft%n_q), &
                phases(last_group_l - first_group_l + 1))
      DO m = 1, fft%n_q
         iq = weighted_q(m)
         owner = MODULO(iq, ri_rs_kp%ri_rs%para_env%num_pe)
         q_weight = MERGE(2.0_dp, 1.0_dp, index_of_minus_q(iq) > iq)
         IF (iq > ri_rs_kp%nkp) THEN
            slot = fft%n_stored
         ELSE
            slot = mesh_slot(NINT(fft%mesh*ri_rs_kp%qpoints%xkp(:, iq) - 0.5_dp*fft%half_shift), &
                             fft%mesh)
         END IF
         i_q = FINDLOC(fft%slot_of_q(1:fft%n_q), slot, DIM=1)
         ! d_lP(-q) = d_lP(q)*
         minus_q = i_q == 0
         IF (minus_q) i_q = FINDLOC(fft%slot_of_minus_q(1:fft%n_q), slot, DIM=1)
         ! From the points r_l + W_l of B to the points r_l next to their atom
         phases(:) = CONJG(phases_of_translations_of_l(fft, fft%slot_of_q(i_q), first_group_l, &
                                                       SIZE(phases)))
         DO first_P = 1, ri_rs_kp%n_RI, columns
            last_P = MIN(first_P + columns - 1, ri_rs_kp%n_RI)
            IF (owner == ri_rs_kp%ri_rs%para_env%mepos) THEN
               B(:, 1:last_P - first_P + 1) = B_lP_q(:, first_P:last_P, &
                                                     FINDLOC(owned_q, iq, DIM=1))
            END IF
            CALL ri_rs_kp%ri_rs%para_env%bcast(B, owner)
            IF (minus_q) B(:, :) = CONJG(B)
            DO i_P = first_P, last_P
               B_group(:, i_P, i_q) = factor*q_weight*phases*B(fft%l_of_row, i_P - first_P + 1)
            END DO
         END DO
      END DO

      CALL timestop(handle)

   END SUBROUTINE collect_B_lP_q_of_group

! **************************************************************************************************
!> \brief Eqs. (2)-(6) of the module header for the points r_g of this rank: adds the terms with
!>        ∇ϕ_μ(r_g - R) and ∇V_P(r_g - S) to the forces and the stress and sums dE/dX_lμ(K).
!> \param ri_rs_kp RI-RS k-point data
!> \param fft integration points, translations and q points
!> \param ri_potentials radial tables of V_P
!> \param B B_lP(q) of collect_B_lP_q_of_group, which contains the weights w and w_q
!> \param first_group_l first row l of the group of ranks
!> \param group_comm ranks of the group, which share the points r_g
!> \param start_time start of the calculation for the progress lines
!> \param dE_dX_l Σ_g G_lg(K) X_gμ(K), indexed (l, μ, K)
!> \param dE_dR dE/dR_A, indexed (Cartesian direction, atom)
!> \param virial -dE/dε
! **************************************************************************************************
   SUBROUTINE integrate_d_lP_derivative(ri_rs_kp, fft, ri_potentials, B, first_group_l, &
                                        group_comm, start_time, dE_dX_l, dE_dR, virial)
      TYPE(ri_rs_kp_type), POINTER                       :: ri_rs_kp
      TYPE(d_lP_fft_type), INTENT(IN)                    :: fft
      TYPE(radial_interpolation_type), INTENT(IN)        :: ri_potentials(:)
      COMPLEX(KIND=dp), CONTIGUOUS, INTENT(IN)           :: B(:, :, :)
      INTEGER, INTENT(IN)                                :: first_group_l
      TYPE(mp_comm_type), INTENT(IN)                     :: group_comm
      REAL(KIND=dp), INTENT(IN)                          :: start_time
      COMPLEX(KIND=dp), ALLOCATABLE, INTENT(OUT)         :: dE_dX_l(:, :, :)
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'integrate_d_lP_derivative'

      COMPLEX(KIND=dp), ALLOCATABLE                      :: dE_dV(:, :, :), dE_dX_g(:, :, :)
      INTEGER                                            :: block, first, handle, i_K, i_q, last, &
                                                            next_progress
      INTEGER(KIND=int_8)                                :: i_batch
      REAL(KIND=dp), ALLOCATABLE                         :: B_real_q(:, :, :), dE_dV_real_q(:, :, :)
      TYPE(d_lP_batch_type)                              :: batch
      TYPE(d_lP_block_type)                              :: arrays
      INTEGER(KIND=omp_lock_kind)                        :: q_locks(fft%n_q), &
                                                            K_locks(fft%n_frequencies)

      CALL timeset(routineN, handle)

      ! Only the real part of B_lP(q) contributes for q = -q
      ALLOCATE (B_real_q, SOURCE=REAL(B(:, :, fft%n_q - fft%n_real_q + 1:fft%n_q), dp))
      ALLOCATE (dE_dX_l(SIZE(B, 1), ri_rs_kp%n_ao, fft%n_frequencies))
      ALLOCATE (dE_dX_g(fft%points_per_batch, ri_rs_kp%n_ao, fft%n_frequencies), &
                dE_dV(fft%points_per_batch, ri_rs_kp%n_RI, fft%n_stored), &
                dE_dV_real_q(fft%points_per_batch, ri_rs_kp%n_RI, fft%n_real_q))
      DO i_K = 1, fft%n_frequencies
         CALL omp_init_lock(K_locks(i_K))
      END DO
      DO i_q = 1, fft%n_q
         CALL omp_init_lock(q_locks(i_q))
      END DO
      next_progress = 1

      !$OMP PARALLEL DEFAULT(NONE) SHARED(ri_rs_kp, fft, ri_potentials, B, B_real_q, &
      !$OMP        first_group_l, group_comm, batch, dE_dX_l, dE_dX_g, dE_dV, dE_dV_real_q, &
      !$OMP        K_locks, q_locks, next_progress, start_time) &
      !$OMP PRIVATE(arrays, block, first, i_batch, i_K, last) REDUCTION(+:dE_dR, virial)
      !$OMP DO SCHEDULE(STATIC)
      DO i_K = 1, fft%n_frequencies
         dE_dX_l(:, :, i_K) = z_zero
      END DO
      !$OMP END DO
      CALL allocate_block_arrays(fft, arrays)
      DO i_batch = group_comm%mepos + 1, fft%n_batches, group_comm%num_pe
         CALL evaluate_functions_of_batch(ri_rs_kp, fft, ri_potentials, i_batch, batch)
         CALL rows_of_rank(batch%n_points, omp_get_thread_num(), omp_get_num_threads(), &
                           first, last)
         dE_dX_g(first:last, :, :) = z_zero
         dE_dV(first:last, :, :) = z_zero
         dE_dV_real_q(first:last, :, :) = 0.0_dp
         !$OMP BARRIER
         !$OMP DO SCHEDULE(DYNAMIC)
         DO block = 1, fft%n_blocks
            CALL add_derivatives_of_block_of_rows(ri_rs_kp, fft, B, B_real_q, batch, arrays, block, &
                                                  first_group_l, K_locks, q_locks, dE_dX_l, dE_dX_g, &
                                                  dE_dV, dE_dV_real_q, virial)
         END DO
         !$OMP END DO
         ! Eq. (4) times ∇ϕ_μ(r_g - R) and Eq. (6) times ∇V_P(r_g - S)
         IF (first <= last) THEN
            CALL add_gradient_of_ao(ri_rs_kp, fft, batch%points(:, first:last), &
                                    ri_rs_kp%ri_rs%radius_ao_per_atom, dE_dX_g(first:last, :, :), &
                                    dE_dR, virial)
            CALL add_gradient_of_ri_potentials(ri_rs_kp, fft, ri_potentials, &
                                               batch%points(:, first:last), dE_dV(first:last, :, :), &
                                               dE_dV_real_q(first:last, :, :), dE_dR, virial)
         END IF
         !$OMP BARRIER
         CALL write_progress_of_batches(ri_rs_kp, fft, group_comm, 'd_lP derivative, batch done', &
                                        start_time, i_batch, next_progress)
      END DO
      CALL deallocate_block_arrays(arrays)
      !$OMP END PARALLEL
      DO i_K = 1, fft%n_frequencies
         CALL omp_destroy_lock(K_locks(i_K))
      END DO
      DO i_q = 1, fft%n_q
         CALL omp_destroy_lock(q_locks(i_q))
      END DO

      CALL timestop(handle)

   END SUBROUTINE integrate_d_lP_derivative

! **************************************************************************************************
!> \brief Eqs. (2), (3) and the sums over l and g of Eqs. (4)-(6) for a batch of points r_g and a
!>        block of rows l.
!> \param ri_rs_kp RI-RS k-point data
!> \param fft X_lμ(K), integration points, translations and q points
!> \param B B_lP(q), indexed (l, P, q)
!> \param B_real_q real part of B_lP(q) of the points q = -q
!> \param batch functions at the points r_g of the batch
!> \param arrays work arrays of the thread
!> \param block number of the block
!> \param first_group_l first row l of B and dE_dX_l
!> \param K_locks lock of dE/dX_gμ(K) for every K
!> \param q_locks lock of dE/dV_gP(q) for every q point
!> \param dE_dX_l Σ_g G_lg(K) X_gμ(K), indexed (l, μ, K)
!> \param dE_dX_g Σ_l G_lg(K)* X_lμ(K), indexed (g, μ, K)
!> \param dE_dV Σ_l B_lP(q) ρ_lg(q)*, indexed (g, P, slot of q)
!> \param dE_dV_real_q the same for the points q = -q
!> \param virial -dE/dε
! **************************************************************************************************
   SUBROUTINE add_derivatives_of_block_of_rows(ri_rs_kp, fft, B, B_real_q, batch, arrays, block, &
                                               first_group_l, K_locks, q_locks, dE_dX_l, dE_dX_g, &
                                               dE_dV, dE_dV_real_q, virial)
      TYPE(ri_rs_kp_type), POINTER                       :: ri_rs_kp
      TYPE(d_lP_fft_type), INTENT(IN)                    :: fft
      COMPLEX(KIND=dp), CONTIGUOUS, INTENT(IN)           :: B(:, :, :)
      REAL(KIND=dp), CONTIGUOUS, INTENT(IN)              :: B_real_q(:, :, :)
      TYPE(d_lP_batch_type), INTENT(IN)                  :: batch
      TYPE(d_lP_block_type), INTENT(INOUT)               :: arrays
      INTEGER, INTENT(IN)                                :: block, first_group_l
      INTEGER(KIND=omp_lock_kind), INTENT(INOUT)         :: K_locks(:), q_locks(:)
      COMPLEX(KIND=dp), CONTIGUOUS, INTENT(INOUT)        :: dE_dX_l(first_group_l:, :, :), &
                                                            dE_dX_g(:, :, :), dE_dV(:, :, :)
      REAL(KIND=dp), CONTIGUOUS, INTENT(INOUT)           :: dE_dV_real_q(:, :, :)
      REAL(KIND=dp), INTENT(INOUT)                       :: virial(3, 3)

      COMPLEX(KIND=dp), CONTIGUOUS, POINTER              :: G_K(:, :, :)
      INTEGER                                            :: first_l, i_K, n_points, n_rows, shift
      REAL(KIND=dp), CONTIGUOUS, POINTER                 :: f(:, :, :)

      first_l = fft%first_l_of_block(block)
      n_rows = fft%first_l_of_block(block + 1) - first_l
      n_points = batch%n_points
      CALL f_l_of_block(fft, first_l, n_rows, batch, arrays, f)
      CALL f_l_to_dE_df_l(ri_rs_kp, fft, batch, arrays, block, first_l - first_group_l + 1, B, &
                          B_real_q, q_locks, f, dE_dV, dE_dV_real_q, virial)
      ! G_lg(K) and its products with X_lμ(K) and X_gμ(K)
      G_K(1:n_rows, 1:n_points, 1:fft%n_frequencies) => arrays%F_K
      CALL fft_3d_r2c_local(fft%n_cells, n_rows*n_points, .TRUE., .TRUE., f, G_K)
      DO shift = 1, fft%n_frequencies
         i_K = 1 + MODULO(shift + block*stride_between_blocks, fft%n_frequencies)
         CALL zgemm('N', 'N', n_rows, ri_rs_kp%n_ao, n_points, z_one, G_K(1, 1, i_K), n_rows, &
                    batch%X(1, 1, i_K), SIZE(batch%X, 1), z_one, dE_dX_l(first_l, 1, i_K), &
                    SIZE(dE_dX_l, 1))
         CALL omp_set_lock(K_locks(i_K))
         CALL zgemm('C', 'N', n_points, ri_rs_kp%n_ao, n_rows, z_one, G_K(1, 1, i_K), n_rows, &
                    fft%X(first_l, 1, i_K), SIZE(fft%X, 1), z_one, dE_dX_g(1, 1, i_K), &
                    SIZE(dE_dX_g, 1))
         CALL omp_unset_lock(K_locks(i_K))
      END DO

   END SUBROUTINE add_derivatives_of_block_of_rows

! **************************************************************************************************
!> \brief Replaces f_l(r_g+S) by G_l(r_g+S) = dE/df_l(r_g+S) of Eqs. (2), (3) and adds the sum
!>        over l of Eq. (6). The sum of U_l f_l² is the contribution to the energy, which the
!>        integration weight w adds to the diagonal of dE/dε.
!> \param ri_rs_kp RI-RS k-point data
!> \param fft integration points, translations and q points
!> \param batch functions at the points r_g of the batch
!> \param arrays work arrays of the thread
!> \param block number of the block of rows l
!> \param row first row of the block in B
!> \param B B_lP(q), indexed (l, P, q)
!> \param B_real_q real part of B_lP(q) of the points q = -q
!> \param q_locks lock of dE_dV and dE_dV_real_q for every q point
!> \param f f_l(r_g+S) on input, G_l(r_g+S) on return, indexed (l, g, S)
!> \param dE_dV Σ_l B_lP(q) ρ_lg(q)*, indexed (g, P, slot of q)
!> \param dE_dV_real_q the same for the points q = -q
!> \param virial -dE/dε
! **************************************************************************************************
   SUBROUTINE f_l_to_dE_df_l(ri_rs_kp, fft, batch, arrays, block, row, B, B_real_q, q_locks, f, &
                             dE_dV, dE_dV_real_q, virial)
      TYPE(ri_rs_kp_type), POINTER                       :: ri_rs_kp
      TYPE(d_lP_fft_type), INTENT(IN)                    :: fft
      TYPE(d_lP_batch_type), INTENT(IN)                  :: batch
      TYPE(d_lP_block_type), INTENT(INOUT)               :: arrays
      INTEGER, INTENT(IN)                                :: block, row
      COMPLEX(KIND=dp), CONTIGUOUS, INTENT(IN)           :: B(:, :, :)
      REAL(KIND=dp), CONTIGUOUS, INTENT(IN)              :: B_real_q(:, :, :)
      INTEGER(KIND=omp_lock_kind), INTENT(INOUT)         :: q_locks(:)
      REAL(KIND=dp), CONTIGUOUS, INTENT(INOUT)           :: f(:, :, :)
      COMPLEX(KIND=dp), CONTIGUOUS, INTENT(INOUT)        :: dE_dV(:, :, :)
      REAL(KIND=dp), CONTIGUOUS, INTENT(INOUT)           :: dE_dV_real_q(:, :, :)
      REAL(KIND=dp), INTENT(INOUT)                       :: virial(3, 3)

      COMPLEX(KIND=dp), CONTIGUOUS, POINTER              :: rho_q(:, :, :)
      INTEGER                                            :: i, i_point, i_q, i_real_q, i_S, &
                                                            n_points, n_rows, nearest_atom, shift, &
                                                            signed_slot, slot
      REAL(KIND=dp)                                      :: energy
      REAL(KIND=dp), ALLOCATABLE                         :: rho_real_q(:, :)
      REAL(KIND=dp)                                      :: U(SIZE(f, 1))

      n_rows = SIZE(f, 1)
      n_points = batch%n_points
      nearest_atom = fft%nearest_atom(fft%first_l_of_block(block))
      ALLOCATE (rho_real_q(n_rows, n_points))
      rho_q(1:n_rows, 1:n_points, 1:fft%n_stored) => arrays%rho_q
      ! Σ_l B_lP(q) ρ_lg(q)*
      CALL transform_f_l_squared_to_q(fft, batch%signed_slots(:, :, nearest_atom), n_rows, n_points, &
                                      f, rho_q)
      DO shift = 1, fft%n_q
         i_q = 1 + MODULO(shift + block*stride_between_blocks, fft%n_q)
         slot = fft%slot_of_q(i_q)
         i_real_q = i_q - (fft%n_q - fft%n_real_q)
         IF (i_real_q > 0) rho_real_q(:, :) = REAL(rho_q(:, :, slot), dp)
         CALL omp_set_lock(q_locks(i_q))
         IF (i_real_q > 0) THEN
            CALL dgemm('T', 'N', n_points, ri_rs_kp%n_RI, n_rows, 1.0_dp, rho_real_q(1, 1), n_rows, &
                       B_real_q(row, 1, i_real_q), SIZE(B_real_q, 1), 1.0_dp, &
                       dE_dV_real_q(1, 1, i_real_q), SIZE(dE_dV_real_q, 1))
         ELSE
            CALL zgemm('C', 'N', n_points, ri_rs_kp%n_RI, n_rows, z_one, rho_q(1, 1, slot), n_rows, &
                       B(row, 1, i_q), SIZE(B, 1), z_one, dE_dV(1, 1, slot), SIZE(dE_dV, 1))
         END IF
         CALL omp_unset_lock(q_locks(i_q))
      END DO

      ! Eq. (2): U_l(r_g+S) = Re Σ_q exp(-iq·S) Σ_P B_lP(q) V_gP(q)*
      rho_q(:, :, :) = z_zero
      DO i_q = 1, fft%n_q - fft%n_real_q
         slot = fft%slot_of_q(i_q)
         CALL zgemm('N', 'C', n_rows, n_points, ri_rs_kp%n_RI, z_one, B(row, 1, i_q), &
                    SIZE(B, 1), &
                    batch%V_q(1, 1, slot), SIZE(batch%V_q, 1), z_zero, rho_q(1, 1, slot), n_rows)
      END DO
      DO i_real_q = 1, fft%n_real_q
         CALL dgemm('N', 'T', n_rows, n_points, ri_rs_kp%n_RI, 1.0_dp, &
                    B_real_q(row, 1, i_real_q), SIZE(B_real_q, 1), batch%V_real_q(1, 1, i_real_q), &
                    SIZE(batch%V_real_q, 1), 0.0_dp, rho_real_q(1, 1), n_rows)
         rho_q(:, :, fft%slot_of_q(fft%n_q - fft%n_real_q + i_real_q)) = &
            CMPLX(rho_real_q, 0.0_dp, dp)
      END DO
      CALL transform_q_to_mesh(fft, n_rows*n_points, rho_q)

      ! Eq. (3): G_l(r_g+S) = 2 U_l(r_g+S) f_l(r_g+S)
      energy = 0.0_dp
      DO i_S = 1, fft%n_translations
         DO i_point = 1, n_points
            signed_slot = batch%signed_slots(i_S, i_point, nearest_atom)
            slot = ABS(signed_slot)
            U(:) = SIGN(1, signed_slot)*REAL(rho_q(:, i_point, slot), dp)
            IF (fft%n_stored > fft%n_mesh_points) THEN
               U(:) = U + REAL(rho_q(:, i_point, fft%n_stored), dp)
            END IF
            U(:) = U*f(:, i_point, i_S)
            energy = energy + DOT_PRODUCT(U, f(:, i_point, i_S))
            f(:, i_point, i_S) = 2.0_dp*U
         END DO
      END DO
      DO i = 1, 3
         virial(i, i) = virial(i, i) - energy
      END DO

   END SUBROUTINE f_l_to_dE_df_l

! **************************************************************************************************
!> \brief Adds Σ_PgS dE/dV_P(r_g - S) ∇V_P(r_g - S) of the RI centres, see Eq. (6).
!> \param ri_rs_kp RI-RS k-point data
!> \param fft integration points, translations and q points
!> \param ri_potentials radial tables of V_P
!> \param points r_g, indexed (Cartesian direction, g)
!> \param dE_dV Σ_l B_lP(q) ρ_lg(q)*, indexed (g, P, slot of q)
!> \param dE_dV_real_q the same for the points q = -q
!> \param dE_dR dE/dR_A, indexed (Cartesian direction, atom)
!> \param virial -dE/dε
! **************************************************************************************************
   SUBROUTINE add_gradient_of_ri_potentials(ri_rs_kp, fft, ri_potentials, points, &
                                            dE_dV, dE_dV_real_q, dE_dR, virial)
      TYPE(ri_rs_kp_type), POINTER                       :: ri_rs_kp
      TYPE(d_lP_fft_type), INTENT(IN)                    :: fft
      TYPE(radial_interpolation_type), INTENT(IN)        :: ri_potentials(:)
      REAL(KIND=dp), INTENT(IN)                          :: points(:, :)
      COMPLEX(KIND=dp), INTENT(IN)                       :: dE_dV(:, :, :)
      REAL(KIND=dp), INTENT(IN)                          :: dE_dV_real_q(:, :, :)
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)

      COMPLEX(KIND=dp), ALLOCATABLE                      :: dE_dV_T(:, :, :)
      INTEGER                                            :: first_P, i_atom, i_cell, i_point, &
                                                            last_P, n_cells, n_points, signed_slot
      INTEGER, ALLOCATABLE                               :: cells(:, :)
      REAL(KIND=dp)                                      :: image_center(3)
      REAL(KIND=dp), ALLOCATABLE                         :: gradients(:, :), weights(:, :)
      TYPE(gto_basis_set_type), POINTER                  :: basis
      TYPE(particle_type), DIMENSION(:), POINTER         :: particle_set

      particle_set => ri_rs_kp%ri_rs%particle_set
      n_points = SIZE(points, 2)
      ALLOCATE (dE_dV_T, SOURCE=dE_dV)
      dE_dV_T(:, :, fft%slot_of_q(fft%n_q - fft%n_real_q + 1:fft%n_q)) = &
         CMPLX(dE_dV_real_q, 0.0_dp, dp)
      CALL transform_q_to_mesh(fft, n_points*ri_rs_kp%n_RI, dE_dV_T)
      ALLOCATE (gradients(3, n_points))
      DO i_atom = 1, ri_rs_kp%ri_rs%n_atom
         first_P = ri_rs_kp%i_RI_start_from_atom(i_atom)
         last_P = ri_rs_kp%i_RI_end_from_atom(i_atom)
         ALLOCATE (weights(n_points, last_P - first_P + 1))
         basis => ri_rs_kp%ri_rs%basis_set_RI_3c(particle_set(i_atom)%atomic_kind%kind_number)% &
                  gto_basis_set
         CALL cells_near_points(ri_rs_kp%ri_rs%cell, image_position(ri_rs_kp, i_atom, [0, 0, 0]), &
                                ri_potentials(i_atom)%cutoff_radius, points, cells, &
                                n_cells)
         DO i_cell = 1, n_cells
            image_center(:) = image_position(ri_rs_kp, i_atom, cells(:, i_cell))
            signed_slot = signed_mesh_slot(cells(:, i_cell), fft%mesh, fft%half_shift)
            weights(:, :) = SIGN(1, signed_slot)*REAL(dE_dV_T(:, first_P:last_P, ABS(signed_slot)), &
                                                      dp)
            IF (fft%n_stored > fft%n_mesh_points) THEN
               weights(:, :) = weights + REAL(dE_dV_T(:, first_P:last_P, fft%n_stored), dp)
            END IF
            CALL weighted_ri_potential_gradients(weights, points, basis, image_center, &
                                                 ri_potentials(i_atom), gradients)
            DO i_point = 1, n_points
               dE_dR(:, i_atom) = dE_dR(:, i_atom) - gradients(:, i_point)
               CALL add_virial(virial, gradients(:, i_point), points(:, i_point) - image_center)
            END DO
         END DO
         DEALLOCATE (weights)
      END DO

   END SUBROUTINE add_gradient_of_ri_potentials

! **************************************************************************************************
!> \brief Adds Σ_lμR dE/dϕ_μ(r_l - R) ∇ϕ_μ(r_l - R), see Eq. (5).
!> \param ri_rs_kp RI-RS k-point data
!> \param fft integration points, translations and q points
!> \param first_group_l first row l of dE_dX_l
!> \param dE_dX_l Σ_g G_lg(K) X_gμ(K) of the points r_g of this rank, indexed (l, μ, K)
!> \param dE_dR dE/dR_A, indexed (Cartesian direction, atom)
!> \param virial -dE/dε
! **************************************************************************************************
   SUBROUTINE add_gradient_of_ao_at_r_l(ri_rs_kp, fft, first_group_l, dE_dX_l, dE_dR, virial)
      TYPE(ri_rs_kp_type), POINTER                       :: ri_rs_kp
      TYPE(d_lP_fft_type), INTENT(IN)                    :: fft
      INTEGER, INTENT(IN)                                :: first_group_l
      COMPLEX(KIND=dp), INTENT(IN)                       :: dE_dX_l(first_group_l:, :, :)
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)

      CHARACTER(LEN=*), PARAMETER :: routineN = 'add_gradient_of_ao_at_r_l'

      INTEGER                                            :: block, first_l, handle, last_l

      CALL timeset(routineN, handle)

      !$OMP PARALLEL DO DEFAULT(NONE) SHARED(ri_rs_kp, fft, dE_dX_l) SCHEDULE(DYNAMIC) &
      !$OMP PRIVATE(block, first_l, last_l) REDUCTION(+:dE_dR, virial)
      DO block = 1, fft%n_blocks
         first_l = fft%first_l_of_block(block)
         last_l = fft%first_l_of_block(block + 1) - 1
         CALL add_gradient_of_ao(ri_rs_kp, fft, fft%points_l(:, first_l:last_l), fft%ao_radius_at_r_l, &
                                 dE_dX_l(first_l:last_l, :, :), dE_dR, virial, &
                                 fft%l_of_row(first_l:last_l))
      END DO
      !$OMP END PARALLEL DO

      CALL timestop(handle)

   END SUBROUTINE add_gradient_of_ao_at_r_l

! **************************************************************************************************
!> \brief Adds Σ dE/dϕ_μ(r - R) ∇ϕ_μ(r - R) of neighbouring points r and all images R to the forces
!>        and the stress, with dE/dϕ_μ(r - R) = 1/N Σ_K exp(iK·R) dE/dX_μ(r, K). ϕ_μ depends on r and
!>        on the position of the atom only through their difference.
!> \param ri_rs_kp RI-RS k-point data
!> \param fft integration points, translations and q points
!> \param points r, indexed (Cartesian direction, point)
!> \param radius distance from every atom beyond which its atomic orbitals are zero
!> \param dE_dX dE/dX_μ(r, K), indexed (point, μ, K)
!> \param dE_dR dE/dR_A, indexed (Cartesian direction, atom)
!> \param virial -dE/dε
!> \param l_of_point RI-RS point l of every r, which moves with its atom; without it, the points r
!>        are integration points, which are fixed in space
! **************************************************************************************************
   SUBROUTINE add_gradient_of_ao(ri_rs_kp, fft, points, radius, dE_dX, dE_dR, virial, l_of_point)
      TYPE(ri_rs_kp_type), POINTER                       :: ri_rs_kp
      TYPE(d_lP_fft_type), INTENT(IN)                    :: fft
      REAL(KIND=dp), INTENT(IN)                          :: points(:, :), radius(:)
      COMPLEX(KIND=dp), INTENT(IN)                       :: dE_dX(:, :, :)
      REAL(KIND=dp), INTENT(INOUT)                       :: dE_dR(:, :), virial(3, 3)
      INTEGER, INTENT(IN), OPTIONAL                      :: l_of_point(:)

      COMPLEX(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: dE_dX_atom
      INTEGER                                            :: atom_of_l, first_ao, i, i_atom, i_cell, &
                                                            i_mu, i_point, l, n_ao, n_cells, &
                                                            n_points, slot
      INTEGER, ALLOCATABLE                               :: cells(:, :)
      REAL(KIND=dp)                                      :: position(3), separation(3), term(3)
      REAL(KIND=dp), ALLOCATABLE                         :: ao_gradients(:, :, :), ao_values(:, :)
      REAL(KIND=dp), CONTIGUOUS, DIMENSION(:, :), &
         POINTER                                         :: dE_dphi
      TYPE(cell_type), POINTER                           :: cell
      TYPE(gto_basis_set_type), POINTER                  :: basis

      cell => ri_rs_kp%ri_rs%cell
      n_points = SIZE(points, 2)
      DO i_atom = 1, ri_rs_kp%ri_rs%n_atom
         first_ao = ri_rs_kp%i_ao_start_from_atom(i_atom)
         n_ao = ri_rs_kp%i_ao_end_from_atom(i_atom) - first_ao + 1
         basis => ri_rs_kp%ri_rs%basis_set_AO(ri_rs_kp%ri_rs%particle_set(i_atom)% &
                                              atomic_kind%kind_number)%gto_basis_set
         NULLIFY (dE_dphi, dE_dX_atom)
         CALL fft_allocate(dE_dX_atom, [n_points*n_ao, fft%n_frequencies])
         CALL fft_allocate(dE_dphi, [n_points*n_ao, fft%n_translations])
         DO i_mu = 1, n_ao
            i = (i_mu - 1)*n_points
            dE_dX_atom(i + 1:i + n_points, :) = dE_dX(:, first_ao + i_mu - 1, :)/fft%n_translations
         END DO
         CALL fft_3d_c2r_local(fft%n_cells, n_points*n_ao, .TRUE., .TRUE., dE_dX_atom, dE_dphi)
         ALLOCATE (ao_values(n_points, n_ao), ao_gradients(3, n_points, n_ao))
         CALL cells_near_points(cell, image_position(ri_rs_kp, i_atom, [0, 0, 0]), radius(i_atom), &
                                points, cells, n_cells)
         DO i_cell = 1, n_cells
            position(:) = image_position(ri_rs_kp, i_atom, cells(:, i_cell))
            slot = mesh_slot(cells(:, i_cell), fft%n_cells)
            ao_values(:, :) = 0.0_dp
            ao_gradients(:, :, :) = 0.0_dp
            CALL evaluate_ao_basis_on_grid(ao_values, points, basis, position, cell, &
                                           dphi=ao_gradients, cutoff_squared=radius(i_atom)**2, &
                                           minimum_image=.FALSE.)
            DO i_point = 1, n_points
               term(:) = 0.0_dp
               DO i_mu = 1, n_ao
                  term(:) = term + dE_dphi((i_mu - 1)*n_points + i_point, slot)* &
                            ao_gradients(:, i_point, i_mu)
               END DO
               separation(:) = points(:, i_point) - position
               IF (PRESENT(l_of_point)) THEN
                  l = l_of_point(i_point)
                  atom_of_l = ri_rs_kp%ri_rs%grid_point_atom(l)
                  dE_dR(:, atom_of_l) = dE_dR(:, atom_of_l) + term
                  separation(:) = separation - ri_rs_kp%ri_rs%grid_point_offset(:, l)
               END IF
               dE_dR(:, i_atom) = dE_dR(:, i_atom) - term
               CALL add_virial(virial, term, separation)
            END DO
         END DO
         CALL fft_deallocate(dE_dX_atom)
         CALL fft_deallocate(dE_dphi)
         DEALLOCATE (ao_values, ao_gradients)
      END DO

   END SUBROUTINE add_gradient_of_ao

! **************************************************************************************************
!> \brief virial -= term ⊗ separation: -dE/dε of a force term along the relative position of its
!>        centres.
!> \param virial -dE/dε, indexed (Cartesian direction of the term, Cartesian direction of the
!>        separation)
!> \param term dE/dR of the first centre, its negative acting on the second centre
!> \param separation position of the first centre minus the position of the second centre [bohr]
! **************************************************************************************************
   PURE SUBROUTINE add_virial(virial, term, separation)
      REAL(KIND=dp), INTENT(INOUT)                       :: virial(3, 3)
      REAL(KIND=dp), INTENT(IN)                          :: term(3), separation(3)

      INTEGER                                            :: i

      DO i = 1, 3
         virial(:, i) = virial(:, i) - term(:)*separation(i)
      END DO

   END SUBROUTINE add_virial

END MODULE ri_rs_kp_forces_stress_fft
