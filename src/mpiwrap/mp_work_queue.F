!--------------------------------------------------------------------------------------------------!
!   CP2K: A general program to perform molecular dynamics simulations                              !
!   Copyright 2000-2026 CP2K developers group <https://cp2k.org>                                   !
!                                                                                                  !
!   SPDX-License-Identifier: GPL-2.0-or-later                                                      !
!--------------------------------------------------------------------------------------------------!

! **************************************************************************************************
!> \brief Distribute independent, numbered jobs among MPI ranks and OpenMP threads.
!>        One counter on rank zero holds the number of the next chunk of jobs. Every thread
!>        of every rank increments it atomically to claim a chunk.
! **************************************************************************************************
MODULE mp_work_queue
   USE OMP_LIB,                         ONLY: omp_in_parallel
   USE kinds,                           ONLY: int_8
   USE message_passing,                 ONLY: mp_allocate,&
                                              mp_comm_type,&
                                              mp_deallocate,&
                                              mp_win_type
#include "../base/base_uses.f90"

   IMPLICIT NONE
   PRIVATE

!> \brief Share a queue among local threads. Create, reset and free it collectively
!>        outside parallel regions. Do not copy a live queue.
   TYPE, PUBLIC :: mp_work_queue_type
      PRIVATE
      TYPE(mp_comm_type) :: comm
      TYPE(mp_win_type) :: window
      ! The next chunk: the element of rank zero is used by all ranks.
      INTEGER(int_8), POINTER, CONTIGUOUS :: next_chunk(:) => NULL()
      INTEGER(int_8) :: njobs = 0, chunk_size = 0, nchunks = 0
   CONTAINS
      PROCEDURE, PUBLIC, NON_OVERRIDABLE :: create => work_queue_create
      PROCEDURE, PUBLIC, NON_OVERRIDABLE :: claim => work_queue_claim
      PROCEDURE, PUBLIC, NON_OVERRIDABLE :: reset => work_queue_reset
      PROCEDURE, PUBLIC, NON_OVERRIDABLE :: free => work_queue_free
   END TYPE mp_work_queue_type

CONTAINS

! **************************************************************************************************
!> \brief Set the counter to the first chunk and make it accessible to all ranks.
!> \param queue uninitialized or previously freed queue
!> \param comm communicator, which must remain valid for the lifetime of the queue
!> \param njobs total number of jobs, identical on all ranks
!> \param chunk_size maximum number of jobs per claim, identical on all ranks
! **************************************************************************************************
   SUBROUTINE work_queue_create(queue, comm, njobs, chunk_size)
      CLASS(mp_work_queue_type), INTENT(INOUT)           :: queue
      CLASS(mp_comm_type), INTENT(IN)                    :: comm
      INTEGER(int_8), INTENT(IN)                         :: njobs, chunk_size

      CPASSERT(.NOT. omp_in_parallel())
      CPASSERT(.NOT. ASSOCIATED(queue%next_chunk))
      CPASSERT(njobs >= 0 .AND. chunk_size > 0)

      queue%comm = comm
      queue%njobs = njobs
      queue%chunk_size = chunk_size
      queue%nchunks = njobs/chunk_size
      IF (MOD(njobs, chunk_size) /= 0) queue%nchunks = queue%nchunks + 1

      CALL mp_allocate(queue%next_chunk, 1)
      queue%next_chunk(1) = 0
      IF (comm%num_pe > 1) THEN
         CALL queue%window%create(queue%next_chunk, queue%comm)
         CALL queue%window%lock_all()
      END IF
   END SUBROUTINE work_queue_create

! **************************************************************************************************
!> \brief Claim the zero-based jobs first, ..., last-1. Any thread may call this at any time.
!>        When all jobs are claimed, first = last = njobs is returned.
!> \param queue queue shared by the calling threads
!> \param first first job of the chunk
!> \param last exclusive end of the chunk
! **************************************************************************************************
   SUBROUTINE work_queue_claim(queue, first, last)
      CLASS(mp_work_queue_type), INTENT(INOUT)           :: queue
      INTEGER(int_8), INTENT(OUT)                        :: first, last

      INTEGER(int_8)                                     :: chunk

      IF (queue%comm%num_pe > 1) THEN
         ! Only one thread of a rank calls MPI at a time, because concurrent MPI_Fetch_and_op calls
         ! sometimes hang inside Open MPI 5.0.8 with UCX.
!$OMP CRITICAL(work_queue_claim_chunk)
         CALL queue%window%fetch_add(1_int_8, chunk, rank=0)
!$OMP END CRITICAL(work_queue_claim_chunk)
      ELSE
!$OMP ATOMIC CAPTURE
         chunk = queue%next_chunk(1)
         queue%next_chunk(1) = queue%next_chunk(1) + 1
!$OMP END ATOMIC
      END IF

      first = queue%njobs
      IF (chunk < queue%nchunks) first = chunk*queue%chunk_size
      last = first + MIN(queue%chunk_size, queue%njobs - first)
   END SUBROUTINE work_queue_claim

! **************************************************************************************************
!> \brief Collectively restart the same jobs after all local threads have stopped claiming.
!> \param queue active queue
! **************************************************************************************************
   SUBROUTINE work_queue_reset(queue)
      CLASS(mp_work_queue_type), INTENT(INOUT)           :: queue

      INTEGER(int_8)                                     :: chunk

      CPASSERT(.NOT. omp_in_parallel())
      IF (queue%comm%num_pe > 1) THEN
         ! Wait until no rank claims any more, then rank zero sets the counter to zero.
         CALL queue%comm%sync()
         IF (queue%comm%mepos == 0) THEN
            CALL queue%window%fetch_add(0_int_8, chunk, rank=0)
            CALL queue%window%fetch_add(-chunk, chunk, rank=0)
         END IF
         CALL queue%comm%sync()
      ELSE
         queue%next_chunk(1) = 0
      END IF
   END SUBROUTINE work_queue_reset

! **************************************************************************************************
!> \brief Release the queue collectively after all local threads have stopped claiming jobs.
!> \param queue active queue
! **************************************************************************************************
   SUBROUTINE work_queue_free(queue)
      CLASS(mp_work_queue_type), INTENT(INOUT)           :: queue

      CPASSERT(.NOT. omp_in_parallel())
      IF (queue%comm%num_pe > 1) THEN
         CALL queue%window%unlock_all()
         CALL queue%window%free()
      END IF
      CALL mp_deallocate(queue%next_chunk)
   END SUBROUTINE work_queue_free

END MODULE mp_work_queue
