#include <stdint.h>   /* must come before mpi.h with the Dev-C++ compiler */
#include <stdio.h>
#include <stdlib.h>
#include <mpi.h>

#define N      20   /* total hourly AQI readings */
#define OFFSET 5    /* calibration offset */

static void printArray(const char *title, const int *arr, int n)
{
    int i;
    printf("%s\n", title);
    for (i = 0; i < n; i++)
        printf("%d ", arr[i]);
    printf("\n\n");
}

int main(int argc, char *argv[])
{
    int rank, size, i, chunk;
    int *local;
    int globalMax = 0, totalCount = 0;
    int localMax = 0, localCount = 0;   /* AQI is never negative */
    int threshold = 0;
    int readings[N] = {  95, 120, 160, 145, 180,  70, 149, 151, 200, 110,
                        132, 175,  88, 146, 190, 101, 155,  60, 143, 168 };
    int calibrated[N];

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    /* Check divisibility before scattering */
    if (N % size != 0) {
        if (rank == 0) {
            printf("Error: N = %d is not divisible by P = %d. Stopping.\n", N, size);
            fflush(stdout);
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
        MPI_Barrier(MPI_COMM_WORLD);   /* others wait here until the abort */
    }

    /* Step 1: Rank 0 sets the safe limit and broadcasts it */
    if (rank == 0) {
        threshold = 150;
        printf("Processes: %d, Total readings: %d, Safe limit: %d\n\n",
               size, N, threshold);
        printArray("Original readings:", readings, N);
    }
    MPI_Bcast(&threshold, 1, MPI_INT, 0, MPI_COMM_WORLD);

    /* Step 2: Scatter the readings equally */
    chunk = N / size;
    local = (int *)malloc(chunk * sizeof(int));
    if (local == NULL)
        MPI_Abort(MPI_COMM_WORLD, 1);

    MPI_Scatter(readings, chunk, MPI_INT, local, chunk, MPI_INT,
                0, MPI_COMM_WORLD);

    /* Step 3: Calibrate, find local maximum, count violations */
    for (i = 0; i < chunk; i++) {
        local[i] += OFFSET;
        if (local[i] > localMax)
            localMax = local[i];
        if (local[i] > threshold)
            localCount++;
    }

    /* Step 4: Gather calibrated chunks at Rank 0 */
    MPI_Gather(local, chunk, MPI_INT, calibrated, chunk, MPI_INT,
               0, MPI_COMM_WORLD);

    /* Step 5: Reduce to overall maximum and total violations */
    MPI_Reduce(&localMax, &globalMax, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
    MPI_Reduce(&localCount, &totalCount, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        printArray("Calibrated readings (+5):", calibrated, N);
        printf("Highest AQI across all regions : %d\n", globalMax);
        printf("Total readings above %d       : %d\n", threshold, totalCount);
    }

    free(local);
    MPI_Finalize();
    return 0;
}
