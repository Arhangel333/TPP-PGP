#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <thrust/extrema.h>
#include <thrust/device_ptr.h>


#define CSC(call)                                                 \
	do                                                            \
	{                                                             \
		cudaError_t res = call;                                   \
		if (res != cudaSuccess)                                   \
		{                                                         \
			fprintf(stderr, "ERROR in %s:%d. Message: %s\n",      \
					__FILE__, __LINE__, cudaGetErrorString(res)); \
			exit(0);                                              \
		}                                                         \
	} while (0)


struct comparator
{
	__host__ __device__ bool operator()(double a, double b) const
	{
		return fabs(a) < fabs(b);
	}
};


__global__ void swap_rows(double *system, int curr_id, int max_id, int n)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	int offset = blockDim.x * gridDim.x;

	for (int j = idx; j < n + 1; j += offset)
	{
		
		double temp = system[curr_id + j * n];
		system[curr_id + j * n] = system[max_id + j * n];
		system[max_id + j * n] = temp;
	}
}


__global__ void subtract_row_from_rows_below(double *system, int curr_id, int n)
{
	int idx = blockIdx.x * blockDim.x + threadIdx.x; 
	int idy = blockIdx.y * blockDim.y + threadIdx.y; 

	int offsetx = blockDim.x * gridDim.x;
	int offsety = blockDim.y * gridDim.y;

	
	for (int i = idx; i < n; i += offsetx)
	{
		if (i > curr_id)
		{
			
			double coefficient = system[i + curr_id * n] / system[curr_id + curr_id * n];
			
			for (int j = idy; j < n + 1; j += offsety)
			{
				if (j > curr_id)
				{
					system[i + j * n] -= system[curr_id + j * n] * coefficient;
				}
			}
		}
	}
}

int main()
{
	int n;
	if (scanf("%d", &n) != 1)
	{
		fprintf(stderr, "ERROR: Failed to read matrix size.\n");
		return 0;
	}

	if (n <= 0 || n > 10000)
	{
		fprintf(stderr, "ERROR: Invalid matrix size n=%d.\n", n);
		return 0;
	}

	
	double *system = (double *)malloc(sizeof(double) * (n + 1) * n);
	if (!system)
	{
		fprintf(stderr, "ERROR: CPU memory allocation failed.\n");
		return 0;
	}

	
	for (int i = 0; i < n; i++)
	{
		for (int j = 0; j < n; j++)
		{
			if (scanf("%lf", &system[i + j * n]) != 1)
			{
				fprintf(stderr, "ERROR: Failed to read matrix element.\n");
				free(system);
				return 0;
			}
		}
	}

	
	for (int j = 0; j < n; j++)
	{
		if (scanf("%lf", &system[n * n + j]) != 1)
		{
			fprintf(stderr, "ERROR: Failed to read vector element.\n");
			free(system);
			return 0;
		}
	}

	double *dev_system;
	CSC(cudaMalloc(&dev_system, sizeof(double) * (n + 1) * n));
	CSC(cudaMemcpy(dev_system, system, sizeof(double) * (n + 1) * n, cudaMemcpyHostToDevice));

	
	
	
	
	
	const int BLOCK_1D = 256;
	const int GRID_1D = 32;

	const int BLOCK_X = 32;
	const int BLOCK_Y = 32;
	const int GRID_X = 32;
	const int GRID_Y = 32;

	dim3 threadsperBlock(BLOCK_1D);
	dim3 numBlocks(GRID_1D);

	dim3 threadsperBlock2D(BLOCK_X, BLOCK_Y);
	dim3 numBlocks2D(GRID_X, GRID_Y);

	comparator compare_by_absolute_value;
	thrust::device_ptr<double> max_id_ptr;
	int max_id;

	
	for (int i = 0; i < n - 1; i++)
	{
		
		thrust::device_ptr<double> system_ptr(dev_system + i * n);
		max_id_ptr = thrust::max_element(system_ptr + i, system_ptr + n, compare_by_absolute_value);
		max_id = max_id_ptr - system_ptr;

		if (i != max_id)
		{
			swap_rows<<<numBlocks, threadsperBlock>>>(dev_system, i, max_id, n);
			CSC(cudaGetLastError());
		}
		
		subtract_row_from_rows_below<<<numBlocks2D, threadsperBlock2D>>>(dev_system, i, n);
		CSC(cudaGetLastError());
	}

	
	CSC(cudaMemcpy(system, dev_system, sizeof(double) * (n + 1) * n, cudaMemcpyDeviceToHost));

	
	double *x = (double *)malloc(sizeof(double) * n);
	if (!x)
	{
		fprintf(stderr, "ERROR: CPU memory allocation failed.\n");
		CSC(cudaFree(dev_system));
		free(system);
		return 0;
	}

	for (int i = n - 1; i >= 0; i--)
	{
		x[i] = system[n * n + i]; 
		for (int j = n - 1; j > i; j--)
		{
			x[i] -= system[i + j * n] * x[j]; 
		}
		x[i] /= system[i + i * n]; 
	}

	
	for (int i = 0; i < n; i++)
	{
		printf("%.10e ", x[i]);
	}
	printf("\n");

	
	CSC(cudaFree(dev_system));
	free(x);
	free(system);

	return 0;
}