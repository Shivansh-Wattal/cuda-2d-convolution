
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include "../include/conv_kernels.cuh"

// =============================================================================
// BASELINE IMPLEMENTATION (PROVIDED - DO NOT MODIFY)
// =============================================================================
// This is an intentionally inefficient implementation for comparison purposes.

static __device__ __forceinline__ size_t idx3(int batch_index, int row, int col,
                                               int height, int width) {
    return static_cast<size_t>(batch_index) * height * width +
           static_cast<size_t>(row) * width +
           col;
}

// set the size of constant memory to be allocated on the SM
#define max_kernel 99 
static __constant__ float kernel_const[max_kernel*max_kernel];

__global__ void kernel_conv2d_baseline(const float* __restrict__ input_images,
                                       const float* __restrict__ kernel,
                                       float* __restrict__ output_images,
                                       int batch_size, int height, int width,
                                       int kernel_size) {
    int batch_index = blockIdx.z;

    int row = blockIdx.y * blockDim.y + threadIdx.x;  // Note: threadIdx.x for row
    int col = blockIdx.x * blockDim.x + threadIdx.y;  // Note: threadIdx.y for col

    if (batch_index >= batch_size || row >= height || col >= width) {
        return;
    }

    int radius = (kernel_size - 1) / 2;
    float accumulated_value = 0.0f;

    for (int kernel_row = 0; kernel_row < kernel_size; ++kernel_row) {
        int input_row = row + kernel_row - radius;
        if (input_row < 0 || input_row >= height) continue;

        for (int kernel_col = 0; kernel_col < kernel_size; ++kernel_col) {
            int input_col = col + kernel_col - radius;
            if (input_col < 0 || input_col >= width) continue;

            float input_pixel = input_images[idx3(batch_index, input_row, input_col,
                                                   height, width)];
            float kernel_weight = kernel[kernel_row * kernel_size + kernel_col];
            accumulated_value += input_pixel * kernel_weight;
        }
    }

    output_images[idx3(batch_index, row, col, height, width)] = accumulated_value;
}

void conv2d_baseline(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {
    dim3 threads_per_block(16, 16, 1);
    dim3 blocks_per_grid(
        (width + threads_per_block.x - 1) / threads_per_block.x,
        (height + threads_per_block.y - 1) / threads_per_block.y,
        batch_size
    );

    kernel_conv2d_baseline<<<blocks_per_grid, threads_per_block, 0, stream>>>(
        input, kernel, output, batch_size, height, width, kernel_size
    );
}

// =============================================================================
// VARIANT 1: GLOBAL-MEMORY ACCESS PATTERN (BANDWIDTH EFFICIENCY)
// =============================================================================
// TODO: Restructure the thread/data mapping so that the hardware can merge
//       per-thread loads into fewer, fuller memory transactions.
//
// GOAL:
// - Increase effective global-memory bandwidth by maximizing bytes used per
//   transaction and minimizing transactions per warp.
//
// WHAT TO MEASURE (before & after):
// - L1TEX/L2: average bytes used per sector (aim ~32/32 for 32B sectors).
// - Global load efficiency / requested vs. delivered bytes.
// - DRAM read throughput (GB/s) and “transactions per request” counters.
// - Kernel time and MPix/s.
//
// HINTS (discovery-oriented):
// - Inspect how a warp’s threads (lane 0..31) walk the image in memory.
//   Are neighboring lanes reading neighboring addresses, or are they striding?
// - Revisit your mapping from (threadIdx.x, threadIdx.y) → (row, col).
//   Which dimension in memory is contiguous, and do lanes advance along it?
// - Consider block shapes where each warp spans one logical row of the tile
//   rather than splitting a warp across multiple rows.
// - The order of inner loops matters: move the loop that advances along the
//   contiguous memory dimension into the per-lane direction.
// - When alignment permits, loading wider types (e.g., 16-byte aligned chunks)
//   reduces the number of memory transactions. Handle tails safely.
//
// =============================================================================

__global__ void kernel_conv2d_variant1(const float* __restrict__ input_images,
                                       const float* __restrict__ kernel,
                                       float* __restrict__ output_images,
                                       int batch_size, int height, int width,
                                       int kernel_size) {
    int batch_index = blockIdx.z;
    
    // calculating the target pixel for the thread
    int row = blockIdx.y * blockDim.y + threadIdx.y; // same for a single warp
    int col = blockIdx.x * blockDim.x + threadIdx.x; // increments by 1 for each thread in a warp

    // checking bounds
    if (batch_index >= batch_size || row >= height || col >= width) {
        return;
    }

    // size of the region around a pixel that is required 
    int radius = (kernel_size - 1) / 2;

    float accumulated_value = 0.0f;

    // calculating the result
    // the calculation is done in a row wise manner
    for (int kernel_row = 0; kernel_row < kernel_size; ++kernel_row) {
        int input_row = row + kernel_row - radius;
        if (input_row < 0 || input_row >= height) continue;
        for (int kernel_col = 0; kernel_col < kernel_size; ++kernel_col) {
            int input_col = col + kernel_col - radius;
            if (input_col < 0 || input_col >= width) continue;
            float input_pixel = input_images[idx3(batch_index, input_row, input_col,height, width)];
            float kernel_weight = kernel[kernel_row * kernel_size + kernel_col];
            accumulated_value += input_pixel * kernel_weight;
        }
    }
    // writing the result in output images
    output_images[idx3(batch_index, row, col, height, width)] = accumulated_value;
}


void conv2d_variant1(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {
    // TODO: Configure and launch your kernel
    
    // Your code here

    // thread block dimensions
    dim3 threads_per_block(32, 2, 1);

    // calculating how many thread block needed to cover the images 
    dim3 blocks_per_grid(
        (width + threads_per_block.x - 1) / threads_per_block.x,
        (height + threads_per_block.y - 1) / threads_per_block.y,
        batch_size
    );

    //launching the GPU kernel
    kernel_conv2d_variant1<<<blocks_per_grid, threads_per_block, 0, stream>>>(input, kernel, output, batch_size, height, width, kernel_size);
}

// =============================================================================
// VARIANT 2: ON-CHIP MEMORY (SHARED + CONSTANT)
// =============================================================================
//
// In this task, you will explore the different levels of the GPU memory hierarchy
// and analyze how they impact performance.
//
// Begin by profiling the naive convolution implementation using NVIDIA Nsight Compute.
// Record key metrics such as memory bandwidth utilization, cache hit rates, IPC, and
// other relevant performance indicators.
//
// Next, study the various GPU memory types — both on-chip and off-chip — and discuss
// their access latencies and bandwidths. Explain which of these memories are being
// used by the naive convolution kernel and how.
//
// Then, implement Variant 2 by modifying the kernel to make use of different on-chip
// memory spaces. Specifically, explore the use of shared memory and constant memory
// to improve data reuse and reduce global memory traffic.
//
// After your optimization, re-profile the kernel and report changes in cache
// utilization, bandwidth utilization, and overall performance.
//
// Finally, observe and explain an interesting phenomenon: certain optimizations may
// increase memory bandwidth utilization while decreasing cache hit rates, yet still
// lead to better performance. Provide a detailed reasoning for why this happens,
// relating it to reduced cache dependence, more efficient data reuse, and improved
// throughput across the GPU memory hierarchy.
//
// =============================================================================


__global__ void kernel_conv2d_variant2(const float* __restrict__ input_images,
                                       float* __restrict__ output_images,
                                       int batch_size, int height, int width,
                                       int kernel_size) {
    
    // setting up access to shared and constant memory
    const float* kernel = kernel_const ;
    extern __shared__ float input_image_s[] ;
    
    int batch_index = blockIdx.z;

    // calculating the target pixel for the thread
    int row = blockIdx.y * blockDim.y + threadIdx.y; // same for a single warp
    int col = blockIdx.x * blockDim.x + threadIdx.x; // increments by 1 for each thread in a warp

    // checking bounds
    if (batch_index >= batch_size || row >= height || col >= width) {
        return;
    }

    // size of the region around a pixel that is required 
    int radius = (kernel_size - 1) / 2;

    // calculating the dimensions of the shared memory
    // useful of accessing elements in shared memory
    int width_s = blockDim.x + (2*radius) ;
    int height_s = blockDim.y + (2*radius) ;
    
    float accumulated_value = 0.0f;

    // position of thread within the thread block
    int row_in_s = threadIdx.y;
    int col_in_s = threadIdx.x;

    // calculating the starting index of the tile of input image
    int tile_row_start = blockIdx.y*blockDim.y - radius ;
    int tile_col_start = blockIdx.x*blockDim.x - radius ;

    // moving data to shared memory
    for(int i = row_in_s ; i < height_s ; i += blockDim.y){
        int input_row = tile_row_start + i ;
        for(int j = col_in_s ; j < width_s ; j += blockDim.x){
            int input_col = tile_col_start + j ;
            float val = 0.0f ;
            if (input_row >= 0 && input_row < height && input_col >= 0 && input_col < width){
                val = input_images[idx3(batch_index,input_row,input_col,height,width)];
            }
            //position in the shared memory
            input_image_s[i*width_s + j] = val ;
        }
    }

    // synchronization : we want all the required data to be present in shared memory before we start operating on it
    __syncthreads() ;

    // calculating the result
    // the calculation is done in a row wise manner
    for (int kernel_row = 0; kernel_row < kernel_size; ++kernel_row) {
        for (int kernel_col = 0; kernel_col < kernel_size; ++kernel_col) {
            float input_pixel = input_image_s[(threadIdx.y+kernel_row)*width_s + (threadIdx.x + kernel_col)];
            float kernel_weight = kernel[kernel_row*kernel_size+kernel_col];
            accumulated_value += input_pixel * kernel_weight;
        }
    }

    // writing the result in output images
    output_images[idx3(batch_index, row, col, height, width)] = accumulated_value;
    
}


void conv2d_variant2(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {

    // Your code here

    // thread block dimensions
    const int block_dim_x = 32;
    const int block_dim_y = 8;
    dim3 threads_per_block(block_dim_x, block_dim_y, 1);

    // calculating how many thread block needed to cover the images 
    dim3 blocks_per_grid(
        (width + threads_per_block.x - 1) / threads_per_block.x,
        (height + threads_per_block.y - 1) / threads_per_block.y,
        batch_size
    );

    //calculating required shared memory size
    size_t shared_mem_size = (block_dim_x + kernel_size -1)*(block_dim_y + kernel_size -1)*sizeof(float);

    //copying kernel(convolution) to constant memory
    cudaMemcpyToSymbol(kernel_const , kernel , kernel_size*kernel_size*sizeof(float));

    //launching the GPU kernel
    kernel_conv2d_variant2<<<blocks_per_grid, threads_per_block, shared_mem_size, stream>>>(input, output, batch_size, height, width, kernel_size);

}



// =============================================================================
// VARIANT 3: REGISTER-LEVEL OPTIMIZATION AND DATA LOCALITY
// =============================================================================
//
// In this task, you will investigate the role of the GPU’s register file and
// how exploiting data locality at the thread level can further improve
// performance beyond what shared and global memory optimizations achieve.
//
// Begin by profiling your previous variant and examine metrics related to
// register utilization, instruction-level parallelism (ILP), and arithmetic
// efficiency. Observe how many registers are used per thread and whether
// memory operations still dominate execution time.
//
// Next, study how the GPU register file serves as the fastest storage resource
// available to each thread. Think about ways to reuse data already loaded into
// registers to reduce redundant memory accesses and improve computational
// intensity. Consider whether each thread could perform more useful work by
// computing multiple nearby output elements rather than just one.
//
// Modify the kernel to take advantage of this thread-level reuse and the
// available registers. After your optimization, re-profile and report changes
// in achieved FLOP/s, register utilization, and memory bandwidth usage.
//
// Finally, discuss in your report how locality within the register file and
// the reuse of data across computations can reduce memory pressure and improve
// throughput. Relate your findings to the GPU’s execution model and to the
// balance between register usage, occupancy, and ILP.
//
// =============================================================================


__global__ void kernel_conv2d_variant3(const float* __restrict__ input_images,
                                       float* __restrict__ output_images,
                                       int batch_size, int height, int width,
                                       int kernel_size, int size) {
    
    // setting up access to shared and constant memory
    const float* kernel = kernel_const ;
    extern __shared__ float input_image_s[] ;
    
    int batch_index = blockIdx.z;
    
    // calculating the target pixel for the thread
    int row = blockIdx.y * blockDim.y + threadIdx.y; // same for a single warp
    int col = (blockIdx.x * blockDim.x + threadIdx.x)*size; // increments by 4 for each thread in a warp

    // checking bounds
    if (batch_index >= batch_size || row >= height || col >= width) {
        return;
    }

    // size of the region around a pixel that is required 
    int radius = (kernel_size - 1) / 2;

    // calculating the dimensions of the shared memory
    // useful of accessing elements in shared memory
    // width of shared memory is increased as each thread handles 4 pixels
    int width_s = blockDim.x*size + (2*radius) ;
    int height_s = blockDim.y + (2*radius) ;
    
    float accumulated_value[4] = {0.0f,0.0f,0.0f,0.0f};

    // position of thread within the thread block
    int row_s = threadIdx.y;
    int col_s = threadIdx.x;

    // calculating the starting index of the tile of input image
    int tile_row_start = blockIdx.y*blockDim.y - radius ;
    int tile_col_start = blockIdx.x*blockDim.x*size - radius ;

    // moving data to shared memory
    for(int i = row_s ; i < height_s ; i += blockDim.y){
        int input_row = tile_row_start + i ;
        for(int j = col_s ; j < width_s ; j += blockDim.x){
            int input_col = tile_col_start + j ;
            float val = 0.0f ;
            if (input_row >= 0 && input_row < height && input_col >= 0 && input_col < width){
                val = input_images[idx3(batch_index,input_row,input_col,height,width)];
            }
            // position in shared memory
            input_image_s[i*width_s + j] = val ;
        }
    }

    // synchronization : we want all the required data to be present in shared memory before we start operating on it
    __syncthreads() ;

    // calculating the result
    // the calculation is done in a row wise manner
    // each thread calculates 4 output pixels
    for (int kernel_row = 0; kernel_row < kernel_size; ++kernel_row) {
        for (int kernel_col = 0; kernel_col < kernel_size; ++kernel_col) {
            float input_pixel_1 = input_image_s[(threadIdx.y+kernel_row)*width_s + (threadIdx.x*size + kernel_col)];
            float input_pixel_2 = input_image_s[(threadIdx.y+kernel_row)*width_s + (threadIdx.x*size + kernel_col + 1)];
            float input_pixel_3 = input_image_s[(threadIdx.y+kernel_row)*width_s + (threadIdx.x*size + kernel_col + 2)];
            float input_pixel_4 = input_image_s[(threadIdx.y+kernel_row)*width_s + (threadIdx.x*size + kernel_col + 3)];
            // only one kernel weight needed for the 4 elements
            float kernel_weight = kernel[kernel_row*kernel_size+kernel_col];
            accumulated_value[0] += input_pixel_1 * kernel_weight;
            accumulated_value[1] += input_pixel_2 * kernel_weight;
            accumulated_value[2] += input_pixel_3 * kernel_weight;
            accumulated_value[3] += input_pixel_4 * kernel_weight;
        }
    }

    // writing the result in output images while checking bounds
    if(col < width) output_images[idx3(batch_index, row, col, height, width)] = accumulated_value[0];
    if(col+1 < width) output_images[idx3(batch_index, row, col +1, height, width)] = accumulated_value[1];
    if(col+2 < width) output_images[idx3(batch_index, row, col +2, height, width)] = accumulated_value[2];
    if(col+3 < width) output_images[idx3(batch_index, row, col +3, height, width)] = accumulated_value[3];

}


void conv2d_variant3(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {

    // Your code here

    // #pixels for which output is to be calculated by a single thread
    const int size = 4; //4*1

    //thread block dimensions
    const int block_dim_x = 16;
    const int block_dim_y = 8;
    dim3 threads_per_block(block_dim_x, block_dim_y, 1);

    // calculating how many thread block needed to cover the images 
    // each thread will calculate 4 output pixels
    dim3 blocks_per_grid(
        (width + (threads_per_block.x*size) - 1) / (threads_per_block.x*size),
        (height + threads_per_block.y - 1) / threads_per_block.y,
        batch_size
    );

    //calculating required shared memory size
    //tile size is increased due to multiple output calculation by a single thread
    size_t shared_mem_size = ((block_dim_x*size) + kernel_size -1)*(block_dim_y + kernel_size -1)*sizeof(float);
    
    //copying kernel(convolution) to constant memory
    cudaMemcpyToSymbol(kernel_const , kernel , kernel_size*kernel_size*sizeof(float));

    //launching the GPU kernel
    kernel_conv2d_variant3<<<blocks_per_grid, threads_per_block, shared_mem_size, stream>>>(input, output, batch_size, height, width, kernel_size, size);

}


// =============================================================================
// BONUS: MULTI-STREAM CONCURRENT EXECUTION
// =============================================================================
//
// In this task, use Nsight Systems to understand the end-to-end timeline and
// then improve throughput by overlapping independent work with CUDA streams.
//
// GOAL:
// - Reduce idle gaps on the copy and compute engines by overlapping operations
//   (e.g., host to device transfers with kernel execution) across a large batch.
//
// WHAT TO EXAMINE IN NSIGHT SYSTEMS (BEFORE):
// - Are H2D/D2H copies serialized with kernel launches?
// - Do copy engines (C/E) or SMs sit idle between batches?
// - Where are the longest gaps on the timeline (host prep, copies, kernels)?
//
// WHAT TO MEASURE (before & after):
// - End-to-end time per full batch; GPU utilization (%), copy engine utilization.
// - Degree of overlap visible on the NSYS timeline (copies concurrent with kernels).
// - Any change in kernel performance (avoid starving compute with too many small chunks).
//
// =============================================================================


void conv2d_variant4(const float* input, const float* kernel, float* output,
                     int batch_size, int height, int width, int kernel_size,
                     cudaStream_t stream) {
    // TODO: Configure and launch

    // Your code here
}

// =============================================================================
// BONUS ROUND
// =============================================================================


void conv2d_bonus(const float* input, const float* kernel1, const float* kernel2,
                  float* output, int batch_size, int height, int width,
                  int kernel_size, cudaStream_t stream) {
    // TODO: Implement multi-stream version
    // You can reuse any of your previous kernels

    // Your code here
}