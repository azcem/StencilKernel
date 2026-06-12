#include "kernels.cu"
#include "utils.cpp"

#include <stdio.h>


int main() {
    int N = 256;
    //malloc in and result arrays in cpu
    float* in_c = (float*)malloc(N*N*N*sizeof(float));
    float* out_basic = (float*)malloc(N*N*N*sizeof(float));
    float* out_shared = (float*)malloc(N*N*N*sizeof(float));
    float* out_coarsening = (float*)malloc(N*N*N*sizeof(float));
    float* out_register_tiling = (float*)malloc(N*N*N*sizeof(float));

    //generate input
    generate(in_c, N*N*N);

    //malloc gpu in and out arrays
    float* in_d;
    float* out_d;
    cudaMalloc((void**)&in_d, N*N*N*sizeof(float));
    cudaMalloc((void**)&out_d, N*N*N*sizeof(float));

    //copy cpu input to gpu
    cudaMemcpy(in_d, in_c, N*N*N*sizeof(float), cudaMemcpyHostToDevice);

    //call basic kernel
    dim3 bd(IN_TILE_DIM, IN_TILE_DIM, IN_TILE_DIM);
    dim3 gd(ceil(N/IN_TILE_DIM), ceil(N/IN_TILE_DIM), ceil(N/IN_TILE_DIM));
    stencil_kernel<<<gd, bd>>>(in_d, out_d, N);
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("CUDA Error @basic_kernel: %s\n", cudaGetErrorString(error));
        return 1;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(out_basic, out_d, N*N*N*sizeof(float), cudaMemcpyDeviceToHost);

    //call shared kernel
    stencil_kernel_shared<<<gd, bd>>>(in_d, out_d, N);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("CUDA Error @shared_kernel: %s\n", cudaGetErrorString(error));
        return 1;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(out_shared, out_d, N*N*N*sizeof(float), cudaMemcpyDeviceToHost);


    //call thread coarsening kernel
    dim3 bd_2d(IN_TILE_DIM, IN_TILE_DIM, 1);
    dim3 gd_2d(ceil(N/(float)IN_TILE_DIM), ceil(N/(float)IN_TILE_DIM), ceil(N/(float)IN_TILE_DIM));
    stencil_kernel_thread_coarsening<<<gd_2d, bd_2d>>>(in_d, out_d, N);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("CUDA Error @thread_coarsening: %s\n", cudaGetErrorString(error));
        return 1;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(out_coarsening, out_d, N*N*N*sizeof(float), cudaMemcpyDeviceToHost);


    //call register tiling kernel
    stencil_kernel_thread_coarsening_register_tiling<<<gd_2d, bd_2d>>>(in_d, out_d, N);
    error = cudaGetLastError();
    if (error != cudaSuccess) {
        printf("CUDA Error @thread_coarsening: %s\n", cudaGetErrorString(error));
        return 1;
    }
    cudaDeviceSynchronize();
    cudaMemcpy(out_register_tiling, out_d, N*N*N*sizeof(float), cudaMemcpyDeviceToHost);
    
    //compare basic with shared
    if (!compare(out_basic, out_shared, N*N*N)) {
        printf("mismatch in shared.\n");
    }

    //compare basic with thread coarsening
    if (!compare(out_basic, out_coarsening, N*N*N)) {
        printf("mismatch in coarsening.\n");
    }

    //compare basic with register tiling
    if (!compare(out_basic, out_register_tiling, N*N*N)) {
        printf("mismatch in register tiling.\n");
    }
    //free cpu
    free(in_c);
    free(out_basic);
    free(out_shared);
    free(out_coarsening);
    free(out_register_tiling);

    //free gpu
    cudaFree(in_d);
    cudaFree(out_d);
}