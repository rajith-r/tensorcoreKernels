#include <cuda_runtime.h>
#include <mma.h>
#include <cuda_fp16.h>
using namespace nvcuda;
__global__ void f32_to_f16(const float* input,__half* output,int n){
    int i = blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n){
        output[i] = __float2half(input[i]);
    }
}

__global__ void matmulWMMAShared(const __half* A,const  __half* B, float* C, size_t m, size_t n, size_t k){
    // Fragments (row_major for both A and B; supported on sm_70+ with recent CUDA)
    wmma::fragment<wmma::matrix_a, 16,16,16, __half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16,16,16, __half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16,16,16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);
    int row = blockIdx.y*16;
    int col = blockIdx.x*16;
    //output C's baseptr
    float* c_BasePtr = C+row*n+col;

    extern __shared__ __half smem[];
    // int warp_id = threadIdx.x/32;
    int lane = threadIdx.x%32;
    __half* shared_A = smem;
    __half* shared_B = shared_A+16*16;
    float* sC  = reinterpret_cast<float*>(shared_B + 16*16); 

    #pragma unroll 2
    for(int k0=0;k0<k;k0+=16){


        for(int i=lane;i<16*16;i+=32){
            shared_A[i] = __float2half(0.0f);
            shared_B[i] = __float2half(0.0f);
        }
        __syncwarp();
        //fill shared_A from global memory
        for(int i=lane;i<16*16;i+=32){
            int r = i/16;
            int c = i%16;
            //use row = blockIdx.y*16;
            //col = blockIdx.x*16 to get to the start of right row block and column block of A 
            //then use the local r and c to offset to the right row and column inside that block of A
            int row_A = row+r;
            int col_A = k0+c;
            if(row_A<m && col_A<k){
                shared_A[r*16 + c] = A[row_A*k+col_A];
            }
        }


        for(int i=lane;i<16*16;i+=32){
            int r = i/16;
            int c = i%16;
            int row_B = k0+r;
            int col_B = col+c;
            if(row_B<k && col_B<n){
                shared_B[r*16 + c] = B[row_B*n+col_B];
            }
        }

        __syncwarp();
        //load 16x16 tile of A
        wmma::load_matrix_sync(a_frag, shared_A,16);
         //load 16x16 tile of B
        wmma::load_matrix_sync(b_frag, shared_B,16);
        //perform matmul
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);

    }
    wmma::store_matrix_sync(sC, c_frag, 16, wmma::mem_row_major);
    __syncwarp();

    for (int i = lane; i < 16*16; i += 32) {
    int r = i / 16, c = i % 16;
    int orow = row + r, ocol = col + c;
    if (orow < (int)m && ocol < (int)n) {
        C[orow * (int)n + ocol] = sC[i];
    }
}

}

// Note: input_a, input_b, output_c are all device pointers to float32 arrays
extern "C" void solution(const float* input_a, const float* input_b, float* output_c, size_t m, size_t n, size_t k) {
__half*  a_h = nullptr;
__half*  b_h = nullptr;
cudaMalloc(&a_h,m*k*sizeof(__half));
cudaMalloc(&b_h,k*n*sizeof(__half));
int threads = 256;
int blockA = (m*k+(255))/256;
int blockB = (k*n+(255))/256;

f32_to_f16<<<blockA,threads>>>(input_a,a_h,m*k);
f32_to_f16<<<blockB,threads>>>(input_b,b_h,k*n);

dim3 tpb(32,1);
dim3 bpg((n+15)/16,(m+15)/16);
int smem_size = 16*16*sizeof(__half) + 16*16*sizeof(__half) + 16*16*sizeof(float);
matmulWMMAShared<<<bpg,tpb,smem_size>>>(a_h,b_h,output_c,m,n,k);


}
