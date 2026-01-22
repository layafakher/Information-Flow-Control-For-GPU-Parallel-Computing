#include <cuda_runtime.h>
#include <iostream>
#include <iomanip>
#include <cstdlib>
#include <ctime>
#include <unordered_map>
#include <unordered_set>
#include <random> 
#include <vector>

const int BLOCK_SIZE = 16;              // AES block size in bytes
const int NUM_COLUMNS = 4;              // Number of columns in AES state (4 words)
const int Nr = 10;                      // Number of AES rounds
const int Nk = 4;                       // Number of 32-bit words in the cipher key
const int NUM_BANKS = 32;               // Number of shared memory banks
const int ROUNDKEY_SIZE = (Nr + 1) * Nk;// Total number of round keys (words)
const int NUM_THREADS = 32;             // Number of threads (one per AES block)
const int NUM_INPUTS = 32;              // Number of AES blocks to encrypt

// AES round constants
const unsigned char h_Rcon[10] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36};

// Performs Galois Field multiplication (used for MixColumns in T-tables)
__host__ __device__ unsigned char gfMul(unsigned char a, unsigned char b) {
    unsigned char p = 0;
    for (int i = 0; i < 8; ++i) {
        if (b & 1) p ^= a;
        bool hiBitSet = a & 0x80;
        a <<= 1;
        if (hiBitSet) a ^= 0x1b;
        b >>= 1;
    }
    return p;
}

// Generates the four AES T-tables using the S-box
void generateTtables(unsigned int* T0, unsigned int* T1, unsigned int* T2, unsigned int* T3, const unsigned char* SBOX) {
    for (int i = 0; i < 256; ++i) {
        unsigned char s = SBOX[i];
        // Each T-table represents one of the transformations in MixColumns
        T0[i] = (gfMul(0x02, s) << 24) | (gfMul(0x01, s) << 16) |
                (gfMul(0x01, s) << 8) | gfMul(0x03, s);
        T1[i] = (T0[i] >> 8) | (T0[i] << 24);
        T2[i] = (T0[i] >> 16) | (T0[i] << 16);
        T3[i] = (T0[i] >> 24) | (T0[i] << 8);
    }
}

// Expands a 128-bit AES key into round keys using the S-box
void KeyExpansion(const unsigned char* key, unsigned int* roundKeys, const unsigned char* SBOX) {
    for (int i = 0; i < Nk; ++i) {
        // Combine 4 bytes into a 32-bit word
        roundKeys[i] = ((unsigned int)key[4 * i] << 24) |
                       ((unsigned int)key[4 * i + 1] << 16) |
                       ((unsigned int)key[4 * i + 2] << 8) |
                       key[4 * i + 3];
    }

    for (int i = Nk; i < NUM_COLUMNS * (Nr + 1); ++i) {
        unsigned int temp = roundKeys[i - 1];
        if (i % Nk == 0) {
            // Rotate word and apply S-box
            temp = ((SBOX[(temp >> 16) & 0xFF] << 24) |
                    (SBOX[(temp >> 8) & 0xFF] << 16) |
                    (SBOX[temp & 0xFF] << 8) |
                    SBOX[(temp >> 24) & 0xFF]);
            // XOR with round constant
            temp ^= h_Rcon[i / Nk - 1] << 24;
        }
        roundKeys[i] = roundKeys[i - Nk] ^ temp;
    }
}

// Computes the shared memory bank index (assuming 8-byte bank width)
__device__ int compute_bank_index(int idxM) {
    return (idxM >> 1) % NUM_BANKS;
}

// CUDA kernel: encrypts AES blocks using T-tables and tracks shared memory indices and bank indices
__global__ void AES_Encrypt_Tables(
    const unsigned char* input, unsigned char* output, unsigned int* roundKeys, 
    const unsigned int* T0, const unsigned int* T1, const unsigned int* T2, const unsigned int* T3,
    int* shared_mem_indices, int* bank_indices, unsigned int j) {

    // Shared memory for T-tables (shared_T3 is padded to avoid bank conflicts)
    __shared__ unsigned int shared_T0[256];
    __shared__ unsigned int shared_T1[256];
    __shared__ unsigned int shared_T2[256];
    __shared__ unsigned int shared_T3[256][32];  // stride = 32 for conflict-free access

    int tid = threadIdx.x;            // Each thread handles one AES block
    int input_idx = tid * 16;         // Input block offset
    int output_idx = tid * 16;        // Output block offset

    // Load T-tables from global to shared memory
    for (int i = 0; i < 256; ++i) {
        shared_T0[i] = T0[i];
        shared_T1[i] = T1[i];
        shared_T2[i] = T2[i];
        shared_T3[i][tid] = T3[i];  // Each thread loads its own column
    }

    __syncthreads();  // Ensure all tables are loaded before proceeding

    if (tid < 32) {
        unsigned int state[4];

        // Load input block and apply initial AddRoundKey
        for (int i = 0; i < 4; i++) {
            state[i] = ((unsigned int)input[input_idx + i * 4] << 24) |
                       ((unsigned int)input[input_idx + i * 4 + 1] << 16) |
                       ((unsigned int)input[input_idx + i * 4 + 2] << 8) |
                        (unsigned int)input[input_idx + i * 4 + 3];
            state[i] ^= roundKeys[i];
        }

        // Perform Nr-1 rounds of AES
        for (int round = 1; round < Nr; ++round) {
            unsigned int temp[4];
            for (int i = 0; i < 4; i++) {
                // Use T-tables to transform the state
                temp[i] = shared_T0[(state[i % 4] & 0xFF)] ^
                          shared_T1[(state[(i + 1) % 4] & 0xFF)] ^
                          shared_T2[(state[(i + 2) % 4] & 0xFF)] ^
                          shared_T3[(state[(i + 3) % 4] & 0xFF)][tid] ^
                          roundKeys[round * 4 + i];
            }
            for (int i = 0; i < 4; i++) state[i] = temp[i];
        }

        // Final round (no MixColumns)
        for (int i = 0; i < 4; i++) {
            state[i] = (shared_T0[(state[i % 4] & 0xFF)] & 0xFF000000) ^
                       (shared_T1[(state[(i + 1) % 4] & 0xFF)] & 0x00FF0000) ^
                       (shared_T2[(state[(i + 2) % 4] & 0xFF)] & 0x0000FF00) ^
                       (shared_T3[(state[(i + 3) % 4] & 0xFF)][tid] & 0x000000FF) ^
                       roundKeys[Nr * 4 + i];
        }

        // Store encrypted block to output
        for (int i = 0; i < 4; i++) {
            output[output_idx + i * 4] = (state[i] >> 24) & 0xFF;
            output[output_idx + i * 4 + 1] = (state[i] >> 16) & 0xFF;
            output[output_idx + i * 4 + 2] = (state[i] >> 8) & 0xFF;
            output[output_idx + i * 4 + 3] = state[i] & 0xFF;
        }

        // Compute memory access index for T3 and corresponding bank
        int row = (state[3] >> 24) & 0xFF;
        int idxM = row * 32 + tid;                // Padded index
        int bank_idx = compute_bank_index(idxM);  // Shared memory bank

        shared_mem_indices[tid] = idxM;           // Log memory index
        bank_indices[tid] = bank_idx;             // Log bank index
    }
}

int main() {
    for(int j=0; j < 256 ;j++){
        const unsigned char SBOX[256] = {
            0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
            0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
            0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
            0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
            0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
            0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
            0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
            0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
            0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
            0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
            0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
            0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
            0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
            0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
            0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
            0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16
        };
    
        unsigned char h_key[16] = {0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x65, 0x88, 0x09, 0xcf, 0x4f, 0x3c};



        unsigned char* h_inputs;
        unsigned char* h_outputs;
        cudaHostAlloc(&h_inputs, NUM_INPUTS * BLOCK_SIZE, cudaHostAllocDefault);
        cudaHostAlloc(&h_outputs, NUM_INPUTS * BLOCK_SIZE, cudaHostAllocDefault);
    
        unsigned int h_T0[256], h_T1[256], h_T2[256], h_T3[256];
        unsigned int h_roundKeys[ROUNDKEY_SIZE];
        int h_shared_mem_indices[NUM_THREADS];
        int h_bank_indices[NUM_THREADS];
    
        
        generateTtables(h_T0, h_T1, h_T2, h_T3, SBOX);

        KeyExpansion(h_key, h_roundKeys, SBOX);


        // ((unsigned char*)h_roundKeys)[175] = (unsigned char) j; 
        unsigned char initializer[NUM_INPUTS * BLOCK_SIZE] = {
            0xf2, 0xf9, 0xcf, 0x3c, 0x16, 0x59, 0x90, 0x99, 0x62, 0x8c, 0xf1, 0xca, 0x12, 0xf1, 0xa3, 0x4c,
            0xfd, 0x11, 0xde, 0x0a, 0xbd, 0x30, 0xa6, 0x86, 0x10, 0x22, 0x4d, 0x59, 0x7a, 0x60, 0x39, 0xe2,
            0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
            0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
            0x09, 0xcc, 0x0a, 0x66, 0xfb, 0x7f, 0xa0, 0xe4, 0x10, 0xd1, 0x2a, 0xeb, 0x2c, 0x2a, 0x45, 0x5b,
            0xfd, 0x99, 0xac, 0x6a, 0x23, 0x40, 0xa6, 0xef, 0x95, 0x54, 0x75, 0xa7, 0x40, 0x17, 0x1d, 0x19,
            0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7a,
            0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4a, 0xa6, 0x46, 0x19,
            0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4c, 0xa6, 0x46, 0x19,
            0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7b,
            0xef, 0xa0, 0xf9, 0x5c, 0xde, 0x8d, 0x51, 0x40, 0xb0, 0xda, 0x60, 0x74, 0x34, 0x2b, 0x01, 0xf4,
            0x7d, 0x61, 0x82, 0x68, 0xc7, 0xa4, 0x8f, 0xf8, 0x33, 0x50, 0xfc, 0x9c, 0xc1, 0x72, 0x70, 0xf1,
            0xd4, 0x94, 0x41, 0x1f, 0xc2, 0x56, 0x8a, 0xbb, 0xa4, 0xcc, 0x18, 0x95, 0xec, 0xac, 0x91, 0x28,
            0x9b, 0x44, 0x18, 0xe2, 0xa7, 0x1d, 0xde, 0xdc, 0x0a, 0x39, 0xf3, 0xa2, 0xed, 0x35, 0x53, 0xcc,
            0xbb, 0xbe, 0x23, 0x56, 0x8b, 0xb4, 0x4a, 0xef, 0xad, 0xc1, 0x0c, 0x45, 0x3b, 0xa8, 0xe5, 0x50,
            0x59, 0x8c, 0xc3, 0x5c, 0xc6, 0x16, 0xec, 0xc6, 0x13, 0xcf, 0x22, 0x42, 0x8c, 0xe1, 0xb6, 0x66,
            0xf2, 0xf9, 0xcf, 0x3c, 0x16, 0x59, 0x90, 0x99, 0x62, 0x8c, 0xf1, 0xca, 0x12, 0xf1, 0xa3, 0x4c,
            0xfd, 0x11, 0xde, 0x0a, 0xbd, 0x30, 0xa6, 0x86, 0x10, 0x22, 0x4d, 0x59, 0x7a, 0x60, 0x39, 0xe2,
            0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
            0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
            0x09, 0xcc, 0x0a, 0x66, 0xfb, 0x7f, 0xa0, 0xe4, 0x10, 0xd1, 0x2a, 0xeb, 0x2c, 0x2a, 0x45, 0x5b,
            0xfd, 0x99, 0xac, 0x6a, 0x23, 0x40, 0xa6, 0xef, 0x95, 0x54, 0x75, 0xa7, 0x40, 0x17, 0x1d, 0x19,
            0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7a,
            0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4a, 0xa6, 0x46, 0x19,
            0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4c, 0xa6, 0x46, 0x19,
            0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7b,
            0xef, 0xa0, 0xf9, 0x5c, 0xde, 0x8d, 0x51, 0x40, 0xb0, 0xda, 0x60, 0x74, 0x34, 0x2b, 0x01, 0xf4,
            0x7d, 0x61, 0x82, 0x68, 0xc7, 0xa4, 0x8f, 0xf8, 0x33, 0x50, 0xfc, 0x9c, 0xc1, 0x72, 0x70, 0xf1,
            0xd4, 0x94, 0x41, 0x1f, 0xc2, 0x56, 0x8a, 0xbb, 0xa4, 0xcc, 0x18, 0x95, 0xec, 0xac, 0x91, 0x28,
            0x9b, 0x44, 0x18, 0xe2, 0xa7, 0x1d, 0xde, 0xdc, 0x0a, 0x39, 0xf3, 0xa2, 0xed, 0x35, 0x53, 0xcc,
            0xbb, 0xbe, 0x23, 0x56, 0x8b, 0xb4, 0x4a, 0xef, 0xad, 0xc1, 0x0c, 0x45, 0x3b, 0xa8, 0xe5, 0x50,
            0x59, 0x8c, 0xc3, 0x5c, 0xc6, 0x16, 0xec, 0xc6, 0x13, 0xcf, 0x22, 0x42, 0x8c, 0xe1, 0xb6, 0x66
        };

        memcpy(h_inputs, initializer, NUM_INPUTS * BLOCK_SIZE);
        unsigned char *d_inputs, *d_outputs;
        unsigned int *d_roundKeys, *d_T0, *d_T1, *d_T2, *d_T3;
        int *d_shared_mem_indices, *d_bank_indices;
    
        cudaMalloc(&d_inputs, NUM_INPUTS * BLOCK_SIZE);
        cudaMalloc(&d_outputs, NUM_INPUTS * BLOCK_SIZE);
        cudaMalloc(&d_roundKeys, ROUNDKEY_SIZE * sizeof(unsigned int));
        cudaMalloc(&d_T0, 256 * sizeof(unsigned int));
        cudaMalloc(&d_T1, 256 * sizeof(unsigned int));
        cudaMalloc(&d_T2, 256 * sizeof(unsigned int));
        cudaMalloc(&d_T3, 256 * sizeof(unsigned int));
        cudaMalloc(&d_shared_mem_indices, NUM_THREADS * sizeof(int));
        cudaMalloc(&d_bank_indices, NUM_THREADS * sizeof(int));
    
        
        cudaMemcpy(d_inputs, h_inputs, NUM_INPUTS * BLOCK_SIZE, cudaMemcpyHostToDevice);
        cudaMemcpy(d_roundKeys, h_roundKeys, ROUNDKEY_SIZE * sizeof(unsigned int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_T0, h_T0, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_T1, h_T1, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_T2, h_T2, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
        cudaMemcpy(d_T3, h_T3, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
        // ((unsigned char*)d_roundKeys)[175] = (unsigned char) j;  
        // std::cout<< d_roundKeys[43]<< std::endl;
        
        AES_Encrypt_Tables<<<1, 32>>>(d_inputs, d_outputs, d_roundKeys, d_T0, d_T1, d_T2, d_T3, d_shared_mem_indices, d_bank_indices,j);
    
        
        cudaMemcpy(h_outputs, d_outputs, NUM_INPUTS * BLOCK_SIZE, cudaMemcpyDeviceToHost);
        cudaMemcpy(h_shared_mem_indices, d_shared_mem_indices, NUM_THREADS * sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_bank_indices, d_bank_indices, NUM_THREADS * sizeof(int), cudaMemcpyDeviceToHost);
    
        std::unordered_map<int, int> bank_index_count;
        std::unordered_set<int> repeated_indices;
        int max_repeated_count = 0;
    
        for (int i = 0; i < NUM_INPUTS * NUM_THREADS; i++) {
            bank_index_count[h_bank_indices[i]]++;
            max_repeated_count = std::max(max_repeated_count, bank_index_count[h_bank_indices[i]]);
        }
    
        for (const auto& pair : bank_index_count) {
            if (pair.second > 1) {
                repeated_indices.insert(pair.first);
            }
        }
        
        std::cout << "\nTotal unique repeated bank indices: " << repeated_indices.size() << std::endl;
        std::cout << "Maximum number of occurrences for a single bank index: " << max_repeated_count << std::endl;
    
        // Free memory
        cudaFree(d_inputs);
        cudaFree(d_outputs);
        cudaFree(d_roundKeys);
        cudaFree(d_T0);
        cudaFree(d_T1);
        cudaFree(d_T2);
        cudaFree(d_T3);
        cudaFree(d_shared_mem_indices);
        cudaFree(d_bank_indices);
        cudaFreeHost(h_inputs);
        cudaFreeHost(h_outputs);
    }
    return 0;
}









/*
Constant memory for T-tables
// */

// #include <cuda_runtime.h>
// #include <iostream>
// #include <iomanip>
// #include <cstdlib>
// #include <ctime>
// #include <unordered_map>
// #include <unordered_set>
// #include <random> 
// #include <vector>
// #include <unordered_map>
// #include <unordered_set>
// // #include "matplotlibcpp.h"

// const int BLOCK_SIZE = 16;
// // const int NUM_THREADS = 4;
// const int NUM_COLUMNS = 4;
// const int Nr = 10;
// const int Nk = 4;
// const int NUM_BANKS= 32;
// const int ROUNDKEY_SIZE = (Nr + 1) * Nk;
// // const int NUM_INPUTS = 32;
// const int NUM_THREADS = 32;  // Warp size
// const int NUM_INPUTS = 32;   // Number of AES inputs
// __constant__ unsigned int d_T0[256];
// __constant__ unsigned int d_T1[256];
// __constant__ unsigned int d_T2[256];
// __constant__ unsigned int d_T3[256];


// const unsigned char h_Rcon[10] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36};

// __host__ __device__ unsigned char gfMul(unsigned char a, unsigned char b) {
//     unsigned char p = 0;
//     for (int i = 0; i < 8; ++i) {
//         if (b & 1) p ^= a;
//         bool hiBitSet = a & 0x80;
//         a <<= 1;
//         if (hiBitSet) a ^= 0x1b;
//         b >>= 1;
//     }
//     return p;
// }
// void generateTtables(unsigned int* T0, unsigned int* T1, unsigned int* T2, unsigned int* T3, const unsigned char* SBOX) {
//     for (int i = 0; i < 256; ++i) {
//         unsigned char s = SBOX[i];
//         T0[i] = (gfMul(0x02, s) << 24) | (gfMul(0x01, s) << 16) |
//                 (gfMul(0x01, s) << 8) | gfMul(0x03, s);
//         T1[i] = (T0[i] >> 8) | (T0[i] << 24);
//         T2[i] = (T0[i] >> 16) | (T0[i] << 16);
//         T3[i] = (T0[i] >> 24) | (T0[i] << 8);
//     }
// }
// void KeyExpansion(const unsigned char* key, unsigned int* roundKeys, const unsigned char* SBOX) {
//     for (int i = 0; i < Nk; ++i) {
//         roundKeys[i] = ((unsigned int)key[4 * i] << 24) |
//                        ((unsigned int)key[4 * i + 1] << 16) |
//                        ((unsigned int)key[4 * i + 2] << 8) |
//                        key[4 * i + 3];
//     }

//     for (int i = Nk; i < NUM_COLUMNS * (Nr + 1); ++i) {
//         unsigned int temp = roundKeys[i - 1];
//         if (i % Nk == 0) {
//             temp = ((SBOX[(temp >> 16) & 0xFF] << 24) |
//                     (SBOX[(temp >> 8) & 0xFF] << 16) |
//                     (SBOX[temp & 0xFF] << 8) |
//                     SBOX[(temp >> 24) & 0xFF]);
//             temp ^= h_Rcon[i / Nk - 1] << 24;
//         }
//         roundKeys[i] = roundKeys[i - Nk] ^ temp;
//     }
// }

// __device__ int compute_bank_index(int idxM) {
//     return (idxM >> 1) % NUM_BANKS; // Example: Assume 32 banks in shared memory
// }


// __global__ void AES_Encrypt_Tables(
//     const unsigned char* input, unsigned char* output, unsigned int* roundKeys, 
//     const unsigned int* T0, const unsigned int* T1, const unsigned int* T2, const unsigned int* T3,
//     int* shared_mem_indices, int* bank_indices, unsigned int j) {

//     int tid = threadIdx.x;  //each thread processes one AES input block
//     int input_idx = tid * 16;  //Offset for each input block
//     int output_idx = tid * 16;
    
    
//     // ((unsigned char*)roundKeys)[175] = (unsigned char) j;  
//     // std::cout<< roundKeys[43];
    
//     // for (int i = tid; i < 256; i += blockDim.x) {
//     //     shared_T0[i] = T0[i];
//     //     shared_T1[i] = T1[i];
//     //     shared_T2[i] = T2[i];
//     //     shared_T3[i] = T3[i];
//     // }
//     // __syncthreads();

//     if (tid < 32) {  // Only 32 threads process 32 AES blocks
//         unsigned int state[4];

        
//         for (int i = 0; i < 4; i++) {
//             state[i] = ((unsigned int)input[input_idx + i * 4] << 24) |
//                        ((unsigned int)input[input_idx + i * 4 + 1] << 16) |
//                        ((unsigned int)input[input_idx + i * 4 + 2] << 8) |
//                         (unsigned int)input[input_idx + i * 4 + 3];
//             state[i] ^= roundKeys[i]; // initial AddRoundKey step
//         }

        
//         for (int round = 1; round < Nr; ++round) {
//             unsigned int temp[4];

//             for (int i = 0; i < 4; i++) {
//                 temp[i] = d_T0[(state[i] >> 24) & 0xFF] ^
//                 d_T1[(state[(i + 1) % 4] >> 16) & 0xFF] ^
//                 d_T2[(state[(i + 2) % 4] >> 8) & 0xFF] ^
//                 d_T3[state[(i + 3) % 4] & 0xFF] ^
//                 roundKeys[round * 4 + i];
//             }
            
//             for (int i = 0; i < 4; i++) {
//                 state[i] = temp[i];
//             }
//         }

        
//         // final round (without MixColumns)
//         for (int i = 0; i < 4; i++) {
//             state[i] = ((d_T0[(state[i] >> 24) & 0xFF] & 0xFF000000) ^
//                         (d_T1[(state[(i + 1) % 4] >> 16) & 0xFF] & 0x00FF0000) ^
//                         (d_T2[(state[(i + 2) % 4] >> 8) & 0xFF] & 0x0000FF00) ^
//                         (d_T3[state[(i + 3) % 4] & 0xFF] & 0x000000FF) ^
//                         roundKeys[Nr * 4 + i]);
//         }

//         for (int i = 0; i < 4; i++) {
//             output[output_idx + i * 4] = (state[i] >> 24) & 0xFF;
//             output[output_idx + i * 4 + 1] = (state[i] >> 16) & 0xFF;
//             output[output_idx + i * 4 + 2] = (state[i] >> 8) & 0xFF;
//             output[output_idx + i * 4 + 3] = state[i] & 0xFF;
//         }
//         int idxM = (state[3] >> 24) & 0xFF;
//         int bank_idx = compute_bank_index(idxM);
//         shared_mem_indices[tid] = idxM;
//         bank_indices[tid] = bank_idx;
//     }
// }

// int main() {
//     for(int j=0; j < 256 ;j++){
//         const unsigned char SBOX[256] = {
//             0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
//             0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
//             0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
//             0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
//             0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
//             0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
//             0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
//             0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
//             0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
//             0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
//             0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
//             0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
//             0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
//             0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
//             0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
//             0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16
//         };
    
//         unsigned char h_key[16] = {0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x65, 0x88, 0x09, 0xcf, 0x4f, 0x3c};
        
//         // unsigned char h_key[16];

//         // std::random_device rd;  
//         // std::mt19937 gen(rd()); 
//         // std::uniform_int_distribution<> distrib(0, 255);

//         // for (int i = 0; i < BLOCK_SIZE; ++i) {
//         //     h_key[i] = distrib(gen);  
//         // }



        
//         // std::cout << (unsigned int)h_key[0];
//         // unsigned char h_inputs[NUM_INPUTS * BLOCK_SIZE];

//         unsigned char* h_inputs;
//         unsigned char* h_outputs;
//         cudaHostAlloc(&h_inputs, NUM_INPUTS * BLOCK_SIZE, cudaHostAllocDefault);
//         cudaHostAlloc(&h_outputs, NUM_INPUTS * BLOCK_SIZE, cudaHostAllocDefault);
//         // unsigned char h_outputs[NUM_INPUTS * BLOCK_SIZE];
    
//         unsigned int h_T0[256], h_T1[256], h_T2[256], h_T3[256];
//         unsigned int h_roundKeys[ROUNDKEY_SIZE];
//         int h_shared_mem_indices[NUM_THREADS];
//         int h_bank_indices[NUM_THREADS];
    
        
//         generateTtables(h_T0, h_T1, h_T2, h_T3, SBOX);
//         KeyExpansion(h_key, h_roundKeys, SBOX);


//         // ((unsigned char*)h_roundKeys)[175] = (unsigned char) j; 
//         // ((unsigned char*)&h_roundKeys[43])[0] = (unsigned char) j;
//         // ((unsigned char*)&h_roundKeys[43])[1] = (unsigned char) j;
//         // ((unsigned char*)&h_roundKeys[43])[2] = (unsigned char) j;
//         // ((unsigned char*)&h_roundKeys[43])[3] = (unsigned char) j;

//         // ((unsigned char*)h_roundKeys)[0] = (unsigned char)j;

 
//         // std::cout << "h_roundKeys[43]: 0x" << std::hex << (uint32_t)h_roundKeys[43] << std::endl;
//         // unsigned char* roundKeysBytes = (unsigned char*)h_roundKeys;
//         // std::cout << "Bytes of h_roundKeys[43]: ";
//         // for (int i = 0; i < 4; i++) {
//         //     std::cout << "0x" << std::hex << (int)roundKeysBytes[172 + i] << " ";
//         // }
//         // std::cout << std::endl;

//         // std::cout<< (unsigned int)h_roundKeys[43]<< std::endl;


//         // Generate random AES input blocks
//         // std::srand(std::time(nullptr));
//         // for (int i = 0; i < NUM_INPUTS * BLOCK_SIZE; ++i) {
//         //     h_inputs[i] = std::rand() % 256;
//         // }
//         unsigned char initializer[NUM_INPUTS * BLOCK_SIZE] = {
//             0xf2, 0xf9, 0xcf, 0x3c, 0x16, 0x59, 0x90, 0x99, 0x62, 0x8c, 0xf1, 0xca, 0x12, 0xf1, 0xa3, 0x4c,
//             0xfd, 0x11, 0xde, 0x0a, 0xbd, 0x30, 0xa6, 0x86, 0x10, 0x22, 0x4d, 0x59, 0x7a, 0x60, 0x39, 0xe2,
//             0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
//             0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
//             0x09, 0xcc, 0x0a, 0x66, 0xfb, 0x7f, 0xa0, 0xe4, 0x10, 0xd1, 0x2a, 0xeb, 0x2c, 0x2a, 0x45, 0x5b,
//             0xfd, 0x99, 0xac, 0x6a, 0x23, 0x40, 0xa6, 0xef, 0x95, 0x54, 0x75, 0xa7, 0x40, 0x17, 0x1d, 0x19,
//             0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7a,
//             0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4a, 0xa6, 0x46, 0x19,
//             0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4c, 0xa6, 0x46, 0x19,
//             0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7b,
//             0xef, 0xa0, 0xf9, 0x5c, 0xde, 0x8d, 0x51, 0x40, 0xb0, 0xda, 0x60, 0x74, 0x34, 0x2b, 0x01, 0xf4,
//             0x7d, 0x61, 0x82, 0x68, 0xc7, 0xa4, 0x8f, 0xf8, 0x33, 0x50, 0xfc, 0x9c, 0xc1, 0x72, 0x70, 0xf1,
//             0xd4, 0x94, 0x41, 0x1f, 0xc2, 0x56, 0x8a, 0xbb, 0xa4, 0xcc, 0x18, 0x95, 0xec, 0xac, 0x91, 0x28,
//             0x9b, 0x44, 0x18, 0xe2, 0xa7, 0x1d, 0xde, 0xdc, 0x0a, 0x39, 0xf3, 0xa2, 0xed, 0x35, 0x53, 0xcc,
//             0xbb, 0xbe, 0x23, 0x56, 0x8b, 0xb4, 0x4a, 0xef, 0xad, 0xc1, 0x0c, 0x45, 0x3b, 0xa8, 0xe5, 0x50,
//             0x59, 0x8c, 0xc3, 0x5c, 0xc6, 0x16, 0xec, 0xc6, 0x13, 0xcf, 0x22, 0x42, 0x8c, 0xe1, 0xb6, 0x66,
//             0xf2, 0xf9, 0xcf, 0x3c, 0x16, 0x59, 0x90, 0x99, 0x62, 0x8c, 0xf1, 0xca, 0x12, 0xf1, 0xa3, 0x4c,
//             0xfd, 0x11, 0xde, 0x0a, 0xbd, 0x30, 0xa6, 0x86, 0x10, 0x22, 0x4d, 0x59, 0x7a, 0x60, 0x39, 0xe2,
//             0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
//             0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
//             0x09, 0xcc, 0x0a, 0x66, 0xfb, 0x7f, 0xa0, 0xe4, 0x10, 0xd1, 0x2a, 0xeb, 0x2c, 0x2a, 0x45, 0x5b,
//             0xfd, 0x99, 0xac, 0x6a, 0x23, 0x40, 0xa6, 0xef, 0x95, 0x54, 0x75, 0xa7, 0x40, 0x17, 0x1d, 0x19,
//             0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7a,
//             0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4a, 0xa6, 0x46, 0x19,
//             0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4c, 0xa6, 0x46, 0x19,
//             0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7b,
//             0xef, 0xa0, 0xf9, 0x5c, 0xde, 0x8d, 0x51, 0x40, 0xb0, 0xda, 0x60, 0x74, 0x34, 0x2b, 0x01, 0xf4,
//             0x7d, 0x61, 0x82, 0x68, 0xc7, 0xa4, 0x8f, 0xf8, 0x33, 0x50, 0xfc, 0x9c, 0xc1, 0x72, 0x70, 0xf1,
//             0xd4, 0x94, 0x41, 0x1f, 0xc2, 0x56, 0x8a, 0xbb, 0xa4, 0xcc, 0x18, 0x95, 0xec, 0xac, 0x91, 0x28,
//             0x9b, 0x44, 0x18, 0xe2, 0xa7, 0x1d, 0xde, 0xdc, 0x0a, 0x39, 0xf3, 0xa2, 0xed, 0x35, 0x53, 0xcc,
//             0xbb, 0xbe, 0x23, 0x56, 0x8b, 0xb4, 0x4a, 0xef, 0xad, 0xc1, 0x0c, 0x45, 0x3b, 0xa8, 0xe5, 0x50,
//             0x59, 0x8c, 0xc3, 0x5c, 0xc6, 0x16, 0xec, 0xc6, 0x13, 0xcf, 0x22, 0x42, 0x8c, 0xe1, 0xb6, 0x66
//         };


//         memcpy(h_inputs, initializer, NUM_INPUTS * BLOCK_SIZE);

        
//         unsigned char *d_inputs, *d_outputs;
//         unsigned int *d_roundKeys, *d_T0, *d_T1, *d_T2, *d_T3;
//         int *d_shared_mem_indices, *d_bank_indices;
    
//         cudaMalloc(&d_inputs, NUM_INPUTS * BLOCK_SIZE);
//         cudaMalloc(&d_outputs, NUM_INPUTS * BLOCK_SIZE);
//         cudaMalloc(&d_roundKeys, ROUNDKEY_SIZE * sizeof(unsigned int));
//         cudaMalloc(&d_T0, 256 * sizeof(unsigned int));
//         cudaMalloc(&d_T1, 256 * sizeof(unsigned int));
//         cudaMalloc(&d_T2, 256 * sizeof(unsigned int));
//         cudaMalloc(&d_T3, 256 * sizeof(unsigned int));
//         cudaMalloc(&d_shared_mem_indices, NUM_THREADS * sizeof(int));
//         cudaMalloc(&d_bank_indices, NUM_THREADS * sizeof(int));
    
        
//         cudaMemcpy(d_inputs, h_inputs, NUM_INPUTS * BLOCK_SIZE, cudaMemcpyHostToDevice);
//         cudaMemcpy(d_roundKeys, h_roundKeys, ROUNDKEY_SIZE * sizeof(unsigned int), cudaMemcpyHostToDevice);
//         // cudaMemcpy(d_T0, h_T0, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
//         // cudaMemcpy(d_T1, h_T1, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
//         // cudaMemcpy(d_T2, h_T2, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
//         // cudaMemcpy(d_T3, h_T3, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
//         // ((unsigned char*)d_roundKeys)[175] = (unsigned char) j;  
//         // std::cout<< d_roundKeys[43]<< std::endl;

//         cudaMemcpyToSymbol(d_T0, h_T0, 256 * sizeof(unsigned int));
//         cudaMemcpyToSymbol(d_T1, h_T1, 256 * sizeof(unsigned int));
//         cudaMemcpyToSymbol(d_T2, h_T2, 256 * sizeof(unsigned int));
//         cudaMemcpyToSymbol(d_T3, h_T3, 256 * sizeof(unsigned int));
        
//         AES_Encrypt_Tables<<<1, 32>>>(d_inputs, d_outputs, d_roundKeys, d_T0, d_T1, d_T2, d_T3, d_shared_mem_indices, d_bank_indices,j);
    
        
//         cudaMemcpy(h_outputs, d_outputs, NUM_INPUTS * BLOCK_SIZE, cudaMemcpyDeviceToHost);
//         cudaMemcpy(h_shared_mem_indices, d_shared_mem_indices, NUM_THREADS * sizeof(int), cudaMemcpyDeviceToHost);
//         cudaMemcpy(h_bank_indices, d_bank_indices, NUM_THREADS * sizeof(int), cudaMemcpyDeviceToHost);
    
        
//         // std::cout << "\nRandomly Generated Inputs:\n";
//         // for (int i = 0; i < NUM_INPUTS; i++) {
//         //     std::cout << "Input " << i + 1 << ": ";
//         //     for (int j = 0; j < BLOCK_SIZE; j++) {
//         //         std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)h_inputs[i * BLOCK_SIZE + j] << " ";
//         //     }
//         //     std::cout << std::endl;
//         // }
    
        
//         // std::cout << "\nEncrypted Outputs:\n";
//         // for (int i = 0; i < NUM_INPUTS; i++) {
//         //     std::cout << "Output " << i + 1 << ": ";
//         //     for (int j = 0; j < BLOCK_SIZE; j++) {
//         //         std::cout << std::hex << std::setw(2) << std::setfill('0') << (int)h_outputs[i * BLOCK_SIZE + j] << " ";
//         //     }
//         //     std::cout << std::endl;
//         // }
    
        
//         // std::cout << "\nThread | Shared Memory Index | Bank Index\n";
//         // std::cout << "----------------------------------------\n";
//         // for (int i = 0; i < NUM_THREADS; i++) {
//         //     std::cout << "  " << std::setw(2) << i + 1 << "    |          " << std::setw(2) << std::dec << h_shared_mem_indices[i]
//         //               << "          |     " << std::setw(2) << h_bank_indices[i] << std::endl;
//         // }
    
//         std::unordered_map<int, int> bank_index_count;
//         std::unordered_set<int> repeated_indices;
//         int max_repeated_count = 0;
    
//         for (int i = 0; i < NUM_INPUTS * NUM_THREADS; i++) {
//             bank_index_count[h_bank_indices[i]]++;
//             max_repeated_count = std::max(max_repeated_count, bank_index_count[h_bank_indices[i]]);
//         }
    
//         for (const auto& pair : bank_index_count) {
//             if (pair.second > 1) {
//                 repeated_indices.insert(pair.first);
//             }
//         }
        
//         std::cout << "\nTotal unique repeated bank indices: " << repeated_indices.size() << std::endl;
//         std::cout << "Maximum number of occurrences for a single bank index: " << max_repeated_count << std::endl;
    
//         // Free memory
//         cudaFree(d_inputs);
//         cudaFree(d_outputs);
//         cudaFree(d_roundKeys);
//         cudaFree(d_T0);
//         cudaFree(d_T1);
//         cudaFree(d_T2);
//         cudaFree(d_T3);
//         cudaFree(d_shared_mem_indices);
//         cudaFree(d_bank_indices);
//         cudaFreeHost(h_inputs);
//         cudaFreeHost(h_outputs);
    
//     }
//     return 0;
// }










/*

Hybrid CPU-GPU Partitioning

*/

// #include <cuda_runtime.h>
// #include <iostream>
// #include <iomanip>
// #include <cstdlib>
// #include <thread>
// #include <ctime>
// #include <unordered_map>
// #include <unordered_set>
// #include <random> 
// #include <vector>
// #include <unordered_map>
// #include <unordered_set>
// // #include "matplotlibcpp.h"

// const int BLOCK_SIZE = 16;
// // const int NUM_THREADS = 4;
// const int NUM_COLUMNS = 4;
// const int Nr = 10;
// const int Nk = 4;
// const int NUM_BANKS= 32;
// const int ROUNDKEY_SIZE = (Nr + 1) * Nk;
// // const int NUM_INPUTS = 32;
// const int NUM_THREADS = 32;  // Warp size
// const int NUM_INPUTS = 32;   // Number of AES inputs


// const unsigned char h_Rcon[10] = {0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x1B, 0x36};

// __host__ __device__ unsigned char gfMul(unsigned char a, unsigned char b) {
//     unsigned char p = 0;
//     for (int i = 0; i < 8; ++i) {
//         if (b & 1) p ^= a;
//         bool hiBitSet = a & 0x80;
//         a <<= 1;
//         if (hiBitSet) a ^= 0x1b;
//         b >>= 1;
//     }
//     return p;
// }
// void generateTtables(unsigned int* T0, unsigned int* T1, unsigned int* T2, unsigned int* T3, const unsigned char* SBOX) {
//     for (int i = 0; i < 256; ++i) {
//         unsigned char s = SBOX[i];
//         T0[i] = (gfMul(0x02, s) << 24) | (gfMul(0x01, s) << 16) |
//                 (gfMul(0x01, s) << 8) | gfMul(0x03, s);
//         T1[i] = (T0[i] >> 8) | (T0[i] << 24);
//         T2[i] = (T0[i] >> 16) | (T0[i] << 16);
//         T3[i] = (T0[i] >> 24) | (T0[i] << 8);
//     }
// }
// void KeyExpansion(const unsigned char* key, unsigned int* roundKeys, const unsigned char* SBOX) {
//     for (int i = 0; i < Nk; ++i) {
//         roundKeys[i] = ((unsigned int)key[4 * i] << 24) |
//                        ((unsigned int)key[4 * i + 1] << 16) |
//                        ((unsigned int)key[4 * i + 2] << 8) |
//                        key[4 * i + 3];
//     }

//     for (int i = Nk; i < NUM_COLUMNS * (Nr + 1); ++i) {
//         unsigned int temp = roundKeys[i - 1];
//         if (i % Nk == 0) {
//             temp = ((SBOX[(temp >> 16) & 0xFF] << 24) |
//                     (SBOX[(temp >> 8) & 0xFF] << 16) |
//                     (SBOX[temp & 0xFF] << 8) |
//                     SBOX[(temp >> 24) & 0xFF]);
//             temp ^= h_Rcon[i / Nk - 1] << 24;
//         }
//         roundKeys[i] = roundKeys[i - Nk] ^ temp;
//     }
// }

// __device__ int compute_bank_index(int idxM) {
//     return (idxM >> 1) % NUM_BANKS; // Example: Assume 32 banks in shared memory
// }

// void AES_Encrypt_CPU(const unsigned char* input, unsigned char* output, const unsigned int* roundKeys, const unsigned int* T0, const unsigned int* T1, const unsigned int* T2, const unsigned int* T3) {
//     unsigned int state[4];
//     for (int i = 0; i < 4; i++) {
//         state[i] = ((unsigned int)input[i * 4] << 24) |
//                    ((unsigned int)input[i * 4 + 1] << 16) |
//                    ((unsigned int)input[i * 4 + 2] << 8) |
//                    (unsigned int)input[i * 4 + 3];
//         state[i] ^= roundKeys[i];
//     }
//     for (int round = 1; round < Nr; ++round) {
//         unsigned int temp[4];
//         for (int i = 0; i < 4; i++) {
//             temp[i] = T0[(state[i] >> 24) & 0xFF] ^
//                       T1[(state[(i + 1) % 4] >> 16) & 0xFF] ^
//                       T2[(state[(i + 2) % 4] >> 8) & 0xFF] ^
//                       T3[state[(i + 3) % 4] & 0xFF] ^
//                       roundKeys[round * 4 + i];
//         }
//         for (int i = 0; i < 4; i++) {
//             state[i] = temp[i];
//         }
//     }
//     for (int i = 0; i < 4; i++) {
//         output[i * 4 + 0] = (state[i] >> 24) & 0xFF;
//         output[i * 4 + 1] = (state[i] >> 16) & 0xFF;
//         output[i * 4 + 2] = (state[i] >> 8) & 0xFF;
//         output[i * 4 + 3] = state[i] & 0xFF;
//     }
// }


// __global__ void AES_Encrypt_Tables(
//     const unsigned char* input, unsigned char* output, unsigned int* roundKeys, 
//     const unsigned int* T0, const unsigned int* T1, const unsigned int* T2, const unsigned int* T3,
//     int* shared_mem_indices, int* bank_indices, unsigned int j) {

//     __shared__ unsigned int shared_T0[256];
//     __shared__ unsigned int shared_T1[256];
//     __shared__ unsigned int shared_T2[256];
//     __shared__ unsigned int shared_T3[256];

//     int tid = threadIdx.x;  //each thread processes one AES input block
//     int input_idx = tid * 16;  //Offset for each input block
//     int output_idx = tid * 16;
    
    
//     // ((unsigned char*)roundKeys)[175] = (unsigned char) j;  
//     // std::cout<< roundKeys[43];
    
//     for (int i = tid; i < 256; i += blockDim.x) {
//         shared_T0[i] = T0[i];
//         shared_T1[i] = T1[i];
//         shared_T2[i] = T2[i];
//         shared_T3[i] = T3[i];
//     }
//     __syncthreads();

//     if (tid < 32) {  // Only 32 threads process 32 AES blocks
//         unsigned int state[4];

        
//         for (int i = 0; i < 4; i++) {
//             state[i] = ((unsigned int)input[input_idx + i * 4] << 24) |
//                        ((unsigned int)input[input_idx + i * 4 + 1] << 16) |
//                        ((unsigned int)input[input_idx + i * 4 + 2] << 8) |
//                         (unsigned int)input[input_idx + i * 4 + 3];
//             state[i] ^= roundKeys[i]; // initial AddRoundKey step
//         }

        
//         for (int round = 1; round < Nr; ++round) {
//             unsigned int temp[4];

//             for (int i = 0; i < 4; i++) {
//                 temp[i] = shared_T0[(state[i] >> 24) & 0xFF] ^
//                           shared_T1[(state[(i + 1) % 4] >> 16) & 0xFF] ^
//                           shared_T2[(state[(i + 2) % 4] >> 8) & 0xFF] ^
//                           shared_T3[state[(i + 3) % 4] & 0xFF] ^
//                           roundKeys[round * 4 + i];
//             }
            
//             for (int i = 0; i < 4; i++) {
//                 state[i] = temp[i];
//             }
//         }

        
//         // final round (without MixColumns)
//         for (int i = 0; i < 4; i++) {
//             state[i] = ((shared_T0[(state[i] >> 24) & 0xFF] & 0xFF000000) ^
//                         (shared_T1[(state[(i + 1) % 4] >> 16) & 0xFF] & 0x00FF0000) ^
//                         (shared_T2[(state[(i + 2) % 4] >> 8) & 0xFF] & 0x0000FF00) ^
//                         (shared_T3[state[(i + 3) % 4] & 0xFF] & 0x000000FF) ^
//                         roundKeys[Nr * 4 + i]);
//         }

//         for (int i = 0; i < 4; i++) {
//             output[output_idx + i * 4] = (state[i] >> 24) & 0xFF;
//             output[output_idx + i * 4 + 1] = (state[i] >> 16) & 0xFF;
//             output[output_idx + i * 4 + 2] = (state[i] >> 8) & 0xFF;
//             output[output_idx + i * 4 + 3] = state[i] & 0xFF;
//         }
//         int idxM = (state[3] >> 24) & 0xFF;
//         int bank_idx = compute_bank_index(idxM);
//         shared_mem_indices[tid] = idxM;
//         bank_indices[tid] = bank_idx;
//     }
// }

// int main() {
//     for(int j=0; j < 256 ;j++){
//         const unsigned char SBOX[256] = {
//             0x63, 0x7c, 0x77, 0x7b, 0xf2, 0x6b, 0x6f, 0xc5, 0x30, 0x01, 0x67, 0x2b, 0xfe, 0xd7, 0xab, 0x76,
//             0xca, 0x82, 0xc9, 0x7d, 0xfa, 0x59, 0x47, 0xf0, 0xad, 0xd4, 0xa2, 0xaf, 0x9c, 0xa4, 0x72, 0xc0,
//             0xb7, 0xfd, 0x93, 0x26, 0x36, 0x3f, 0xf7, 0xcc, 0x34, 0xa5, 0xe5, 0xf1, 0x71, 0xd8, 0x31, 0x15,
//             0x04, 0xc7, 0x23, 0xc3, 0x18, 0x96, 0x05, 0x9a, 0x07, 0x12, 0x80, 0xe2, 0xeb, 0x27, 0xb2, 0x75,
//             0x09, 0x83, 0x2c, 0x1a, 0x1b, 0x6e, 0x5a, 0xa0, 0x52, 0x3b, 0xd6, 0xb3, 0x29, 0xe3, 0x2f, 0x84,
//             0x53, 0xd1, 0x00, 0xed, 0x20, 0xfc, 0xb1, 0x5b, 0x6a, 0xcb, 0xbe, 0x39, 0x4a, 0x4c, 0x58, 0xcf,
//             0xd0, 0xef, 0xaa, 0xfb, 0x43, 0x4d, 0x33, 0x85, 0x45, 0xf9, 0x02, 0x7f, 0x50, 0x3c, 0x9f, 0xa8,
//             0x51, 0xa3, 0x40, 0x8f, 0x92, 0x9d, 0x38, 0xf5, 0xbc, 0xb6, 0xda, 0x21, 0x10, 0xff, 0xf3, 0xd2,
//             0xcd, 0x0c, 0x13, 0xec, 0x5f, 0x97, 0x44, 0x17, 0xc4, 0xa7, 0x7e, 0x3d, 0x64, 0x5d, 0x19, 0x73,
//             0x60, 0x81, 0x4f, 0xdc, 0x22, 0x2a, 0x90, 0x88, 0x46, 0xee, 0xb8, 0x14, 0xde, 0x5e, 0x0b, 0xdb,
//             0xe0, 0x32, 0x3a, 0x0a, 0x49, 0x06, 0x24, 0x5c, 0xc2, 0xd3, 0xac, 0x62, 0x91, 0x95, 0xe4, 0x79,
//             0xe7, 0xc8, 0x37, 0x6d, 0x8d, 0xd5, 0x4e, 0xa9, 0x6c, 0x56, 0xf4, 0xea, 0x65, 0x7a, 0xae, 0x08,
//             0xba, 0x78, 0x25, 0x2e, 0x1c, 0xa6, 0xb4, 0xc6, 0xe8, 0xdd, 0x74, 0x1f, 0x4b, 0xbd, 0x8b, 0x8a,
//             0x70, 0x3e, 0xb5, 0x66, 0x48, 0x03, 0xf6, 0x0e, 0x61, 0x35, 0x57, 0xb9, 0x86, 0xc1, 0x1d, 0x9e,
//             0xe1, 0xf8, 0x98, 0x11, 0x69, 0xd9, 0x8e, 0x94, 0x9b, 0x1e, 0x87, 0xe9, 0xce, 0x55, 0x28, 0xdf,
//             0x8c, 0xa1, 0x89, 0x0d, 0xbf, 0xe6, 0x42, 0x68, 0x41, 0x99, 0x2d, 0x0f, 0xb0, 0x54, 0xbb, 0x16
//         };
    
//         unsigned char h_key[16] = {0x2b, 0x7e, 0x15, 0x16, 0x28, 0xae, 0xd2, 0xa6, 0xab, 0xf7, 0x65, 0x88, 0x09, 0xcf, 0x4f, 0x3c};
        

//         unsigned char* h_inputs;
//         unsigned char* h_outputs;
//         cudaHostAlloc(&h_inputs, NUM_INPUTS * BLOCK_SIZE, cudaHostAllocDefault);
//         cudaHostAlloc(&h_outputs, NUM_INPUTS * BLOCK_SIZE, cudaHostAllocDefault);
        
    
//         unsigned int h_T0[256], h_T1[256], h_T2[256], h_T3[256];
//         unsigned int h_roundKeys[ROUNDKEY_SIZE];
//         int h_shared_mem_indices[NUM_THREADS];
//         int h_bank_indices[NUM_THREADS];
    
        
//         generateTtables(h_T0, h_T1, h_T2, h_T3, SBOX);
//         KeyExpansion(h_key, h_roundKeys, SBOX);


//         // ((unsigned char*)h_roundKeys)[175] = (unsigned char) j; 

//         unsigned char initializer[NUM_INPUTS * BLOCK_SIZE] = {
//             0xf2, 0xf9, 0xcf, 0x3c, 0x16, 0x59, 0x90, 0x99, 0x62, 0x8c, 0xf1, 0xca, 0x12, 0xf1, 0xa3, 0x4c,
//             0xfd, 0x11, 0xde, 0x0a, 0xbd, 0x30, 0xa6, 0x86, 0x10, 0x22, 0x4d, 0x59, 0x7a, 0x60, 0x39, 0xe2,
//             0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
//             0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
//             0x09, 0xcc, 0x0a, 0x66, 0xfb, 0x7f, 0xa0, 0xe4, 0x10, 0xd1, 0x2a, 0xeb, 0x2c, 0x2a, 0x45, 0x5b,
//             0xfd, 0x99, 0xac, 0x6a, 0x23, 0x40, 0xa6, 0xef, 0x95, 0x54, 0x75, 0xa7, 0x40, 0x17, 0x1d, 0x19,
//             0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7a,
//             0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4a, 0xa6, 0x46, 0x19,
//             0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4c, 0xa6, 0x46, 0x19,
//             0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7b,
//             0xef, 0xa0, 0xf9, 0x5c, 0xde, 0x8d, 0x51, 0x40, 0xb0, 0xda, 0x60, 0x74, 0x34, 0x2b, 0x01, 0xf4,
//             0x7d, 0x61, 0x82, 0x68, 0xc7, 0xa4, 0x8f, 0xf8, 0x33, 0x50, 0xfc, 0x9c, 0xc1, 0x72, 0x70, 0xf1,
//             0xd4, 0x94, 0x41, 0x1f, 0xc2, 0x56, 0x8a, 0xbb, 0xa4, 0xcc, 0x18, 0x95, 0xec, 0xac, 0x91, 0x28,
//             0x9b, 0x44, 0x18, 0xe2, 0xa7, 0x1d, 0xde, 0xdc, 0x0a, 0x39, 0xf3, 0xa2, 0xed, 0x35, 0x53, 0xcc,
//             0xbb, 0xbe, 0x23, 0x56, 0x8b, 0xb4, 0x4a, 0xef, 0xad, 0xc1, 0x0c, 0x45, 0x3b, 0xa8, 0xe5, 0x50,
//             0x59, 0x8c, 0xc3, 0x5c, 0xc6, 0x16, 0xec, 0xc6, 0x13, 0xcf, 0x22, 0x42, 0x8c, 0xe1, 0xb6, 0x66,
//             0xf2, 0xf9, 0xcf, 0x3c, 0x16, 0x59, 0x90, 0x99, 0x62, 0x8c, 0xf1, 0xca, 0x12, 0xf1, 0xa3, 0x4c,
//             0xfd, 0x11, 0xde, 0x0a, 0xbd, 0x30, 0xa6, 0x86, 0x10, 0x22, 0x4d, 0x59, 0x7a, 0x60, 0x39, 0xe2,
//             0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
//             0x3c, 0x5b, 0xe7, 0x39, 0x51, 0x10, 0x30, 0x65, 0xf7, 0xdd, 0xcb, 0xd0, 0x44, 0x93, 0x14, 0xf8,
//             0x09, 0xcc, 0x0a, 0x66, 0xfb, 0x7f, 0xa0, 0xe4, 0x10, 0xd1, 0x2a, 0xeb, 0x2c, 0x2a, 0x45, 0x5b,
//             0xfd, 0x99, 0xac, 0x6a, 0x23, 0x40, 0xa6, 0xef, 0x95, 0x54, 0x75, 0xa7, 0x40, 0x17, 0x1d, 0x19,
//             0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7a,
//             0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4a, 0xa6, 0x46, 0x19,
//             0xfd, 0x5a, 0x27, 0xc4, 0xd6, 0x11, 0x7b, 0x9a, 0x03, 0x98, 0xf6, 0x39, 0x4c, 0xa6, 0x46, 0x19,
//             0xf1, 0x37, 0x6a, 0x6f, 0x74, 0x5a, 0x34, 0xb3, 0xfe, 0xfa, 0xe2, 0x42, 0xc8, 0x73, 0x2d, 0x7b,
//             0xef, 0xa0, 0xf9, 0x5c, 0xde, 0x8d, 0x51, 0x40, 0xb0, 0xda, 0x60, 0x74, 0x34, 0x2b, 0x01, 0xf4,
//             0x7d, 0x61, 0x82, 0x68, 0xc7, 0xa4, 0x8f, 0xf8, 0x33, 0x50, 0xfc, 0x9c, 0xc1, 0x72, 0x70, 0xf1,
//             0xd4, 0x94, 0x41, 0x1f, 0xc2, 0x56, 0x8a, 0xbb, 0xa4, 0xcc, 0x18, 0x95, 0xec, 0xac, 0x91, 0x28,
//             0x9b, 0x44, 0x18, 0xe2, 0xa7, 0x1d, 0xde, 0xdc, 0x0a, 0x39, 0xf3, 0xa2, 0xed, 0x35, 0x53, 0xcc,
//             0xbb, 0xbe, 0x23, 0x56, 0x8b, 0xb4, 0x4a, 0xef, 0xad, 0xc1, 0x0c, 0x45, 0x3b, 0xa8, 0xe5, 0x50,
//             0x59, 0x8c, 0xc3, 0x5c, 0xc6, 0x16, 0xec, 0xc6, 0x13, 0xcf, 0x22, 0x42, 0x8c, 0xe1, 0xb6, 0x66
//         };

//         memcpy(h_inputs, initializer, NUM_INPUTS * BLOCK_SIZE);
//         unsigned char *d_inputs, *d_outputs;
//         unsigned int *d_roundKeys, *d_T0, *d_T1, *d_T2, *d_T3;
//         int *d_shared_mem_indices, *d_bank_indices;
    
//         cudaMalloc(&d_inputs, NUM_INPUTS * BLOCK_SIZE);
//         cudaMalloc(&d_outputs, NUM_INPUTS * BLOCK_SIZE);
//         cudaMalloc(&d_roundKeys, ROUNDKEY_SIZE * sizeof(unsigned int));
//         cudaMalloc(&d_T0, 256 * sizeof(unsigned int));
//         cudaMalloc(&d_T1, 256 * sizeof(unsigned int));
//         cudaMalloc(&d_T2, 256 * sizeof(unsigned int));
//         cudaMalloc(&d_T3, 256 * sizeof(unsigned int));
//         cudaMalloc(&d_shared_mem_indices, NUM_THREADS * sizeof(int));
//         cudaMalloc(&d_bank_indices, NUM_THREADS * sizeof(int));
    
        
//         cudaMemcpy(d_inputs, h_inputs, NUM_INPUTS * BLOCK_SIZE, cudaMemcpyHostToDevice);
//         cudaMemcpy(d_roundKeys, h_roundKeys, ROUNDKEY_SIZE * sizeof(unsigned int), cudaMemcpyHostToDevice);
//         cudaMemcpy(d_T0, h_T0, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
//         cudaMemcpy(d_T1, h_T1, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
//         cudaMemcpy(d_T2, h_T2, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
//         cudaMemcpy(d_T3, h_T3, 256 * sizeof(unsigned int), cudaMemcpyHostToDevice);
//         // ((unsigned char*)d_roundKeys)[175] = (unsigned char) j;  
//         // std::cout<< d_roundKeys[43]<< std::endl;

//         int num_cpu_blocks = NUM_INPUTS / 2;
//         int num_gpu_blocks = NUM_INPUTS - num_cpu_blocks;
//         int cpu_num_blocks = 16;   // or whatever split you want
//         int gpu_num_blocks = NUM_INPUTS - cpu_num_blocks;

//         int cpu_size_in_bytes = cpu_num_blocks * BLOCK_SIZE;
//         int gpu_size_in_bytes = gpu_num_blocks * BLOCK_SIZE;
        
//         std::thread cpu_thread([&](){
//             for (int i = 0; i < num_cpu_blocks; i++) {
//                 AES_Encrypt_CPU(
//                     h_inputs + i * BLOCK_SIZE,    // starting address for block i
//                     h_outputs + i * BLOCK_SIZE,   // output for block i
//                     h_roundKeys,
//                     h_T0, h_T1, h_T2, h_T3
//                 );            
//             }
//         });


//         AES_Encrypt_Tables<<<1, gpu_num_blocks>>>(
//             d_inputs + cpu_size_in_bytes,  // input starting from after CPU portion
//             d_outputs + cpu_size_in_bytes, // output starting after CPU portion
//             d_roundKeys,
//             d_T0, d_T1, d_T2, d_T3,
//             d_shared_mem_indices,
//             d_bank_indices,
//             j
//         );
//         cpu_thread.join();
        
//         cudaMemcpy(h_outputs, d_outputs, NUM_INPUTS * BLOCK_SIZE, cudaMemcpyDeviceToHost);
//         cudaMemcpy(h_shared_mem_indices, d_shared_mem_indices, NUM_THREADS * sizeof(int), cudaMemcpyDeviceToHost);
//         cudaMemcpy(h_bank_indices, d_bank_indices, NUM_THREADS * sizeof(int), cudaMemcpyDeviceToHost);
    
//         std::unordered_map<int, int> bank_index_count;
//         std::unordered_set<int> repeated_indices;
//         int max_repeated_count = 0;
    
//         for (int i = 0; i < NUM_INPUTS * NUM_THREADS; i++) {
//             bank_index_count[h_bank_indices[i]]++;
//             max_repeated_count = std::max(max_repeated_count, bank_index_count[h_bank_indices[i]]);
//         }
    
//         for (const auto& pair : bank_index_count) {
//             if (pair.second > 1) {
//                 repeated_indices.insert(pair.first);
//             }
//         }
        
//         std::cout << "\nTotal unique repeated bank indices: " << repeated_indices.size() << std::endl;
//         std::cout << "Maximum number of occurrences for a single bank index: " << max_repeated_count << std::endl;
    
//         // Free memory
//         cudaFree(d_inputs);
//         cudaFree(d_outputs);
//         cudaFree(d_roundKeys);
//         cudaFree(d_T0);
//         cudaFree(d_T1);
//         cudaFree(d_T2);
//         cudaFree(d_T3);
//         cudaFree(d_shared_mem_indices);
//         cudaFree(d_bank_indices);
//         cudaFreeHost(h_inputs);
//         cudaFreeHost(h_outputs);
//     }
//     return 0;
// }

