// Independent online linear heads. Build with nvcc -O3 -arch=sm_89.
#include <cuda_runtime.h>
#include <vector>
#include <fstream>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#define CHECK(x) do {cudaError_t e=(x);if(e!=cudaSuccess){fprintf(stderr,"%s\n",cudaGetErrorString(e));return 2;}}while(0)
__constant__ int lut[4097];
__device__ int bound(int x,int a){return min(a,max(-a,x));}
__global__ void replay(const int* offsets,const int* trace,int* result) {
    int id=blockDim.x*blockIdx.x+threadIdx.x;
    int w[8]={512,512,512,512,512,512,512,512},bias=0;
    for(int k=offsets[id];k<offsets[id+1];k++){
        const int* x=trace+10*k;
        int dot=0;
        #pragma unroll
        for(int j=0;j<8;j++)dot+=w[j]*x[j];
        int p=lut[2048+bound((dot>>12)+bias,2048)];
        result[k]=p;
        int err=x[8]*4096-p;
        bias=bound(bias+(err>>7),2048);
        #pragma unroll
        for(int j=0;j<8;j++)w[j]=bound(w[j]+((x[j]*err)>>16),16384);
    }
}
int main(int argc,char**argv){
    if(argc!=2)return 1;
    std::ifstream in(argv[1],std::ios::binary);
    int table[4097]; if(!in.read((char*)table,sizeof table))return 1;
    std::vector<int> offs{0},x;
    for(int i=0;i<4096;i++){
        unsigned n; if(!in.read((char*)&n,4)||n>1024)return 1;
        size_t start=x.size();x.resize(start+n*10);
        if(n&&!in.read((char*)&x[start],n*40))return 1;
        offs.push_back(offs.back()+n);
    }
    int *d,*o,*r;std::vector<int> y(offs.back());
    CHECK(cudaMalloc(&d,x.size()*4));CHECK(cudaMalloc(&o,offs.size()*4));CHECK(cudaMalloc(&r,y.size()*4));
    using clock=std::chrono::steady_clock;
    for(int run=0;run<4;run++){
        auto t=clock::now();
        CHECK(cudaMemcpyToSymbol(lut,table,sizeof table));
        CHECK(cudaMemcpy(d,x.data(),x.size()*4,cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(o,offs.data(),offs.size()*4,cudaMemcpyHostToDevice));
        auto a=clock::now();
        replay<<<64,64>>>(o,d,r);CHECK(cudaDeviceSynchronize());
        auto b=clock::now();
        CHECK(cudaMemcpy(y.data(),r,y.size()*4,cudaMemcpyDeviceToHost));
        auto c=clock::now();
        for(size_t i=0;i<y.size();i++)if(y[i]!=x[i*10+9])return 3;
        printf("%zu identical predictions, kernel %.3f ms, transfers included %.3f ms\n",y.size(),std::chrono::duration<double,std::milli>(b-a).count(),std::chrono::duration<double,std::milli>(c-t).count());
    }
    cudaFree(r);cudaFree(o);cudaFree(d);
}
