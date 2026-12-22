// Optional x64 helper. Pipe contains the exact Rust sigmoid LUT and pilot
// samples. Only coded lengths leave the GPU. Archive data is encoded on CPU.
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <io.h>
#include <fcntl.h>
using U=unsigned;
__constant__ int lut[4097];
__device__ int clip(int x,int a){return min(a,max(-a,x));}
struct Count{
 U lo=0,r=~0u,n=4;
 __device__ void bit(U b,U p){
   U q=(r>>12)*p;
   if(b)r=q;else{lo+=q;r-=q;}
   while((lo^(lo+r))<(1u<<24)||(r<65536&&((r=(-lo)&65535),true))){n++;lo<<=8;r<<=8;}
 }
};
__global__ void pilot(const unsigned char* sample,const U* lens,unsigned short* mem,U* out,int count){
 int k=blockIdx.x*blockDim.x+threadIdx.x;
 if(k>=count)return;
 int rate[256]={},by[256]={},runs[16]={},literal[1024]={};
 int key=0,run=0;
 Count c;
 for(U i=0;i<lens[k];i++){
    auto &v=mem[key*128+k];
    int s=v>>8,a=key&255;
    int p=lut[2048+clip(rate[s]+by[a]+runs[run],2048)];
    U x=sample[2048*k+i],hit=x==(v&255);
    c.bit(hit,p);int e=int(hit)*4096-p;
    rate[s]=clip(rate[s]+e/32,2048);
    by[a]=clip(by[a]+e/64,1024);runs[run]=clip(runs[run]+e/64,1024);
    if(!hit){
      int prefix=1;
      for(int shift=7;shift>=0;--shift){
        int &w=literal[(i&3)*256+prefix],pr=lut[w+2048],b=(x>>shift)&1;
        c.bit(b,pr);w=clip(w+(b*4096-pr)/48,2048);prefix=2*prefix+b;
      }
    }
    run=hit?min(run+1,15):0;v=x|(hit?(min(s+1,255)<<8):0);key=a*256+x;
 }
 out[k]=c.n;
}
#define TRY(call) if((call)!=cudaSuccess)return 2
int main(){
 _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
 int table[4097];if(fread(table,4,4097,stdin)!=4097)return 1;
 TRY(cudaMemcpyToSymbol(lut,table,sizeof(table)));
 unsigned char *data;U *len,*out;unsigned short *mem;
 TRY(cudaMalloc(&data,2048*128));TRY(cudaMalloc(&len,512));TRY(cudaMalloc(&out,512));TRY(cudaMalloc(&mem,65536*128*2));
 std::vector<unsigned char> samples(128*2048);U n,lens[128]={},answers[128];
 while(fread(&n,4,1,stdin)==1&&n&&n<=128){
   if(fread(lens,4,n,stdin)!=n||fread(samples.data(),2048,n,stdin)!=n)return 3;
   for(U j=0;j<n;j++)if(lens[j]>2048)return 3;
   TRY(cudaMemcpy(len,lens,n*4,cudaMemcpyHostToDevice));TRY(cudaMemcpy(data,samples.data(),n*2048,cudaMemcpyHostToDevice));
   TRY(cudaMemset(mem,0,65536*128*2));
   pilot<<<(n+31)/32,32>>>(data,len,mem,out,n);
   TRY(cudaMemcpy(answers,out,n*4,cudaMemcpyDeviceToHost));
   fwrite(answers,4,n,stdout);fflush(stdout);
 }
 return 0;
}
