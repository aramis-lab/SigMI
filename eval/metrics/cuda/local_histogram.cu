
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cuda.h>
#include <cuda_runtime.h>

__device__ float cubic(float x) {
    x = fabsf(x);
    if (x < 1.f) return (4.f - 6.f*x*x + 3.f*x*x*x)/6.f;
    if (x < 2.f) return (2.f-x)*(2.f-x)*(2.f-x)/6.f;
    return 0.f;
}

__global__ void histograms(
    const float* fixed, const float* moving, const bool* fm, const bool* mm,
    const int64_t* offsets, const float* ranges, float* output,
    int X, int Y, int Z, int C, int q, int w, int bins,
    bool local, bool nmi, float nr, float dr, float eps) {
    extern __shared__ float shared[];
    float* hist = shared;
    float* red = hist + 4*bins*bins;
    int t=threadIdx.x, T=blockDim.x;
    int nx=X/q, ny=Y/q, nz=Z/q, cells=nx*ny*nz;
    int cell=blockIdx.x%cells, c=(blockIdx.x/cells)%C, d=blockIdx.x/(cells*C);
    int cz=cell%nz, cy=(cell/nz)%ny, cx=cell/(nz*ny);
    int side=w+q-1, left=w/2, voxels=X*Y*Z;
    int dx=offsets[3*d], dy=offsets[3*d+1], dz=offsets[3*d+2];
    float loF=INFINITY, hiF=-INFINITY, loM=INFINITY, hiM=-INFINITY, count=0;
    int volume=side*side*side;
    for (int i=t;i<volume;i+=T) {
        int z=cz*q-left+i%side, y=cy*q-left+(i/side)%side, x=cx*q-left+i/(side*side);
        int mz=z-dz, my=y-dy, mx=x-dx;
        if (x<0||x>=X||y<0||y>=Y||z<0||z>=Z||mx<0||mx>=X||my<0||my>=Y||mz<0||mz>=Z) continue;
        int a=(x*Y+y)*Z+z, b=(mx*Y+my)*Z+mz;
        if (!fm[a] || !mm[b]) continue;
        float f=fixed[c*voxels+a], m=moving[c*voxels+b];
        loF=fminf(loF,f); hiF=fmaxf(hiF,f);
        loM=fminf(loM,m); hiM=fmaxf(hiM,m); count+=1;
    }
    red[t]=loF; red[T+t]=hiF; red[2*T+t]=loM; red[3*T+t]=hiM; red[4*T+t]=count;
    __syncthreads();
    for(int s=T/2;s>0;s/=2) {
        if(t<s) {
            red[t]=fminf(red[t],red[t+s]); red[T+t]=fmaxf(red[T+t],red[T+t+s]);
            red[2*T+t]=fminf(red[2*T+t],red[2*T+t+s]); red[3*T+t]=fmaxf(red[3*T+t],red[3*T+t+s]);
            red[4*T+t]+=red[4*T+t+s];
        }
        __syncthreads();
    }
    if (!(red[T]>red[0] && red[3*T]>red[2*T])) {
        if(t==0) output[blockIdx.x]=nmi ? -1.f : 0.f;
        return;
    }
    loF=local?red[0]:ranges[4*c]; hiF=local?red[T]:ranges[4*c+1];
    loM=local?red[2*T]:ranges[4*c+2]; hiM=local?red[3*T]:ranges[4*c+3];
    count=red[4*T];
    float fs=(hiF-loF)/(bins-4), ms=(hiM-loM)/(bins-4);
    float fn=loF/fs-2.f, mn=loM/ms-2.f;
    for(int i=t;i<4*bins*bins;i+=T) hist[i]=0.f;
    __syncthreads();
    int background_count=0;
    for (int i=t;i<volume;i+=T) {
        int z=cz*q-left+i%side, y=cy*q-left+(i/side)%side, x=cx*q-left+i/(side*side);
        int mz=z-dz, my=y-dy, mx=x-dx;
        if (x<0||x>=X||y<0||y>=Y||z<0||z>=Z||mx<0||mx>=X||my<0||my>=Y||mz<0||mz>=Z) continue;
        int a=(x*Y+y)*Z+z, b=(mx*Y+my)*Z+mz;
        if (!fm[a] || !mm[b]) continue;
        float f=fminf(fmaxf(fixed[c*voxels+a]/fs-fn,2.f),float(bins-3));
        float m=fminf(fmaxf(moving[c*voxels+b]/ms-mn,2.f),float(bins-3));
        if(f==2.f && m==2.f) { ++background_count; continue; }
        int fb=int(floorf(f)), mb=int(floorf(m))-1;
        float mw[4], sum=0.f;
        for(int j=0;j<4;++j) { mw[j]=cubic(float(mb+j)-m); sum+=mw[j]; }
        for(int k=0;k<2;++k) {
            float distance=fabsf(float(fb+k)-f);
            float fw=distance<0.5f?1.f:(distance==0.5f?0.5f:0.f);
            if(fw==0.f) continue;
            for(int j=0;j<4;++j) if(mw[j]>0.f) {
                int bin=(mb+j)*bins+fb+k;
                float weight=fw*mw[j]/sum;
                atomicAdd(hist+(t/32)*bins*bins+bin,weight);
            }
        }
    }
    // Identical minimum/minimum pairs have the same three spline weights.
    // Count them as integers and insert once per warp, avoiding accumulated
    // floating-point error and atomic contention in the image background.
    for(int step=16;step>0;step/=2)
        background_count+=__shfl_down_sync(0xffffffff,background_count,step);
    if(t%32==0 && background_count>0) {
        float side_weight=cubic(1.f), middle_weight=cubic(0.f);
        float scale=background_count/(side_weight+middle_weight+side_weight);
        atomicAdd(hist+(t/32)*bins*bins+bins+2,scale*side_weight);
        atomicAdd(hist+(t/32)*bins*bins+2*bins+2,scale*middle_weight);
        atomicAdd(hist+(t/32)*bins*bins+3*bins+2,scale*side_weight);
    }
    __syncthreads();
    for(int i=t;i<bins*bins;i+=T)
        hist[i]=(hist[i]+hist[bins*bins+i])+(hist[2*bins*bins+i]+hist[3*bins*bins+i]);
    __syncthreads();
    // derive marginals from the same normalized joint histogram.
    for(int i=t;i<bins;i+=T) {
        float pa=0.f,pb=0.f;
        for(int j=0;j<bins;++j) { pa+=hist[i*bins+j]; pb+=hist[j*bins+i]; }
        red[i]=pa/count; red[bins+i]=pb/count;
    }
    __syncthreads();
    float term=0.f;
    for(int i=t;i<bins*bins;i+=T) {
        float p=hist[i]/count;
        term += nmi ? -p*logf(fmaxf(p,eps)) : p*logf((p+nr)/(red[i/bins]*red[bins+i%bins]+dr)+dr);
    }
    float entropy=0.f;
    if(nmi) for(int i=t;i<2*bins;i+=T) entropy-=red[i]*logf(fmaxf(red[i],eps));
    __syncthreads();
    red[t]=term; red[T+t]=entropy;
    __syncthreads();
    for(int s=T/2;s>0;s/=2) {
        if(t<s) { red[t]+=red[t+s]; red[T+t]+=red[T+t+s]; }
        __syncthreads();
    }
    if(t==0) output[blockIdx.x]=nmi?-red[T]/fmaxf(red[0],eps):-red[0];
}

torch::Tensor histogram_cuda(torch::Tensor fixed, torch::Tensor moving,
    torch::Tensor fm, torch::Tensor mm, torch::Tensor offsets, torch::Tensor ranges,
    int64_t q,int64_t w,int64_t bins,bool local,bool nmi,double nr,double dr,double eps) {
    TORCH_CHECK(fixed.is_cuda() && fixed.scalar_type()==torch::kFloat32 && fixed.is_contiguous());
    TORCH_CHECK(moving.device()==fixed.device() && moving.scalar_type()==torch::kFloat32 && moving.is_contiguous() && moving.sizes()==fixed.sizes());
    TORCH_CHECK(fixed.dim()==5 && fixed.size(0)==1);
    TORCH_CHECK(fm.device()==fixed.device() && mm.device()==fixed.device() && fm.scalar_type()==torch::kBool && mm.scalar_type()==torch::kBool && fm.is_contiguous() && mm.is_contiguous());
    TORCH_CHECK(fm.size(0)==1 && fm.size(1)==1 && fm.size(2)==fixed.size(2) && fm.size(3)==fixed.size(3) && fm.size(4)==fixed.size(4) && mm.sizes()==fm.sizes());
    TORCH_CHECK(offsets.device()==fixed.device() && offsets.scalar_type()==torch::kInt64 && offsets.is_contiguous() && offsets.dim()==2 && offsets.size(1)==3);
    TORCH_CHECK(ranges.device()==fixed.device() && ranges.scalar_type()==torch::kFloat32 && ranges.is_contiguous() && ranges.numel()==4*fixed.size(1));
    TORCH_CHECK(q>0 && w>1 && w%2==1 && bins>4 && bins<=48);
    int X=fixed.size(2),Y=fixed.size(3),Z=fixed.size(4),C=fixed.size(1);
    TORCH_CHECK(X%q==0 && Y%q==0 && Z%q==0);
    c10::cuda::CUDAGuard guard(fixed.device());
    auto out=torch::empty({offsets.size(0),int64_t(C),X/q,Y/q,Z/q},fixed.options());
    TORCH_CHECK(out.numel() <= 2147483647, "cost volume exceeds CUDA grid limit");
    int blocks=out.numel(),threads=128;
    int shared=(4*bins*bins+5*threads)*sizeof(float);
    histograms<<<blocks,threads,shared,at::cuda::getCurrentCUDAStream()>>>(
        fixed.data_ptr<float>(),moving.data_ptr<float>(),fm.data_ptr<bool>(),mm.data_ptr<bool>(),
        offsets.data_ptr<int64_t>(),ranges.data_ptr<float>(),out.data_ptr<float>(),
        X,Y,Z,C,q,w,bins,local,nmi,nr,dr,eps);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out.mean(1);
}
PYBIND11_MODULE(TORCH_EXTENSION_NAME,m) { m.def("costs",&histogram_cuda); }
