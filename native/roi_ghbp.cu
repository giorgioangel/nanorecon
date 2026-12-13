// Native two-level GHBP restricted to the intermediate tiles used by each ROI.
// A split has 6500 angles, 81 views/group, 81 groups and eight accumulation legs.
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>
#include "roi_ghbp_source.cuh"
#include "interpolation.cuh"

namespace roi_native {
GHBP::GHBP(const Params& p) : params_(p) { build_geometry_and_hierarchy(); }
GHBP::~GHBP() = default;
}

namespace gh_roi {
constexpr int N=4635, R=256, V=6500, D=2528, G=81, L=11;
constexpr float scale=1.f / .000864f;
constexpr int W=736, H=40; // 256*sqrt(2) scaled to each grid axis plus interpolation halo
struct Transform {
    float q[6];
    __device__ float2 map(int row, int col) const {
        return make_float2(q[0]*row+q[1]*col+q[2], q[3]*row+q[4]*col+q[5]);
    }
};
struct Projection {
    float4 horizontal,vertical,depth;
    __device__ float bin(float2 point) const {
        const float4 p=make_float4(0.f,point.x,point.y,1.f);
        return dot4(p,horizontal)*(1.f/dot4(p,depth));
    }
};

__device__ float4 weights(float t) {
    return make_float4(-.5f*t*(1-t)*(1-t), 1+.5f*t*t*(3*t-5),
                       .5f*t*(1+t*(4-3*t)), -.5f*t*t*(1-t));
}

template<bool HigherOrder>
__device__ void splat(float* row, int size, int i, float t, float v) {
    if constexpr(HigherOrder) {
#if defined(NANORECON_LANCZOS3)
        const int slot=lanczos_slot(t);
        #pragma unroll
        for(int k=0;k<6;++k)
            atomicAdd(row+min(size-1,max(0,i+k-2)),v*tab3[slot][k]);
#else
        const float4 w=weights(t);
        atomicAdd(row+max(i-1,0),v*w.x);
        atomicAdd(row+i,v*w.y);
        atomicAdd(row+min(i+1,size-1),v*w.z);
        atomicAdd(row+min(i+2,size-1),v*w.w);
#endif
    } else {
        if(i>=0 && i<size) atomicAdd(row+i,v*(1-t));
        if(i+1>=0 && i+1<size) atomicAdd(row+i+1,v*t);
    }
}

// One grid tile per (crop, group), with the original global pixel coordinates.
template<bool HigherOrder>
__global__ void collect(const Projection* proj, const Transform* local, const int2* starts,
                        const float* sino, float* tiles) {
    int tile=blockIdx.y, group=tile%G, i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=W*H) return;
    int2 s=starts[tile];
    float2 p=local[group].map(i/W+s.y,i%W+s.x);
    float value=0.f;
    for(int view=group*G;view<min((group+1)*G,V);++view) {
        float h=proj[view].bin(p);
        auto row=sino+view*D;
        if constexpr(HigherOrder) value+=interpolate_detector_row(row,D,h);
        else {
            int k=__float2int_rd(h);
            float f=h-k;
            if(k>=0 && k<D) value+=row[k]*(1-f);
            if(k+1>=0 && k+1<D) value+=row[k+1]*f;
        }
    }
    tiles[tile*W*H+i]=scale*value;
}

// Reverse the detector interpolation, including the stock zero padding at edges.
template<bool HigherOrder>
__global__ void collect_transpose(const Projection* proj, const Transform* local, const int2* starts,
                                  const float* tiles,float* sino) {
    int view=blockIdx.x, group=view/G, tile=blockIdx.y*G+group;
    int2 s=starts[tile];
    __shared__ float sums[D];
    for(int i=threadIdx.x;i<D;i+=blockDim.x) sums[i]=0.f;
    __syncthreads();
    for(int i=threadIdx.x;i<W*H;i+=blockDim.x) {
        float v=tiles[tile*W*H+i];
        if(v==0.f) continue;
        float h=proj[view].bin(local[group].map(i/W+s.y,i%W+s.x));
        if(HigherOrder && (h<0 || h>D-1)) continue;
        int k=__float2int_rd(h);
        splat<HigherOrder>(sums,D,k,h-k,v);
    }
    __syncthreads();
    for(int i=threadIdx.x;i<D;i+=blockDim.x)
        if(sums[i]!=0.f) atomicAdd(sino+view*D+i,sums[i]*scale);
}

// The last grid maps output (row,column) to centered coordinates. Keep the
// grouping of sums identical to the eight-leg full-slice kernel.
template<bool HigherOrder,bool Transpose>
__global__ void combine(const Transform* inverse,const int2* origins,const int2* starts,
                        float* tiles,float* crops) {
    int roi=blockIdx.y, i=blockIdx.x*blockDim.x+threadIdx.x, index=roi*R*R+i;
    int x=origins[roi].x+i%R-N/2, y=origins[roi].y+i/R-N/2;
    if(x*x+y*y>(N/2)*(N/2)) {
        if(!Transpose) crops[index]=0;
        return;
    }
    if(Transpose && crops[index]==0) return;
    float sum=0;
    for(int first=0; first<G; first+=L) {
        float partial=0;
        for(int g=first;g<min(first+L,G);++g) {
            int tile=roi*G+g;
            auto p=inverse[g].map(y,x);
            float a=p.y-starts[tile].x, b=p.x-starts[tile].y;
            float* rows=tiles+tile*W*H;
            if constexpr(!Transpose) {
                if constexpr(HigherOrder) partial+=interpolate_grid(rows,W,H,a,b);
                else partial+=bilinear(rows,W,H,a,b);
            } else {
                int col=__float2int_rd(a), row=__float2int_rd(b);
                float t=a-col,u=b-row,v=crops[index];
                if constexpr(HigherOrder) {
#if defined(NANORECON_LANCZOS3)
                    const int slot=lanczos_slot(u);
                    #pragma unroll
                    for(int j=0;j<6;++j)
                        splat<true>(rows+min(max(row+j-2,0),H-1)*W,W,col,t,v*tab3[slot][j]);
#else
                    const float4 w=weights(u);
                    float values[]={w.x,w.y,w.z,w.w};
                    #pragma unroll
                    for(int j=0;j<4;++j)
                        splat<true>(rows+min(max(row+j-1,0),H-1)*W,W,col,t,v*values[j]);
#endif
                } else {
                    splat<false>(rows+row*W,W,col,t,v*(1-u));
                    splat<false>(rows+min(row+1,H-1)*W,W,col,t,v*u);
                }
            }
        }
        sum+=partial;
    }
    if(!Transpose) crops[index]=sum;
}
} // namespace gh_roi
using namespace gh_roi;

extern "C" int gh_geometry(const float* angles,float axis,float* projection,float* transform,
                            float* inverse,int* dimensions) {
    try {
        roi_native::Params p;
        p.angles_rad=angles;p.n_angles=V;p.n_bins=D;p.grid_size=N;p.rot_center=axis;
        p.voxel_size_microns=8.64f;p.legs=8;p.reduction_steps=2;p.scale_factor=scale;
        roi_native::GHBP h(p);
        if(h.grids_.size()!=2 || h.grids_[0].g!=L || h.reduction_factors_[0]!=G) return 1;
        dimensions[0]=h.grids_[0].w;dimensions[1]=h.grids_[0].h;
        std::copy_n(h.bpsetups_h_.data(),V*12,projection);
        std::copy_n(h.h_grid_T12_[0].data(),G*6,transform);
        std::copy_n(h.h_grid_invT12_[0].data(),G*6,inverse);
        return 0;
    } catch(...) {return 2;}
}

extern "C" int gh_run(int higher_order,int reverse,int count, const Projection* p,const Transform* local,
                       const Transform* inverse,const int2* origins,const int2* starts,
                       float* tiles,float* sino,float* crops,cudaStream_t stream) {
    dim3 grid((W*H+255)/256,count*G);
    dim3 output(R*R/256,count);
    dim3 views(V,count);
    if(reverse) {
        if(higher_order) {
            combine<true,true><<<output,256,0,stream>>>(inverse,origins,starts,tiles,crops);
            collect_transpose<true><<<views,256,0,stream>>>(p,local,starts,tiles,sino);
        } else {
            combine<false,true><<<output,256,0,stream>>>(inverse,origins,starts,tiles,crops);
            collect_transpose<false><<<views,256,0,stream>>>(p,local,starts,tiles,sino);
        }
    } else if(higher_order) {
        collect<true><<<grid,256,0,stream>>>(p,local,starts,sino,tiles);
        combine<true,false><<<output,256,0,stream>>>(inverse,origins,starts,tiles,crops);
    } else {
        collect<false><<<grid,256,0,stream>>>(p,local,starts,sino,tiles);
        combine<false,false><<<output,256,0,stream>>>(inverse,origins,starts,tiles,crops);
    }
    return cudaGetLastError();
}
