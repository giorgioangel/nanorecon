#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>

extern "C" void rectify(const float* raw, float* dst, const double* ys,
                        const long* origin,int count,int geometry, const double* coeff){
    constexpr int W=2528;
    #pragma omp parallel for schedule(static)
    for(int i=0;i<count;i++){
        for(int j=0;j<46;j++){
            const double y=ys[i]+j-22;
            for(int x=0;x<W;x++){
                double dx=0,dy=0;
                if(geometry){
                    for(int t=0;t<3;t++){
                        double u=(x+dx-1264.)/1264.,v=(y+dy-599.5)/600.;
                        double p[]={v*v,v*v*v,u*v,u*v*v,u*u,u*u*v,u*u*u,v};
                        dx=dy=0;
                        for(int k=0;k<8;k++){dx-=p[k]*coeff[k];dy-=p[k]*coeff[k+8];}
                    }
                }
                double yy=y+dy-origin[i];
                int row=floor(yy);
                if(row<0||row>=65)std::abort();
                const float* p=raw+(i*66+row)*W;
                float r=yy-row,value;
                if(!geometry) value=(1-r)*p[x]+r*p[x+W];
                else {
                    double xx=x+dx;
                    int l=floor(xx);
                    float v[4];
                    for(int k=0;k<4;k++){
                        int col=std::clamp(l+k-1,0,W-1);
                        v[k]=(1-r)*p[col]+r*p[col+W];
                    }
                    float t=xx-l;
                    value=v[1]+.5f*t*((v[2]-v[0])+t*((2*v[0]-5*v[1]+4*v[2]-v[3])+t*(3*(v[1]-v[2])+v[3]-v[0])));
                }
                dst[(i*46+j)*W+x]=value;
            }
        }
    }
}
extern "C" void strip_rows(const double* centers, int views, int width,
                           const double* coeff, int* lo, int* hi) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < views; ++i) {
        double low = std::numeric_limits<double>::infinity();
        double high = -std::numeric_limits<double>::infinity();
        for (int offset = 0; offset < 46; ++offset) {
            double y = centers[i] + offset - 22;
            #pragma omp simd reduction(min:low) reduction(max:high)
            for (int x = 0; x < width; ++x) {
                double dx = 0, dy = 0;
                for (int t = 0; t < 3; ++t) {
                    const double u = (x + dx - 1264.) / 1264.;
                    const double v = (y + dy - 599.5) / 600.;
                    const double p[] = {v*v, v*v*v, u*v, u*v*v, u*u, u*u*v, u*u*u, v};
                    dx = dy = 0;
                    for (int k = 0; k < 8; ++k) {
                        dx -= p[k] * coeff[k];
                        dy -= p[k] * coeff[k+8];
                    }
                }
                low = std::min(low, y + dy);
                high = std::max(high, y + dy);
            }
        }
        lo[i] = std::floor(low);
        hi[i] = std::floor(high) + 1;
    }
}
