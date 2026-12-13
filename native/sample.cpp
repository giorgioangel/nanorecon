// Separable, pixel-centred Lanczos sampling on the original float data.
// Widen the kernel while minifying, and clip to the display window only last.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

constexpr int maxTaps = 34;  // Includes the full field at half-size for the four-panel view.
struct Kernel {
    int first;
    float weights[maxTaps];
};

double sinc(double v) {
    double x = M_PI * v;
    return std::abs(x)<1.e-10 ? 1.0 : std::sin(x)/x;
}

std::vector<Kernel> kernels(double c, double step, int count, int taps) {
    std::vector<Kernel> r(count);
    double scale=std::max(step,1.);
    for (int i=0;i<count;++i) {
        double x=c+(i-(count-1)*.5)*step;
        Kernel &k=r[i];
        k.first=int(std::floor(x))+1-taps/2;
        double sum=0;
        for (int j=0;j<taps;++j) {
            double u=(k.first+j-x)/scale;
            double m=std::abs(u)<3 ? sinc(u)*sinc(u/3) : 0.;
            k.weights[j]=float(m);
            sum+=m;
        }
        for (int j=0;j<taps;++j) k.weights[j]/=float(sum);
    }
    return r;
}

extern "C" int render(const float* src, int n, uint8_t* dst, int w, int h,
                      double x,double y,double step,float low,float high) {
    int taps=int(std::ceil(3*std::max(step,1.)))*2;
    if (taps>maxTaps) return -1;
    auto xs=kernels(x,step,w,taps),ys=kernels(y,step,h,taps);
    int left=0,right=w;
    while(left<w && xs[left].first<0) ++left;
    while(right>0 && xs[right-1].first+taps>n) --right;
    // Unreconstructed pixels outside the circular FOV are zero, as in the source.
    std::vector<float> rows(w*taps,0);
    int last=ys[0].first-1;
    float gain=219.f/(high-low),base=16.5f-low*gain;
    for (int iy=0;iy<h;++iy) {
        const auto &k=ys[iy];
        const float *lines[maxTaps];
        for (int t=0;t<taps;++t) {
            int row=k.first+t;
            float* line=rows.data()+((row%taps+taps)%taps)*w;
            lines[t]=line;
            if (row<=last) continue;
            last=row;
            if (row<0 || row>=n) {
                std::fill(line,line+w,0.f);
                continue;
            }
            const float* p=src+row*n;
            if (taps==6) {
                for (int i=left;i<right;i++) {
                    const float *s=p+xs[i].first,*a=xs[i].weights;
                    line[i]=s[0]*a[0]+s[1]*a[1]+s[2]*a[2]+s[3]*a[3]+s[4]*a[4]+s[5]*a[5];
                }
            } else {
                for (int i=left;i<right;i++) {
                    float v=0;
                    for (int j=0;j<taps;j++) v+=xs[i].weights[j]*p[xs[i].first+j];
                    line[i]=v;
                }
            }
        }
        auto store=[&](int i,float v) {
            dst[iy*w+i]=uint8_t(std::clamp(base+gain*v,16.f,235.f));
        };
        auto a=k.weights;
        if(taps==6) {
            for(int i=0;i<w;i++) {
                float v=lines[0][i]*a[0]+lines[1][i]*a[1]+lines[2][i]*a[2]+
                        lines[3][i]*a[3]+lines[4][i]*a[4]+lines[5][i]*a[5];
                store(i,v);
            }
        } else {
            std::vector<float> sums(w,0.f);
            for (int j=0;j<taps;j++) {
                for (int i=0;i<w;i++) sums[i]+=lines[j][i]*a[j];
            }
            for (int i=0;i<w;i++) store(i,sums[i]);
        }
    }
    return 0;
}
