#include <cmath>
#include <algorithm>
// Parallel-ray integral along the dominant axis with linear transverse interpolation.
extern "C" void project(const float *im, int side, double *angles, int views, double axis, float *sino,int bins) {
    double mid=(side-1)*0.5;
    #pragma omp parallel for schedule(dynamic)
    for(int view=0;view<views;view++){
        double c=std::cos(angles[view]),s=-std::sin(angles[view]);
        bool bycol=std::abs(s)>std::abs(c);
        double slope=bycol?-c/s:-s/c;
        double scale=bycol?1/s:1/c;
        for(int j=0;j<bins;j++){
            double total=0;
            double offset=mid+(j-axis)*scale-mid*slope;
            for(int i=0;i<side;i++){
                double p=offset+i*slope;
                if(p<0||p>=side-1)continue;
                int k=int(p);
                int ix=bycol?k*side+i:i*side+k;
                double a=im[ix],b=im[ix+(bycol?side:1)];
                total+=a+(b-a)*(p-k);
            }
            sino[view*bins+j]=total*std::abs(scale)*.000864;
        }
    }
}
