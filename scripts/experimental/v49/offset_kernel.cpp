// Conservative forbidden integer departure offsets; each primitive is sampled
// with the same chord-inflation certificate as the independent V47 verifier.
#include <algorithm>
#include <cmath>
#include <cstdint>
extern "C" void forbidden_offsets(const double* xy,const int* off,const int* d,
 const int* pairs,int np,int stride,int width,double radius,uint8_t* mask){
 const double rr=radius*radius;
 for(int p=0;p<np;++p){
  int a=pairs[2*p],b=pairs[2*p+1];
  for(int delta=-d[b];delta<=d[a];++delta){
   int shift=delta*stride,l=std::max(0,shift),u=std::min(d[a]*stride,d[b]*stride+shift);
   const double* A=xy+2*(off[a]+l);const double* B=xy+2*(off[b]+l-shift);
   double x=A[0]-B[0],y=A[1]-B[1];bool hit=x*x+y*y<=rr;
   for(int k=l;k<u&&!hit;++k){
    A+=2;B+=2;double X=A[0]-B[0],Y=A[1]-B[1],vx=X-x,vy=Y-y,vv=vx*vx+vy*vy;
    double t=vv>0?std::clamp(-(x*vx+y*vy)/vv,0.,1.):0.;
    double hx=x+t*vx,hy=y+t*vy;hit=hx*hx+hy*hy<=rr;x=X;y=Y;
   }
   if(hit)mask[p*width+delta+width/2]=1;
  }
 }
}
