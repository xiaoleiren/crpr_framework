#include <algorithm>
#include <cmath>
using namespace std;
static inline double sq(double x){return x*x;}
static inline double frac(double l,double vmax,double amax,int k,int len){
 if(l<1e-12)return 0.;double v=min(vmax,sqrt(l*amax)),tr=v/amax,cr=max(0.,(l-v*v/amax)/v),T=2*tr+cr,t=T*k/len;
 return clamp((t<tr?.5*amax*t*t:t<=tr+cr?.5*amax*tr*tr+v*(t-tr):l-.5*amax*sq(T-t))/l,0.,1.);
}
static inline bool hit(double x,double y,double X,double Y,double rr){double dx=X-x,dy=Y-y,w=dx*dx+dy*dy,t=w?clamp(-(x*dx+y*dy)/w,0.,1.):0.;return sq(x+t*dx)+sq(y+t*dy)<=rr;}
extern "C" int joint_shortcut_safe(const double* a,const double* b,int n,int ticks,double dt,double vmax,double amax,double rad){
 double diameter=2*rad+amax*dt*dt/4+1e-9,rr=sq(diameter);
 for(int i=0;i<n;i++)for(int j=0;j<i;j++){
  double ax=a[2*i],ay=a[2*i+1],bx=b[2*i],by=b[2*i+1],cx=a[2*j],cy=a[2*j+1],dx=b[2*j],dy=b[2*j+1];
  if(max(min(ax,bx),min(cx,dx))-min(max(ax,bx),max(cx,dx))>diameter||max(min(ay,by),min(cy,dy))-min(max(ay,by),max(cy,dy))>diameter)continue;
  double l=hypot(bx-ax,by-ay),m=hypot(dx-cx,dy-cy);
  auto q=[&](int k){double f=frac(l,vmax,amax,k,ticks),g=frac(m,vmax,amax,k,ticks);return pair<double,double>{ax+(bx-ax)*f-cx-(dx-cx)*g,ay+(by-ay)*f-cy-(dy-cy)*g};};
  auto refine=[&](auto&& self,int lo,int hi,pair<double,double> p,pair<double,double> s)->bool{
   if(hi-lo<=1)return hit(p.first,p.second,s.first,s.second,rr);
   double err=amax*sq((hi-lo)*dt)/4+1e-8;
   if(!hit(p.first,p.second,s.first,s.second,sq(diameter+err)))return false;
   if(hit(p.first,p.second,s.first,s.second,sq(max(0.,diameter-err))))return true;
   int mid=(lo+hi)/2;auto z=q(mid);return self(self,lo,mid,p,z)||self(self,mid,hi,z,s);
  };
  if(refine(refine,0,ticks,q(0),q(ticks)))return 0;
 }
 return 1;
}
