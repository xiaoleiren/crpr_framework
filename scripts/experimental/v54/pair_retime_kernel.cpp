// Exact earliest joint finish on TWO fixed primitive sequences. A state is
// the pair of cumulative movement ticks; waits only at rest-to-rest seams.
// Simultaneous idle waits never improve feasibility in this time-invariant
// subproblem. Dynamic-programming order is topological, no heuristic cutoff.
#include <vector>
#include <cmath>
#include <algorithm>
#include <cstdint>
using namespace std;
static inline double sq(double x){return x*x;}
static inline bool hit(double x,double y,double xx,double yy,double rr){
 double dx=xx-x,dy=yy-y,v=dx*dx+dy*dy;
 double t=v>0?clamp(-(x*dx+y*dy)/v,0.,1.):0.;
 return sq(x+t*dx)+sq(y+t*dy)<=rr;
}
extern "C" int pair_earliest(const double*a,const uint8_t*wa,int na,
 const double*b,const uint8_t*wb,int nb,int stride,double diam,double vmax,double tick){
 const double rr=diam*diam,reach=sq(diam+2*vmax*tick+1e-8);
 const int INF=1000000000,W=nb+1;
 vector<int> D(size_t(na+1)*W,INF);D[0]=0;
 for(int i=0;i<=na;i++)for(int j=0;j<=nb;j++){
  int t=D[size_t(i)*W+j];if(t==INF)continue;
  if(i==na&&j==nb)return t;
  const double*x=a+2*i*stride,*y=b+2*j*stride;
  for(int di=0;di<=1;di++)for(int dj=0;dj<=1;dj++){
   if(!di&&!dj)continue;
   if((di&&i==na)||(!di&&!wa[i])||(dj&&j==nb)||(!dj&&!wb[j]))continue;
   int&z=D[size_t(i+di)*W+j+dj];if(z<=t+1)continue;
   double dx=x[0]-y[0],dy=x[1]-y[1];bool bad=false;
   if(sq(dx)+sq(dy)<=reach){
    for(int k=1;k<=stride;k++){
     double xx=x[2*k*di]-y[2*k*dj],yy=x[2*k*di+1]-y[2*k*dj+1];
     if(hit(dx,dy,xx,yy,rr)){bad=true;break;}
     dx=xx;dy=yy;
    }
   }
   if(!bad)z=t+1;
  }
 }
 return -1;
}
