// Time-expanded roadmap search. Each edge is a rest-to-rest trapezoidal
// trajectory; all checks use synchronized relative linear swept intervals.
#include <algorithm>
#include <cmath>
#include <chrono>
#include <queue>
#include <vector>
#include <limits>
#include <cstdint>
using namespace std;
struct Item {int f,g,x; bool operator<(const Item&o)const {return f!=o.f?f>o.f:g<o.g;}};
static inline double sq(double x){return x*x;}
static inline bool hit(double x,double y,double xx,double yy,double rr){
 double dx=xx-x,dy=yy-y,v=dx*dx+dy*dy;
 double u=v>0?clamp(-(x*dx+y*dy)/v,0.,1.):0.;
 return sq(x+u*dx)+sq(y+u*dy)<rr;
}
static inline double fraction(double l,double vmax,double amax,int k,int len){
 if(l<=1e-12)return 0.;
 double v=min(vmax,sqrt(l*amax)), tr=v/amax, cruise=max(0.,(l-v*v/amax)/v),T=2*tr+cruise;
 double t=T*k/len;
 double s=t<tr?0.5*amax*t*t:t<=tr+cruise?0.5*amax*tr*tr+v*(t-tr):l-0.5*amax*sq(T-t);
 return clamp(s/l,0.,1.);
}
extern "C" int roadmap_plan(
 const double* xy,int n,const int* offsets,const int* nb,const int* dur,
 int st,int goal,int cap,int stride,double dt,double vmax,double amax,double radius,
 const double* res,int nr,int rlen,int wall_ms,int* out_node,int* out_time,long long* stats,int* blockers)
{
 auto started=chrono::steady_clock::now();
 auto timeout=[&](){return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now()-started).count()>=wall_ms;};
 const double diameter=2*radius-1e-12,rr=diameter*diameter;
 int maxfine=cap*stride;
 long long expanded=0,tests=0,blocks=0,fine=0;
 auto done=[&](int r){stats[0]=expanded;stats[1]=tests;stats[2]=blocks;stats[3]=fine;return r;};
 auto pos=[&](int j,int k,int a){return res[(static_cast<long long>(j)*rlen+min(rlen-1,k))*2+a];};
 // Exact static lower bound in time bins; graph symmetric.
 vector<int> h(n,1000000000);priority_queue<pair<int,int>,vector<pair<int,int>>,greater<pair<int,int>>> pq;
 h[goal]=0;pq.push({0,goal});
 while(!pq.empty()){
   auto [c,u]=pq.top();pq.pop();if(c!=h[u])continue;
   for(int e=offsets[u];e<offsets[u+1];++e){int v=nb[e],nc=c+dur[e];if(nc<h[v]){h[v]=nc;pq.push({nc,v});}}
 }
 if(h[st]>cap)return done(-1);
 // Earliest time at which goal can remain occupied until all reservations end.
 int last_bad=-1;
 for(int j=0;j<nr;j++){
   double x=xy[2*goal],y=xy[2*goal+1];
   for(int k=0;k<rlen-1;k++)if(hit(x-pos(j,k,0),y-pos(j,k,1),x-pos(j,k+1,0),y-pos(j,k+1,1),rr))last_bad=max(last_bad,k);
   if(sq(x-pos(j,rlen-1,0))+sq(y-pos(j,rlen-1,1))<rr)return done(-1);
 }
 // Native conservative spatio-temporal reservation broadphase. For any
 // candidate tick, only neighbouring cells can contain a potential hit.
 const double reach=diameter+2*vmax*dt*stride+1e-9,reach2=reach*reach;
 int nx=1,ny=1;
 for(int u=0;u<n;u++){nx=max(nx,1+(int)floor(xy[2*u]/reach));ny=max(ny,1+(int)floor(xy[2*u+1]/reach));}
 // Reservation points are convex combinations of graph coordinates.
 vector<int> head(nr?static_cast<size_t>(cap+1)*nx*ny:0,-1),next(static_cast<size_t>(cap+1)*nr,-1);
 for(int t=0;t<=cap;t++)for(int j=0;j<nr;j++){
  int cx=clamp((int)floor(pos(j,t*stride,0)/reach),0,nx-1),cy=clamp((int)floor(pos(j,t*stride,1)/reach),0,ny-1);
  auto k=(static_cast<size_t>(t)*ny+cy)*nx+cx;
  next[static_cast<size_t>(t)*nr+j]=head[k];head[k]=j;
 }
 auto free=[&](int u,int v,int depart,int bins){
   tests++;
   if(nr==0)return true;
   int a=depart*stride,len=bins*stride;
   double x=xy[2*u],y=xy[2*u+1],dx=xy[2*v]-x,dy=xy[2*v+1]-y,l=hypot(dx,dy);
   double vel=min(vmax,sqrt(l*amax)),tr=vel/amax,cr=vel>0?max(0.,(l-vel*vel/amax)/vel):0.,T=2*tr+cr;
   auto frac=[&](int k){if(l<=1e-12)return 0.;double t=T*k/len;
     double ss=t<tr?.5*amax*t*t:t<=tr+cr?.5*amax*tr*tr+vel*(t-tr):l-.5*amax*sq(T-t);return clamp(ss/l,0.,1.);};
   // Relative deviation from the endpoint chord is at most
   // 2*a_max*(stride*dt)^2/8 for this bounded-second-difference model.
   // Conservative guard: ambiguous cases always use exact fine intervals.
   double err=amax*sq(stride*dt)/4+1e-8,outer=sq(diameter+err),inner=sq(max(0.,diameter-err));
   // For all reservations, conservative block test using speed bound at
   // interval beginning. Exact swept check only if needed.
   for(int k=0;k<len;k+=stride){
     double s0=frac(k),s1=frac(min(k+stride,len)),px=x+s0*dx,py=y+s0*dy,ex=x+s1*dx,ey=y+s1*dy;
     int cx=clamp((int)floor(px/reach),0,nx-1),cy=clamp((int)floor(py/reach),0,ny-1),tb=depart+k/stride;
     for(int yy=max(0,cy-1);yy<=min(ny-1,cy+1);yy++)
      for(int xx=max(0,cx-1);xx<=min(nx-1,cx+1);xx++)
       for(int j=head[(static_cast<size_t>(tb)*ny+yy)*nx+xx];j>=0;j=next[static_cast<size_t>(tb)*nr+j]){
       blocks++;
       double qx=px-pos(j,a+k,0),qy=py-pos(j,a+k,1);
       if(sq(qx)+sq(qy)>reach2)continue;
       double qex=ex-pos(j,a+min(k+stride,len),0),qey=ey-pos(j,a+min(k+stride,len),1);
       if(!hit(qx,qy,qex,qey,outer))continue;
       if(hit(qx,qy,qex,qey,inner)){blockers[j]++;return false;}
       for(int t=k;t<min(k+stride,len);t++){
         fine++;
         double s1=frac(t+1);
         double qxx=x+s1*dx-pos(j,a+t+1,0),qyy=y+s1*dy-pos(j,a+t+1,1);
         if(hit(qx,qy,qxx,qyy,rr)){blockers[j]++;return false;}
         qx=qxx;qy=qyy;
       }
     }
   }
   return true;
 };
 // Each discovered state has one parent. All paths to (node,time) have
 // identical cost and future reservation feasibility.
 if(static_cast<long long>(cap+1)*n>8000000)return done(-3);
 vector<int> parent(static_cast<size_t>(cap+1)*n,-2);
 priority_queue<Item> open;parent[st]=-1;open.push({2*h[st],0,st});
 while(!open.empty()){
   auto [f,t,u]=open.top();open.pop();expanded++;
   if((expanded&127)==0 && timeout())return done(-2);
   int state=t*n+u;
   if(u==goal && (t*stride>last_bad)){
     vector<int> seq;for(int p=state;p>=0;p=parent[p])seq.push_back(p);
     reverse(seq.begin(),seq.end());
     for(int k=0;k<(int)seq.size();++k){out_node[k]=seq[k]%n;out_time[k]=seq[k]/n;}
     return done(seq.size());
   }
   auto push=[&](int v,int d){
     int tt=t+d;if(tt>cap||h[v]>cap-tt)return;
     int vid=tt*n+v;if(parent[vid]!=-2)return;
     if(!free(u,v,t,d))return;
     parent[vid]=state;open.push({tt+2*h[v],tt,v});
   };
   for(int e=offsets[u];e<offsets[u+1];e++)push(nb[e],dur[e]);
   push(u,1);
 }
 return done(-1);
}
