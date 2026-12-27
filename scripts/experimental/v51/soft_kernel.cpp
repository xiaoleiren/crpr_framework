// Heuristic relaxed reservation search. One label per (node,time), not
// minimum-conflict complete. Approximate swept coarse collision sets guide
// search ONLY; exact fine pair certificate determines transactional ejection.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <queue>
#include <vector>
using namespace std;
using Mask=array<uint64_t,2>;
static double sq(double x){return x*x;}
static bool hit(double x,double y,double u,double v,double rr){
 double dx=u-x,dy=v-y,d=dx*dx+dy*dy,t=d>0?clamp(-(x*dx+y*dy)/d,0.,1.):0.;
 return sq(x+t*dx)+sq(y+t*dy)<=rr;
}
static double fraction(double l,double vmax,double amax,int k,int len){
 if(l<1e-12)return 0.;
 double v=min(vmax,sqrt(l*amax)), tr=v/amax,cr=max(0.,(l-v*v/amax)/v),T=2*tr+cr,t=T*k/len;
 return clamp((t<tr?.5*amax*t*t:t<=tr+cr?.5*amax*tr*tr+v*(t-tr):l-.5*amax*sq(T-t))/l,0.,1.);
}
struct Q {double f;int id;bool operator<(const Q&o)const{return f!=o.f?f>o.f:id<o.id;}};
struct Label {int u,t,par;Mask m;double w;};
extern "C" int soft_plan(const double*xy,int n,const int*off,const int*nb,const int*dur,int st,int goal,int cap,int stride,double dt,double vmax,double amax,double radius,
 const double*const*res,int nr,const int*lengths,const double*weights,int wall_ms,double penalty,int*out_u,int*out_t,long long*stats){
 using Clock=chrono::steady_clock;auto t0=Clock::now();
 auto expired=[&](){return chrono::duration_cast<chrono::milliseconds>(Clock::now()-t0).count()>=wall_ms;};
 if(nr>128||nr<0)return -3;
 vector<int>h(n,100000000);priority_queue<pair<int,int>,vector<pair<int,int>>,greater<pair<int,int>>> dh;
 h[goal]=0;dh.push({0,goal});
 while(!dh.empty()){auto [d,u]=dh.top();dh.pop();if(d!=h[u])continue;for(int e=off[u];e<off[u+1];++e)if(d+dur[e]<h[nb[e]]){h[nb[e]]=d+dur[e];dh.push({h[nb[e]],nb[e]});}}
 if(h[st]>cap)return -1;
 double step=dt*stride,diam=2*radius+amax*dt*dt/4+1e-9,outer=sq(diam+amax*step*step/4+1e-8),reach=diam+2*vmax*step+1e-6;
 int nx=1,ny=1;for(int u=0;u<n;++u){nx=max(nx,1+(int)floor(xy[2*u]/reach));ny=max(ny,1+(int)floor(xy[2*u+1]/reach));}
 vector<int>head((size_t)(cap+1)*nx*ny,-1),next((size_t)(cap+1)*nr,-1);
 auto pos=[&](int j,int t,int z){return res[j][2*min(t*stride,lengths[j]-1)+z];};
 for(int t=0;t<=cap;++t)for(int j=0;j<nr;++j){
   int x=clamp((int)floor(pos(j,t,0)/reach),0,nx-1),y=clamp((int)floor(pos(j,t,1)/reach),0,ny-1);
   size_t k=((size_t)t*ny+y)*nx+x;next[(size_t)t*nr+j]=head[k];head[k]=j;
 }
 auto add=[&](Mask&m,double&w,int j){uint64_t b=uint64_t(1)<<(j%64);if(!(m[j/64]&b)){m[j/64]|=b;w+=weights[j];}};
 auto seg=[&](double x,double y,double X,double Y,int t,Mask&m,double&w){
   int a=clamp((int)floor(x/reach),0,nx-1),b=clamp((int)floor(y/reach),0,ny-1);
   for(int yy=max(0,b-1);yy<=min(ny-1,b+1);++yy)for(int xx=max(0,a-1);xx<=min(nx-1,a+1);++xx)
     for(int j=head[((size_t)t*ny+yy)*nx+xx];j>=0;j=next[(size_t)t*nr+j]){
       if(m[j/64]&(uint64_t(1)<<(j%64)))continue;
       if(hit(x-pos(j,t,0),y-pos(j,t,1),X-pos(j,t+1,0),Y-pos(j,t+1,1),outer))add(m,w,j);
     }
 };
 // A terminal reservation persists through the common horizon. Count goal
 // occupancy conflicts in the tentative objective, including final positions.
 vector<Mask>tail(cap+1,Mask{0,0});vector<double>tailw(cap+1,0.);
 for(int j=0;j<nr;++j)if(sq(xy[2*goal]-pos(j,cap,0))+sq(xy[2*goal+1]-pos(j,cap,1))<=outer)add(tail[cap],tailw[cap],j);
 for(int t=cap-1;t>=0;--t){tail[t]=tail[t+1];tailw[t]=tailw[t+1];seg(xy[2*goal],xy[2*goal+1],xy[2*goal],xy[2*goal+1],t,tail[t],tailw[t]);}
 vector<int>best((size_t)n*(cap+1),-1);vector<Label>labels;priority_queue<Q>q;
 auto key=[&](int u,int t){return (size_t)u*(cap+1)+t;};
 auto push=[&](int u,int t,int par,Mask m,double w){
   auto k=key(u,t);int j=best[k];if(j>=0&&labels[j].w<=w+1e-12)return;
   int id=labels.size();labels.push_back({u,t,par,m,w});best[k]=id;
   double z=w;if(u==goal)for(int j=0;j<nr;++j)if((tail[t][j/64]&(uint64_t(1)<<(j%64)))&&!(m[j/64]&(uint64_t(1)<<(j%64))))z+=weights[j];
   q.push({t+1.6*h[u]+penalty*z,id});
 };
 push(st,0,-1,Mask{0,0},0.);
 long long expanded=0,edges=0;
 while(!q.empty()){
   if(expired()){stats[0]=expanded;stats[1]=edges;return -2;}
   int id=q.top().id;q.pop();Label l=labels[id];if(best[key(l.u,l.t)]!=id)continue;expanded++;
   if(l.u==goal){vector<int>chain;for(int j=id;j>=0;j=labels[j].par)chain.push_back(j);reverse(chain.begin(),chain.end());
     int m=0;for(int j:chain){out_u[m]=labels[j].u;out_t[m++]=labels[j].t;}stats[0]=expanded;stats[1]=edges;return m;}
   for(int e=off[l.u]-1;e<off[l.u+1];++e){
     int v=e<off[l.u]?l.u:nb[e],d=e<off[l.u]?1:dur[e],nt=l.t+d;
     if(nt+h[v]>cap)continue;
     Mask m=l.m;double w=l.w;int b=best[key(v,nt)];if(b>=0&&labels[b].w<=w+1e-12)continue;
     double x=xy[2*l.u],y=xy[2*l.u+1],dx=xy[2*v]-x,dy=xy[2*v+1]-y,L=hypot(dx,dy),f=0.;
     for(int k=0;k<d;++k){double g=fraction(L,vmax,amax,k+1,d);seg(x+f*dx,y+f*dy,x+g*dx,y+g*dy,l.t+k,m,w);f=g;}
     ++edges;push(v,nt,id,m,w);
     if((edges&127)==0&&expired()){stats[0]=expanded;stats[1]=edges;return -2;}
   }
 }
 stats[0]=expanded;stats[1]=edges;return -1;
}
