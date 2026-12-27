// Time-expanded roadmap search. Each edge is a rest-to-rest trapezoidal
// trajectory; all checks use synchronized relative linear swept intervals.
#include <algorithm>
#include <cmath>
#include <chrono>
#include <queue>
#include <vector>
#include <limits>
#include <cstdint>
#include <unordered_map>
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
 const double* const* res,int nr,const int* lengths,int wall_ms,int* out_node,int* out_time,long long* stats,int* blockers, const int* expires,int release,int use_sipp)
{
 auto started=chrono::steady_clock::now();
 auto timeout=[&](){return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now()-started).count()>=wall_ms;};
 const double diameter=2*radius+amax*dt*dt/4+1e-9,rr=diameter*diameter;
 int maxfine=cap*stride;
 long long expanded=0,tests=0,blocks=0,fine=0;
 auto done=[&](int r){stats[0]=expanded;stats[1]=tests;stats[2]=blocks;stats[3]=fine;return r;};
 auto pos=[&](int j,int k,int a){return res[j][min(lengths[j]-1,k)*2+a];};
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
   int end=lengths[j]-1;
   bool final_hit=sq(x-pos(j,end,0))+sq(y-pos(j,end,1))<rr;
   if(expires[j]>maxfine && final_hit){blockers[j]++;return done(-1);}
   if(expires[j]<=maxfine && final_hit && expires[j]>end)last_bad=max(last_bad,expires[j]-1);
   // Search backwards and stop at the first (latest) collision of this
   // reservation, omitting all time already covered by last_bad.
   for(int k=min(end,expires[j])-1;k>last_bad;k--){
    if(hit(x-pos(j,k,0),y-pos(j,k,1),x-pos(j,k+1,0),y-pos(j,k+1,1),rr)){last_bad=k;break;}
   }
 }
 // Native conservative spatio-temporal reservation broadphase. For any
 // candidate tick, only neighbouring cells can contain a potential hit.
 const double reach=diameter+2*vmax*dt*stride+1e-9,reach2=reach*reach;
 int nx=1,ny=1;
 for(int u=0;u<n;u++){nx=max(nx,1+(int)floor(xy[2*u]/reach));ny=max(ny,1+(int)floor(xy[2*u+1]/reach));}
 // Reservation points are convex combinations of graph coordinates.
 vector<int> head(nr?static_cast<size_t>(cap+1)*nx*ny:0,-1),next(static_cast<size_t>(cap+1)*nr,-1);
 for(int t=0;t<=cap;t++)for(int j=0;j<nr;j++){
  if(t*stride>=expires[j])continue;
  int cx=clamp((int)floor(pos(j,t*stride,0)/reach),0,nx-1),cy=clamp((int)floor(pos(j,t*stride,1)/reach),0,ny-1);
  auto k=(static_cast<size_t>(t)*ny+cy)*nx+cx;
  next[static_cast<size_t>(t)*nr+j]=head[k];head[k]=j;
 }
 int static_tick=0;
 for(int j=0;j<nr;j++){
   int end=expires[j]<=maxfine?expires[j]:lengths[j]-1;
   static_tick=max(static_tick,(end+stride-1)/stride);
 }
 // Once every moving reservation has ended (and every temporary one has expired),
 // all geometry is time invariant. Reuse exact segment-vs-stationary-disc checks.
 unordered_map<uint64_t,int> stationary_cache;
 auto stationary=[&](int u,int v){
   uint64_t key=(uint64_t(min(u,v))<<32)|uint32_t(max(u,v));
   auto it=stationary_cache.find(key);
   if(it!=stationary_cache.end())return it->second;
   int collision=-1;
   for(int j=0;j<nr;j++){
     if(expires[j]<=static_tick*stride)continue;
     double px=pos(j,lengths[j]-1,0),py=pos(j,lengths[j]-1,1);
     if(hit(xy[2*u]-px,xy[2*u+1]-py,xy[2*v]-px,xy[2*v+1]-py,rr)){
       collision=j;break;
     }
   }
   stationary_cache.emplace(key,collision);return collision;
 };
 auto free=[&](int u,int v,int depart,int bins){
   tests++;
   if(nr==0)return true;
   if(depart>=static_tick){
     int j=stationary(u,v);
     if(j>=0){blockers[j]++;return false;}
     return true;
   }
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

 // Safe-interval variant: an earlier rest arrival dominates later arrivals
 // in the same interval because it can wait there without collisions. Labels
 // are immutable so a later improvement cannot invalidate a child path.
 if(use_sipp && nr>0){
  struct Interval {int lo,hi,best=1000000000;};
  struct Label {int u,t,iv,parent,depart;};
  vector<vector<Interval>> iv(n);vector<char> built(n,0);vector<Label> labels;
  auto pointfree=[&](int u,int t){
    double x=xy[2*u],y=xy[2*u+1];
    int cx=clamp((int)floor(x/reach),0,nx-1),cy=clamp((int)floor(y/reach),0,ny-1);
    for(int yy=max(0,cy-1);yy<=min(ny-1,cy+1);yy++)
      for(int xx=max(0,cx-1);xx<=min(nx-1,cx+1);xx++)
       for(int j=head[(static_cast<size_t>(t)*ny+yy)*nx+xx];j>=0;j=next[static_cast<size_t>(t)*nr+j])
        if(sq(x-pos(j,t*stride,0))+sq(y-pos(j,t*stride,1))<rr){blockers[j]++;return false;}
    return true;
  };
  auto intervals=[&](int u)->vector<Interval>&{
    if(built[u])return iv[u];built[u]=1;
    int begin=-1;
    for(int t=0;t<=cap;t++){
      // Constant suffix: a single safe point and preceding wait check suffice.
      // Release is a separate time boundary, so never skip it.
      if(t>static_tick && (u!=goal||t>=release)){
        if(begin>=0){iv[u].push_back({begin,cap});begin=-1;}
        else if(stationary(u,u)<0)iv[u].push_back({t,cap});
        break;
      }
      bool safe=(u!=goal||t>=release)&&pointfree(u,t);
      if(!safe){if(begin>=0){iv[u].push_back({begin,t-1});begin=-1;}continue;}
      if(begin<0){begin=t;continue;}
      if(!free(u,u,t-1,1)){iv[u].push_back({begin,t-1});begin=t;}
    }
    if(begin>=0)iv[u].push_back({begin,cap});
    return iv[u];
  };
  auto &start_intervals=intervals(st);
  int si=-1;for(int i=0;i<(int)start_intervals.size();i++)if(start_intervals[i].lo==0){si=i;break;}
  if(si<0)return done(-1);
  priority_queue<Item> queue;
  labels.push_back({st,0,si,-1,0});iv[st][si].best=0;queue.push({2*h[st],0,0});
  while(!queue.empty()){
    auto [f,t,id]=queue.top();queue.pop();Label l=labels[id];
    if(iv[l.u][l.iv].best!=l.t)continue;
    expanded++;
    if(timeout())return done(-2);
    // Goal must be safe for all future time, including any reservations
    // longer than the planning cap. last_bad accounts for fine intervals.
    if(l.u==goal && l.t*stride>last_bad){
      vector<Label> chain;for(int q=id;q>=0;q=labels[q].parent)chain.push_back(labels[q]);reverse(chain.begin(),chain.end());
      int cnt=0;out_node[cnt]=chain[0].u;out_time[cnt++]=0;
      for(int z=1;z<(int)chain.size();z++){
        if(chain[z].depart>chain[z-1].t){out_node[cnt]=chain[z-1].u;out_time[cnt++]=chain[z].depart;}
        out_node[cnt]=chain[z].u;out_time[cnt++]=chain[z].t;
      }
      return done(cnt);
    }
    int hi=iv[l.u][l.iv].hi;
    for(int e=offsets[l.u];e<offsets[l.u+1];e++){
      int v=nb[e],d=dur[e];if(l.t+d+h[v]>cap)continue;
      auto &vs=intervals(v);
      if(timeout())return done(-2);
      for(int k=0;k<(int)vs.size();k++){
        Interval &j=vs[k];
        int a=max(l.t,j.lo-d),b=min({hi,j.hi-d,j.best-1-d,cap-h[v]-d});
        // If destination is goal, arriving before the last passing robot
        // could still be useful for traversing it, so do not prune such labels.
        for(int dep=a;dep<=b;dep++){
          if((tests&255)==0 && timeout())return done(-2);
          if(!free(l.u,v,dep,d)){
            // No later departure can clear a stationary tail obstruction.
            if(dep>=static_tick)break;
            continue;
          }
          int at=dep+d;j.best=at;
          int new_id=labels.size();labels.push_back({v,at,k,id,dep});
          queue.push({at+2*h[v],at,new_id});break;
        }
      }
    }
    // Earliest arrival in a safe interval can wait until last_bad clears.
    if(l.u==goal && hi*stride>last_bad){
      int finish=max(l.t,(last_bad+stride)/stride);
      if(finish<=hi){
        // Explicit terminal rest wait, with proven safe interval.
        vector<Label> chain;for(int q=id;q>=0;q=labels[q].parent)chain.push_back(labels[q]);reverse(chain.begin(),chain.end());
        int cnt=0;out_node[cnt]=chain[0].u;out_time[cnt++]=0;
        for(int z=1;z<(int)chain.size();z++){
          if(chain[z].depart>chain[z-1].t){out_node[cnt]=chain[z-1].u;out_time[cnt++]=chain[z].depart;}
          out_node[cnt]=chain[z].u;out_time[cnt++]=chain[z].t;
        }
        if(finish>l.t){out_node[cnt]=goal;out_time[cnt++]=finish;}
        return done(cnt);
      }
    }
  }
  return done(-1);
 }
 // Each discovered state has one parent. All paths to (node,time) have
 // identical cost and future reservation feasibility.
 if(static_cast<long long>(cap+1)*n>8000000)return done(-3);
 vector<int> parent(static_cast<size_t>(cap+1)*n,-2);
 priority_queue<Item> open;parent[st]=-1;open.push({2*h[st],0,st});
 while(!open.empty()){
   auto [f,t,u]=open.top();open.pop();expanded++;
   if((expanded&127)==0 && timeout())return done(-2);
   int state=t*n+u;
   if(u==goal && t>=release && (t*stride>last_bad)){
     vector<int> seq;for(int p=state;p>=0;p=parent[p])seq.push_back(p);
     reverse(seq.begin(),seq.end());
     for(int k=0;k<(int)seq.size();++k){out_node[k]=seq[k]%n;out_time[k]=seq[k]/n;}
     return done(seq.size());
   }
   auto push=[&](int v,int d){
     int tt=t+d;if(tt>cap||h[v]>cap-tt||(v==goal&&tt<release))return;
     int vid=tt*n+v;if(parent[vid]!=-2)return;
     if(!free(u,v,t,d))return;
     parent[vid]=state;open.push({tt+2*h[v],tt,v});
   };
   for(int e=offsets[u];e<offsets[u+1];e++)push(nb[e],dur[e]);
   push(u,1);
 }
 return done(-1);
}
extern "C" int route_conflict(const double* a,int na,const double* b,int nb,double diameter,double accel,double dt,int stride){
 if(na<1||nb<1)return 1;
 int H=max(na,nb);
 auto get=[](const double* p,int n,int k,int axis){return p[2*min(k,n-1)+axis];};
 double rr=sq(diameter),err=accel*sq(stride*dt)/4+1e-8,outer=sq(diameter+err),inner=sq(max(0.,diameter-err));
 for(int k=0;k<H-1;k+=stride){
  int u=min(k+stride,H-1);
  double x=get(a,na,k,0)-get(b,nb,k,0),y=get(a,na,k,1)-get(b,nb,k,1);
  double xx=get(a,na,u,0)-get(b,nb,u,0),yy=get(a,na,u,1)-get(b,nb,u,1);
  if(!hit(x,y,xx,yy,outer))continue;
  if(hit(x,y,xx,yy,inner))return 1;
  for(int t=k;t<u;t++){
   xx=get(a,na,t+1,0)-get(b,nb,t+1,0);yy=get(a,na,t+1,1)-get(b,nb,t+1,1);
   if(hit(x,y,xx,yy,rr))return 1;x=xx;y=yy;
  }
 }
 if(H==1)return sq(a[0]-b[0])+sq(a[1]-b[1])<rr;
 return 0;
}
