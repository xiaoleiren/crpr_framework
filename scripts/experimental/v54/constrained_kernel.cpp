// V54: absolute-window SIPP with exact time-indexed action exclusions.
// Absolute-window rest-to-rest fragment SIPP. Reservations exist only on their
// inclusive active intervals. Every interval is clipped at the caller's
// fragment horizon; no phantom holding outside its lifetime.
// The spatial sweep predicate follows the V48 conservative fine-grid model.
#include <algorithm>
#include <cmath>
#include <chrono>
#include <queue>
#include <vector>
#include <cstdint>
using namespace std;
struct Item{int f,t,id;bool operator<(const Item&o)const{return f!=o.f?f>o.f:t>o.t;}};
static inline double sq(double x){return x*x;}
static inline bool hit(double x,double y,double xx,double yy,double rr){
 double dx=xx-x,dy=yy-y,v=dx*dx+dy*dy;
 double t=v>0?clamp(-(x*dx+y*dy)/v,0.,1.):0.;
 return sq(x+t*dx)+sq(y+t*dy)<=rr;
}
extern "C" int constrained_plan(
 const double* xy,int n,const int* off,const int* nb,const int* dur,const uint8_t* allowed,
 int st,int goal,int cap,int stride,double dt,double vmax,double amax,double radius,
 const double* const* res,int nr,const int* begins,const int* ends,
 int wall_ms,int reverse_pref,int* out_node,int* out_tick,long long* stats,int* votes,const int* bans,int nban)
{
 auto started=chrono::steady_clock::now();
 auto timeout=[&](){return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now()-started).count()>=wall_ms;};
 long long expand=0,tests=0,broad=0,fine=0,reason=0;
 auto done=[&](int rc){stats[0]=expand;stats[1]=tests;stats[2]=broad;stats[3]=fine;stats[4]=reason;return rc;};
 const double diam=2*radius+amax*dt*dt/4+1e-9,rr=diam*diam,reach=diam+2*vmax*dt*stride+1e-8,reach2=reach*reach;
 // begins/ends relative integer bins; samples include BOTH endpoints.
 auto pos=[&](int j,int k,int a){return res[j][2*(k-begins[j]*stride)+a];};
 // Allowed mask is symmetric (room-induced graph); compute exact static duration.
 vector<int> h(n,1000000000);priority_queue<pair<int,int>,vector<pair<int,int>>,greater<pair<int,int>>> pq;
 h[goal]=0;pq.push({0,goal});
 while(!pq.empty()){
  auto [c,u]=pq.top();pq.pop();if(c!=h[u])continue;
  for(int e=off[u];e<off[u+1];e++)if(allowed[e]){
   int v=nb[e],nc=c+dur[e];if(nc<h[v]){h[v]=nc;pq.push({nc,v});}
  }
 }
 if(h[st]>cap){reason=1;return done(-1);}
 int nx=1,ny=1;
 for(int u=0;u<n;u++){nx=max(nx,1+(int)floor(xy[2*u]/reach));ny=max(ny,1+(int)floor(xy[2*u+1]/reach));}
 vector<int> head(nr?size_t(cap+1)*nx*ny:0,-1),next(size_t(cap+1)*nr,-1);
 for(int j=0;j<nr;j++)for(int t=begins[j];t<=ends[j];t++){
  int cx=clamp((int)floor(pos(j,t*stride,0)/reach),0,nx-1),cy=clamp((int)floor(pos(j,t*stride,1)/reach),0,ny-1);
  auto k=(size_t(t)*ny+cy)*nx+cx;next[size_t(t)*nr+j]=head[k];head[k]=j;
 }
 auto point=[&](double x,double y,int t,bool new_only){
  if(nr==0)return true;
  int cx=clamp((int)floor(x/reach),0,nx-1),cy=clamp((int)floor(y/reach),0,ny-1);
  for(int yy=max(0,cy-1);yy<=min(ny-1,cy+1);yy++)for(int xx=max(0,cx-1);xx<=min(nx-1,cx+1);xx++)
   for(int j=head[(size_t(t)*ny+yy)*nx+xx];j>=0;j=next[size_t(t)*nr+j]){
    if(new_only && begins[j]!=t)continue;
    if(sq(x-pos(j,t*stride,0))+sq(y-pos(j,t*stride,1))<=rr){votes[j]++;return false;}
   }
  return true;
 };
 auto free=[&](int u,int v,int depart,int bins){
  tests++;
  // Only exact action departures are forbidden. Waiting is split into
  // unit-tick actions by safe-interval construction.
  for(int i=0;i<nban;i++)if(bans[3*i]==u&&bans[3*i+1]==v&&bans[3*i+2]==depart)return false;
  if(nr==0)return true;
  int a=depart*stride,len=bins*stride;
  double x=xy[2*u],y=xy[2*u+1],dx=xy[2*v]-x,dy=xy[2*v+1]-y,l=hypot(dx,dy);
  double vel=min(vmax,sqrt(l*amax)),tr=vel/amax,cr=vel>0?max(0.,(l-vel*vel/amax)/vel):0.,T=2*tr+cr;
  auto frac=[&](int k){if(l<=1e-12)return 0.;double t=T*k/len;double ss=t<tr?.5*amax*t*t:t<=tr+cr?.5*amax*tr*tr+vel*(t-tr):l-.5*amax*sq(T-t);return clamp(ss/l,0.,1.);};
  double err=amax*sq(stride*dt)/4+1e-8,outer=sq(diam+err),inner=sq(max(0.,diam-err));
  for(int k=0;k<len;k+=stride){
   int tb=depart+k/stride;double s0=frac(k),s1=frac(k+stride),px=x+s0*dx,py=y+s0*dy,ex=x+s1*dx,ey=y+s1*dy;
   // A reservation beginning at the right endpoint was absent in the
   // preceding interval. Test the common endpoint, NOT a phantom sweep.
   if(!point(ex,ey,tb+1,true))return false;
   int cx=clamp((int)floor(px/reach),0,nx-1),cy=clamp((int)floor(py/reach),0,ny-1);
   for(int yy=max(0,cy-1);yy<=min(ny-1,cy+1);yy++)for(int xx=max(0,cx-1);xx<=min(nx-1,cx+1);xx++)
    for(int j=head[(size_t(tb)*ny+yy)*nx+xx];j>=0;j=next[size_t(tb)*nr+j]){
     broad++;double ax=px-pos(j,a+k,0),ay=py-pos(j,a+k,1);
     if(sq(ax)+sq(ay)>reach2)continue;
     // A reservation ending here occupies only the common left endpoint.
     if(ends[j]==tb){if(sq(ax)+sq(ay)<=rr){votes[j]++;return false;}continue;}
     double bx=ex-pos(j,a+k+stride,0),by=ey-pos(j,a+k+stride,1);
     if(!hit(ax,ay,bx,by,outer))continue;
     if(hit(ax,ay,bx,by,inner)){votes[j]++;return false;}
     auto refine=[&](auto&& self,int l,int r,double xx,double yy,double bx,double by)->bool{
      fine++;if(r-l<=1)return hit(xx,yy,bx,by,rr);
      double err=amax*sq((r-l)*dt)/4+1e-8;
      if(!hit(xx,yy,bx,by,sq(diam+err)))return false;
      if(hit(xx,yy,bx,by,sq(max(0.,diam-err))))return true;
      int m=(l+r)/2;double f=frac(m),mx=x+f*dx-pos(j,a+m,0),my=y+f*dy-pos(j,a+m,1);
      return self(self,l,m,xx,yy,mx,my)||self(self,m,r,mx,my,bx,by);
     };
     if(refine(refine,k,k+stride,ax,ay,bx,by)){votes[j]++;return false;}
    }
  }
  return true;
 };
 struct Interval{int lo,hi,best=1000000000;};
 struct Label{int u,t,iv,parent,dep;};
 vector<vector<Interval>> iv(n);vector<char> built(n,0);vector<Label> labels;
 auto intervals=[&](int u)->vector<Interval>&{
  if(built[u])return iv[u];built[u]=1;
  if(nr==0&&nban==0){iv[u].push_back({0,cap});return iv[u];}
  int begin=-1;
  for(int t=0;t<=cap;t++){
   if((t&31)==0&&timeout())return iv[u];
   if(begin<0){if(point(xy[2*u],xy[2*u+1],t,false))begin=t;continue;}
   if(free(u,u,t-1,1))continue;
   iv[u].push_back({begin,t-1});begin=point(xy[2*u],xy[2*u+1],t,false)?t:-1;
  }
  if(begin>=0)iv[u].push_back({begin,cap});
  return iv[u];
 };
 auto &si=intervals(st);if(timeout())return done(-2);
 if(si.empty()||si[0].lo!=0){reason=3;return done(-1);}
 auto &gi=intervals(goal);if(timeout())return done(-2);
 // Endpoint must be safe at the exact handoff, not forever after it.
 if(gi.empty()||gi.back().hi!=cap){reason=2;return done(-1);}
 priority_queue<Item> open;labels.push_back({st,0,0,-1,0});si[0].best=0;open.push({2*h[st],0,0});
 while(!open.empty()){
  auto item=open.top();open.pop();Label l=labels[item.id];
  if(iv[l.u][l.iv].best!=l.t)continue;
  expand++;if(timeout())return done(-2);
  if(l.u==goal&&iv[l.u][l.iv].hi==cap){
   vector<Label> chain;for(int q=item.id;q>=0;q=labels[q].parent)chain.push_back(labels[q]);
   reverse(chain.begin(),chain.end());
   int cnt=0;out_node[cnt]=chain[0].u;out_tick[cnt++]=0;
   for(int z=1;z<(int)chain.size();z++){
    if(chain[z].dep>chain[z-1].t){out_node[cnt]=chain[z-1].u;out_tick[cnt++]=chain[z].dep;}
    out_node[cnt]=chain[z].u;out_tick[cnt++]=chain[z].t;
   }
   if(l.t<cap){out_node[cnt]=goal;out_tick[cnt++]=cap;}
   return done(cnt);
  }
  int hi=iv[l.u][l.iv].hi;
  for(int e=off[l.u];e<off[l.u+1];e++)if(allowed[e]){
   int v=nb[e],d=dur[e];if(l.t+d+h[v]>cap)continue;
   auto &vs=intervals(v);if(timeout())return done(-2);
   for(int k=0;k<(int)vs.size();k++){
    auto &z=vs[k];int a=max(l.t,z.lo-d),b=min({hi,z.hi-d,z.best-1-d,cap-h[v]-d});
    for(int t=a;t<=b;t++){
     if((tests&255)==0&&timeout())return done(-2);
     if(!free(l.u,v,t,d))continue;
     int at=t+d;z.best=at;int id=labels.size();labels.push_back({v,at,k,item.id,t});open.push({at+2*h[v],at,id});break;
    }
   }
  }
 }
 reason=4;return done(-1);
}
// Exact conservative fine-grid relative-chord predicate on a common active
// interval (equal length arrays). No endpoint extension.
extern "C" int active_clash(const double* a,const double* b,int count,double radius){
 double rr=radius*radius;
 if(count<=0)return 0;
 double x=a[0]-b[0],y=a[1]-b[1];
 if(sq(x)+sq(y)<=rr)return 1;
 for(int k=1;k<count;k++){
  double xx=a[2*k]-b[2*k],yy=a[2*k+1]-b[2*k+1];
  if(hit(x,y,xx,yy,rr))return 1;x=xx;y=yy;
 }
 return 0;
}
