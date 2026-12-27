// V47 exploratory asynchronous event/transaction planner.
// Each robot executes its own minimal-duration rest-to-rest primitive.
// A transaction is checked through the end of the longest new/active move,
// including stationary tails. Robots at goals may be temporary blockers.
// No completeness claim. Same spatial clearance and fine swept bound as V46.
#include <algorithm>
#include <cmath>
#include <vector>
#include <queue>
#include <numeric>
#include <random>
#include <chrono>
#include <functional>
#include <unordered_map>
#include <cstdint>
using namespace std;
static inline double sq(double x){return x*x;}
static inline bool hit(double x,double y,double xx,double yy,double rr){
 double dx=xx-x,dy=yy-y,w=dx*dx+dy*dy,u=w?clamp(-(x*dx+y*dy)/w,0.,1.):0.;
 return sq(x+u*dx)+sq(y+u*dy)<rr;
}
struct Move {int a,b,t,d;};
struct Key{int a,b,c,e,d,f,delta;bool operator==(const Key&o)const{return a==o.a&&b==o.b&&c==o.c&&e==o.e&&d==o.d&&f==o.f&&delta==o.delta;}};
struct Hash{size_t operator()(const Key&k)const{size_t h=0x9e3779b9;for(int x:{k.a,k.b,k.c,k.e,k.d,k.f,k.delta})h=(h^uint32_t(x))*1099511628211ULL;return h;}};
extern "C" int event_plan(const double*xy,int nn,const int*off,const int*nb,const int*dur,
 int n,int stride,int cap,double dt,double vmax,double amax,double radius,
 int seed,int budget_ms,int mode,const double*gates,int ng,int* out_nodes,int* out_ticks,int*counts,long long*stats){
 auto started=chrono::steady_clock::now();
 auto timeout=[&](){return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now()-started).count()>=budget_ms;};
 const double diam=2*radius+amax*dt*dt/4+1e-9,rr=sq(diam);
 const int INF=100000000;
 vector<vector<int>> h(n,vector<int>(nn,INF));
 for(int i=0;i<n;i++){
  priority_queue<pair<int,int>,vector<pair<int,int>>,greater<pair<int,int>>> pq;h[i][n+i]=0;pq.push({0,n+i});
  while(!pq.empty()){auto [d,u]=pq.top();pq.pop();if(d!=h[i][u])continue;for(int e=off[u];e<off[u+1];e++){
   int v=nb[e],nc=d+dur[e];if(nc<h[i][v]){h[i][v]=nc;pq.push({nc,v});}
  }}if(h[i][i]>=INF)return -1;
 }
 long long checks=0,cachehits=0,tries=0,forced=0,rollbacks=0,events=0,commits=0,rejected=0,displaced=0,maxgoals=0,gatevotes=0;
 unordered_map<Key,bool,Hash> cache;cache.reserve(150000);
 auto position=[&](const Move&m,int k){
  double a=xy[2*m.a],b=xy[2*m.a+1],dx=xy[2*m.b]-a,dy=xy[2*m.b+1]-b,l=hypot(dx,dy);
  if(l<1e-12||m.d==0)return pair<double,double>{a,b};
  double v=min(vmax,sqrt(l*amax)),tr=v/amax,cr=max(0.,(l-v*v/amax)/v),T=2*tr+cr;
  double t=T*clamp(double(k-m.t*stride)/(m.d*stride),0.,1.);
  double f=clamp((t<tr?.5*amax*t*t:t<=tr+cr?.5*amax*tr*tr+v*(t-tr):l-.5*amax*sq(T-t))/l,0.,1.);
  return pair<double,double>{a+dx*f,b+dy*f};
 };
 // Proposed moves always start at current event time. Other moves can
 // already be in flight. Only relative start offset matters for caching.
 auto collision=[&](const Move&a,const Move&b){
  checks++;
  for(int q=0;q<2;q++){
   double lo=max(min(xy[2*a.a+q],xy[2*a.b+q]),min(xy[2*b.a+q],xy[2*b.b+q]));
   double hi=min(max(xy[2*a.a+q],xy[2*a.b+q]),max(xy[2*b.a+q],xy[2*b.b+q]));
   if(lo-hi>diam)return false;
  }
  Key key{a.a,a.b,b.a,b.b,a.d,b.d,b.t-a.t};
  auto it=cache.find(key);if(it!=cache.end()){cachehits++;return it->second;}
  auto p=[&](int t){auto x=position(a,t),y=position(b,t);return pair<double,double>{x.first-y.first,x.second-y.second};};
  int lo=max(a.t,b.t)*stride,hi=max(a.t+a.d,b.t+b.d)*stride;
  auto refine=[&](auto&& self,int l,int r,pair<double,double>u,pair<double,double>v)->bool{
   if(r-l<=1)return hit(u.first,u.second,v.first,v.second,rr);
   double err=amax*sq((r-l)*dt)/4+1e-8;
   if(!hit(u.first,u.second,v.first,v.second,sq(diam+err)))return false;
   // Only the outer rejection is used; all ambiguous blocks reach a fine
   // interval. This avoids relying on a collision-positive coarse bound.
   int m=(l+r)/2;auto z=p(m);
   return self(self,l,m,u,z)||self(self,m,r,z,v);
  };
  bool value=refine(refine,lo,hi,p(lo),p(hi));
  if(cache.size()>300000)cache.clear();cache.emplace(key,value);return value;
 };
 vector<Move> cur(n);vector<int> prev(n,-1),age(n,0),order(n),last_move(n,-100);
 vector<vector<int>> visits(n,vector<int>(nn,0));
 vector<vector<pair<int,int>>> paths(n);
 for(int i=0;i<n;i++){cur[i]={i,i,0,0};paths[i].push_back({i,0});visits[i][i]=1;}
 for(int i=0;i<n;i++)for(int j=0;j<i;j++)if(collision(cur[i],cur[j]))return -2;
 mt19937 rng(seed);auto noise=[&](){return generate_canonical<double,32>(rng);};
 int t=0,found=0,besttick=0;
 auto active=[&](int i){return cur[i].d>0;};
 auto crossing=[&](int a,int b,int j){
   int q=int(gates[4*j]);double x=gates[4*j+1],u=xy[2*a+q],v=xy[2*b+q];
   if((u<x&&v>=x)||(u>=x&&v<x)){
    double k=(x-u)/(v-u),y=xy[2*a+1-q]+k*(xy[2*b+1-q]-xy[2*a+1-q]);
    if(y>=gates[4*j+2]&&y<=gates[4*j+3])return v>u?1:-1;
   }return 0;
 };
 int stuck=0;double last_h=1e100;vector<int> phase(ng,0),phase_start(ng,0);
 while(t<=cap&&!timeout()){
  for(int i=0;i<n;i++)if(active(i)&&cur[i].t+cur[i].d<=t){prev[i]=cur[i].a;int b=cur[i].b;cur[i]={b,b,t,0};visits[i][b]++;age[i]=0;}
  int ngood=0;double sumh=0;
  for(int i=0;i<n;i++){ngood+=!active(i)&&cur[i].a==n+i;sumh+=h[i][cur[i].b];}
  if(ngood>maxgoals){maxgoals=ngood;besttick=t;}
  if(ngood==n){found=1;break;}if(t==cap)break;
  events++;stuck=sumh<last_h?0:stuck+1;last_h=min(last_h,sumh);
  // Dynamic demand-based gate preference. This is optional search
  // guidance, never a hard geometry constraint or a safety certificate.
  vector<int> dir(ng,0);
  if(mode>0)for(int j=0;j<ng;j++){
   double demand=0,plus=0,minus=0;int q=int(gates[4*j]);double x=gates[4*j+1];int moving=0;
   for(int i=0;i<n;i++){
    if(active(i)){int c=crossing(cur[i].a,cur[i].b,j);if(c){demand+=c*8.;moving=c;}continue;}
    double u=xy[2*cur[i].a+q],v=xy[2*(n+i)+q];
    if((u<x)==(v<x))continue;double d=abs(x-u);
    if(d<5.){double w=(1+min(age[i],30)*.10)/(1+d);if(v>u)plus+=w;else minus+=w;demand+=(v>u?1.:-1.)*w;}
   }
   dir[j]=(demand>0.01)-(demand<-.01);
   if(mode==2){
    // Hysteretic admission token. A new direction is released only
    // when no crossing action is in flight; demand/age determines
    // the first batch, and a bounded opposite-demand service interval
    // prevents a fixed one-way ordering. Outside a core gate, opposing
    // root traffic is held back from entering the approach queue.
    int period=max(1,int(ceil(4./(stride*dt))));
    if(moving){phase[j]=moving;}
    else if(!phase[j]){phase[j]=dir[j];phase_start[j]=t;}
    else if((phase[j]>0?minus:plus)>0.01 &&
        ((t-phase_start[j]>=period)|| (phase[j]>0?plus:minus)<.01)){
      phase[j]=-phase[j];phase_start[j]=t;
    }
    dir[j]=phase[j];
   }
  }
  iota(order.begin(),order.end(),0);vector<double> priority(n);
  for(int i=0;i<n;i++){
   if(active(i)||cur[i].a==n+i){priority[i]=-1e9;continue;}
   double hh=h[i][cur[i].a];
   priority[i]=hh+age[i]*.9+noise()*1.5;
   if(mode>0)for(int j=0;j<ng;j++){int q=int(gates[4*j]);double u=xy[2*cur[i].a+q],v=xy[2*(n+i)+q],x=gates[4*j+1];
     if((u<x)!=(v<x)&&abs(u-x)<4.&&dir[j])priority[i]+=(v>u?1:-1)==dir[j]?6.:-6.;}
  }
  sort(order.begin(),order.end(),[&](int a,int b){return priority[a]>priority[b];});
  vector<int> log;int calls=0;
  auto undo=[&](size_t mark){while(log.size()>mark){int i=log.back();int a=cur[i].a;cur[i]={a,a,t,0};log.pop_back();rollbacks++;}};
  function<bool(int,int)> assign=[&](int i,int depth){
   tries++;calls++;if(timeout()||depth>5||calls>65)return false;
   if(active(i))return true;
   int u=cur[i].a;vector<pair<double,int>> choices;
   for(int e=off[u];e<off[u+1];e++){
    int w=nb[e],d=dur[e];if(w==u||t+d>cap||h[i][w]>=INF||t+d+h[i][w]>cap)continue;
    // Independent goals do not wander unless requested as blockers.
    // After a long plateau allow modest detours/retreats.
    if(depth==0&&h[i][w]>h[i][u]+(stuck>7?6:1))continue;
    double score=h[i][w]+.35*d+(w==prev[i]?3.:0.)+min(visits[i][w],8)*1.3+noise()*.40;
    bool allowed=true;
    if(mode>0)for(int j=0;j<ng;j++){
     int c=crossing(u,w,j);if(c&&dir[j]&&c!=dir[j]){
      score+=10;gatevotes++;
      if(mode==2 && abs(xy[2*u+int(gates[4*j])]-gates[4*j+1])>.55){allowed=false;break;}
     }
     if(mode==2&&depth==0&&dir[j]){
      int q=int(gates[4*j]);double x=gates[4*j+1],a=xy[2*u+q],b=xy[2*w+q],g=xy[2*(n+i)+q];
      if((a<x)!=(g<x) && (g>a?1:-1)!=dir[j] && abs(a-x)<2.&&abs(a-x)>.65&&abs(b-x)<abs(a-x)-.10){allowed=false;gatevotes++;break;}
     }
    }
    if(!allowed)continue;
    choices.push_back({score,e});
   }
   sort(choices.begin(),choices.end());
   for(auto [sc,e]:choices){
    if(timeout())return false;int w=nb[e],d=dur[e];Move m{u,w,t,d};
    vector<int> blockers;bool ok=true;
    for(int j=0;j<n;j++)if(j!=i){
     Move other=cur[j];if(!active(j))other.t=t;
     if(!collision(m,other))continue;
     if(active(j)){ok=false;break;}blockers.push_back(j);
    }
    if(!ok){rejected++;continue;}
    size_t mark=log.size();cur[i]=m;log.push_back(i);
    for(int j:blockers){
     Move other=cur[j];if(!active(j))other.t=t;
     if(!collision(m,other))continue;
     if(active(j)){ok=false;break;}
     forced++;if(!assign(j,depth+1)){ok=false;break;}
    }
    if(ok)return true;
    undo(mark);
   }return false;
  };
  for(int i:order){
   if(timeout())break;
   if(active(i)||cur[i].a==n+i)continue;
   calls=0;size_t mark=log.size();
   if(!assign(i,0))undo(mark);
  }
  // Defensive check (including previously active trajectories) before
  // serializing a batch. Current active pairs were certified before.
  bool safe=true;
  for(int i:log)for(int j=0;j<n;j++)if(i!=j){
   Move b=cur[j];if(!active(j))b.t=t;
   if(collision(cur[i],b)){safe=false;break;}
  }
  if(!safe){undo(0);rejected++;}
  for(int i:log){
   Move m=cur[i];auto &p=paths[i];if(p.back().second<t)p.push_back({m.a,t});
   p.push_back({m.b,t+m.d});commits++;last_move[i]=t;displaced+=m.a==n+i;
  }
  int next=cap+1;for(int i=0;i<n;i++)if(active(i))next=min(next,cur[i].t+cur[i].d);
  if(next>cap){
   // No action in flight: bounded retries at same time with changed
   // tie breaks and relaxed progress score. No fake elapsed motion.
   if(mode==2&&stuck%6==5)for(int j=0;j<ng;j++)phase[j]=-phase[j];if(stuck>18)break;continue;
  }
  for(int i=0;i<n;i++)if(!active(i)&&cur[i].a!=n+i)age[i]+=next-t;
  t=next;
 }
 for(int i=0;i<n;i++){
  auto &p=paths[i];if(p.size()==1)p.push_back({p[0].first,max(1,t)});
  counts[i]=min(int(p.size()),cap+1);
  for(int j=0;j<counts[i];j++){out_nodes[i*(cap+1)+j]=p[j].first;out_ticks[i*(cap+1)+j]=p[j].second;}
 }
 stats[0]=checks;stats[1]=cachehits;stats[2]=tries;stats[3]=forced;stats[4]=rollbacks;stats[5]=events;stats[6]=commits;stats[7]=rejected;stats[8]=displaced;stats[9]=maxgoals;stats[10]=besttick;stats[11]=found;stats[12]=gatevotes;
 return found;
}
