// Synchronous rest-to-rest coordinated macro moves with priority inheritance.
// No completeness or optimality claim: generalized geometric conflicts and
// finite horizon differ from standard discrete PIBT.
#include <algorithm>
#include <cmath>
#include <vector>
#include <queue>
#include <numeric>
#include <random>
#include <chrono>
#include <functional>
using namespace std;
static inline double sq(double x){return x*x;}
static inline bool hit(double x,double y,double xx,double yy,double rr){
 double dx=xx-x,dy=yy-y,w=dx*dx+dy*dy,u=w?clamp(-(x*dx+y*dy)/w,0.,1.):0.;
 return sq(x+u*dx)+sq(y+u*dy)<rr;
}
static inline double frac(double l,double vmax,double amax,int k,int len){
 if(l<1e-12)return 0.;
 double v=min(vmax,sqrt(l*amax)),tr=v/amax,cr=max(0.,(l-v*v/amax)/v),T=2*tr+cr,t=T*k/len;
 return clamp((t<tr?.5*amax*t*t:t<=tr+cr?.5*amax*tr*tr+v*(t-tr):l-.5*amax*sq(T-t))/l,0.,1.);
}
extern "C" int macro_plan(const double* xy,int nn,const int* off,const int* nb,const int*dur,
 int n,int stride,int slot,int rounds,double dt,double vmax,double amax,double radius,
 int seed,int budget_ms,int* out,long long* stats){
 auto t0=chrono::steady_clock::now();
 auto timeout=[&](){return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now()-t0).count()>=budget_ms;};
 const int fine=slot*stride;
 const double diam=2*radius+amax*dt*dt/4+1e-9,rr=sq(diam);
 vector<int> cur(n),prev(n,-1),dest(n,-1),age(n,0),order(n);iota(cur.begin(),cur.end(),0);iota(order.begin(),order.end(),0);
 vector<vector<int>> h(n,vector<int>(nn,100000000));
 for(int i=0;i<n;i++){
  priority_queue<pair<int,int>,vector<pair<int,int>>,greater<pair<int,int>>> pq;h[i][n+i]=0;pq.push({0,n+i});
  while(!pq.empty()){
   auto [d,u]=pq.top();pq.pop();if(h[i][u]!=d)continue;
   for(int e=off[u];e<off[u+1];e++)if(dur[e]<=slot){
    int v=nb[e],nc=d+1;if(nc<h[i][v]){h[i][v]=nc;pq.push({nc,v});}
   }
  }
  if(h[i][i]>=100000000)return -1;
 }
 mt19937 gen(seed);vector<double> tie(n);for(auto& x:tie)x=generate_canonical<double,32>(gen);
 long long checks=0,recursions=0,rollbacks=0,forced=0;
 auto conflict=[&](int a,int b,int c,int d){
  checks++;
  double ax=xy[2*a],ay=xy[2*a+1],bx=xy[2*b],by=xy[2*b+1],cx=xy[2*c],cy=xy[2*c+1],dx=xy[2*d],dy=xy[2*d+1];
  if(max(min(ax,bx),min(cx,dx))-min(max(ax,bx),max(cx,dx))>diam||
     max(min(ay,by),min(cy,dy))-min(max(ay,by),max(cy,dy))>diam)return false;
  double l=hypot(bx-ax,by-ay),m=hypot(dx-cx,dy-cy);
  // Bound the fine-chord separation by recursively refining coarse intervals.
  auto point=[&](int k){double f=frac(l,vmax,amax,k,fine),g=frac(m,vmax,amax,k,fine);return pair<double,double>{ax+(bx-ax)*f-cx-(dx-cx)*g,ay+(by-ay)*f-cy-(dy-cy)*g};};
  auto refine=[&](auto&& self,int lo,int hi,pair<double,double> p,pair<double,double> q)->bool{
   if(hi-lo<=1)return hit(p.first,p.second,q.first,q.second,rr);
   double err=amax*sq((hi-lo)*dt)/4+1e-8;
   if(!hit(p.first,p.second,q.first,q.second,sq(diam+err)))return false;
   if(hit(p.first,p.second,q.first,q.second,sq(max(0.,diam-err))))return true;
   int mid=(lo+hi)/2;auto x=point(mid);
   return self(self,lo,mid,p,x)||self(self,mid,hi,x,q);
  };
  return refine(refine,0,fine,point(0),point(fine));
 };
 for(int i=0;i<n;i++)out[i]=i;
 int completed=0;
 for(int step=0;step<rounds;step++){
  if(timeout())break;
  if(all_of(order.begin(),order.end(),[&](int i){return cur[i]==n+i;}))break;
  fill(dest.begin(),dest.end(),-1);vector<int> log;long long step_calls=0;
  sort(order.begin(),order.end(),[&](int a,int b){
   double pa=(cur[a]==n+a?-1:age[a])+tie[a],pb=(cur[b]==n+b?-1:age[b])+tie[b];return pa>pb;
  });
  auto undo=[&](size_t mark){while(log.size()>mark){dest[log.back()]=-1;log.pop_back();rollbacks++;}};
  function<bool(int,int)> assign=[&](int i,int depth){
   recursions++;step_calls++;
   if(timeout()||depth>16||step_calls>15000)return false;
   int u=cur[i];vector<pair<double,int>> choices;
   choices.push_back({double(h[i][u])+(u==n+i?-.5:.2),u});
   for(int e=off[u];e<off[u+1];e++)if(dur[e]<=slot){
    int v=nb[e];if(h[i][v]>=100000000)continue;
    double key=h[i][v]+(v==prev[i]?.35:0.)+0.01*generate_canonical<double,32>(gen);
    // A displaced goal robot should move away only when necessary.
    choices.push_back({key,v});
   }
   sort(choices.begin(),choices.end());
   for(auto [_,v]:choices){
    if(timeout())return false;
    bool ok=true;vector<int> blockers;
    for(int j=0;j<n;j++)if(j!=i){
     if(dest[j]>=0){if(conflict(u,v,cur[j],dest[j])){ok=false;break;}}
     else if(conflict(u,v,cur[j],cur[j]))blockers.push_back(j);
    }
    if(!ok)continue;
    size_t mark=log.size();dest[i]=v;log.push_back(i);
    for(int j:blockers)if(dest[j]<0){
     forced++;if(!assign(j,depth+1)){ok=false;break;}
    }
    if(ok)return true;
    undo(mark);
   }
   return false;
  };
  bool ok=true;
  for(int i:order)if(dest[i]<0&&!assign(i,0)){ok=false;break;}
  if(!ok)break; // no partial or invalid step is ever committed
  for(int i=0;i<n;i++){
   prev[i]=cur[i];cur[i]=dest[i];out[(step+1)*n+i]=cur[i];
   age[i]=(cur[i]==n+i)?0:age[i]+1;
  }
  completed++;
 }
 stats[0]=checks;stats[1]=recursions;stats[2]=rollbacks;stats[3]=forced;
 return completed;
}
