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
 return sq(x+u*dx)+sq(y+u*dy)<=rr;
}
struct Move {int a,b,t,d;};
struct Key{int a,b,c,e,d,f,delta;bool operator==(const Key&o)const{return a==o.a&&b==o.b&&c==o.c&&e==o.e&&d==o.d&&f==o.f&&delta==o.delta;}};
struct Hash{size_t operator()(const Key&k)const{size_t h=0x9e3779b9;for(int x:{k.a,k.b,k.c,k.e,k.d,k.f,k.delta})h=(h^uint32_t(x))*1099511628211ULL;return h;}};

// event rows: owner, entry, exit, duration, gate, sign, nominal, latest,
// predecessor in fixed owner order, phase (direction run), earliest.
struct Event{int owner,u,v,d,g,sg,t,hi,pred,phase,lo;};
struct State{
 vector<Move> cur;
 vector<int> stage,actual,prev,age,vis;
 vector<vector<pair<int,int>>> paths;
};
extern "C" int rolling_plan(const double*xy,int nn,const int*off,const int*nb,const int*dur,
 const int* region,const int*D,int n,int stride,int cap,double dt,double vmax,double amax,double radius,
 const int* event_rows,int ne,const int* starts,int ng,int gap,int sw,int seed,int budget_ms,
 int mode,int roll,int branches,int beam,int* out_nodes,int* out_ticks,int*counts,
 int*out_actual,long long*stats){
 auto started=chrono::steady_clock::now();
 auto timeout=[&](){return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now()-started).count()>=budget_ms;};
 const double diam=2*radius+amax*dt*dt/4+1e-9,rr=sq(diam);
 const int INF=100000000;
 vector<Event> ev;
 for(int i=0;i<ne;i++){const int*p=event_rows+i*11;ev.push_back({p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10]});}
 long long checks=0,cachehits=0,tries=0,forced=0,rollbacks=0,steps=0,commits=0,rejected=0,maxgoals=0,maxevents=0,attempts=0,backtracks=0;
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

 mt19937 rng(seed);auto noise=[&](){return generate_canonical<double,32>(rng);};
 State initial;
 initial.cur.resize(n);initial.stage.assign(starts,starts+n);initial.actual.assign(ne,-1);
 initial.prev.assign(n,-1);initial.age.assign(n,0);initial.vis.assign(n*nn,0);initial.paths.resize(n);
 for(int i=0;i<n;i++){initial.cur[i]={i,i,0,0};initial.paths[i].push_back({i,0});initial.vis[i*nn+i]=1;}
 auto active=[](const State&s,int i){return s.cur[i].d>0;};
 auto complete=[&](State&s,int t){
  for(int i=0;i<n;i++)if(active(s,i)&&s.cur[i].t+s.cur[i].d<=t){s.prev[i]=s.cur[i].a;int b=s.cur[i].b;s.cur[i]={b,b,t,0};s.vis[i*nn+b]++;s.age[i]=0;}
 };
 auto target=[&](const State&s,int i){return s.stage[i]<starts[i+1]?ev[s.stage[i]].u:n+i;};
 auto deadline=[&](const State&s,int i){return s.stage[i]<starts[i+1]?(mode==0?ev[s.stage[i]].t:ev[s.stage[i]].hi):cap;};
 auto dist=[&](const State&s,int i,int u){return D[u*nn+target(s,i)];};
 auto slack=[&](const State&s,int i,int t){auto m=s.cur[i];int at=max(t,m.t+m.d);return deadline(s,i)-at-dist(s,i,m.b);};
 auto canlaunch=[&](const State&s,int e,int t){
  const Event &a=ev[e];
  if(t<(mode==0?a.t:a.lo)||t>(mode==0?a.t:a.hi))return false;
  if(mode!=2&&a.pred>=0&&s.actual[a.pred]<0)return false;
  for(int j=0;j<ne;j++)if(j!=e&&ev[j].g==a.g){
   if(mode==2&&ev[j].phase<a.phase&&s.actual[j]<0)return false;
   if(s.actual[j]<0)continue;
   if(s.actual[j]+gap>t)return false;
   if(ev[j].sg!=a.sg&&s.actual[j]+ev[j].d+sw>t)return false;
  }
  return true;
 };
 auto quantities=[&](const State&s,int t){
  int good=0,ec=0;double value=0;
  for(int e=0;e<ne;e++)if(s.actual[e]>=0)ec++;
  for(int i=0;i<n;i++){
   good+=!active(s,i)&&s.cur[i].a==n+i&&s.stage[i]==starts[i+1];
   int hh=dist(s,i,s.cur[i].b),sl=slack(s,i,t);
   value+=hh*.22+max(0,12-sl)*2.5;
   if(s.stage[i]<starts[i+1]){
    int late=max(0,t-ev[s.stage[i]].t);value+=late*.4+(starts[i+1]-s.stage[i])*3.;
   }
  }
  maxgoals=max<long long>(maxgoals,good);maxevents=max<long long>(maxevents,ec);
  return pair<double,int>{value-ec*5.-good*.5,good};
 };
 auto step=[&](State&s,int t,int variant)->bool{
  complete(s,t);steps++;
  if(t==cap){for(int i=0;i<n;i++)if(s.cur[i].a!=n+i||active(s,i)||s.stage[i]!=starts[i+1])return false;return true;}
  for(int i=0;i<n;i++)if(slack(s,i,t)<0)return false;
  vector<int> order(n),log;vector<int> launched;vector<double> priority(n);iota(order.begin(),order.end(),0);
  for(int i=0;i<n;i++){
   bool gate=s.stage[i]<starts[i+1];int hh=dist(s,i,s.cur[i].b),sl=slack(s,i,t);
   bool ready=gate&&!active(s,i)&&s.cur[i].a==target(s,i)&&canlaunch(s,s.stage[i],t);
   priority[i]=active(s,i)?-1e9:ready?1e6-sl:100.-sl+.15*hh+noise()*(variant%3?6.:.1);
   if(!gate&&s.cur[i].a==n+i)priority[i]=-1e8;
  }
  sort(order.begin(),order.end(),[&](int a,int b){return priority[a]>priority[b];});
  int calls=0;
  auto undo=[&](size_t mark){
   while(log.size()>mark){int i=log.back();int a=s.cur[i].a;
    if(!launched.empty()&&ev[launched.back()].owner==i){int e=launched.back();launched.pop_back();s.actual[e]=-1;s.stage[i]--;}
    s.cur[i]={a,a,t,0};log.pop_back();rollbacks++;
   }
  };
  function<bool(int,int)> assign=[&](int i,int depth){
   tries++;calls++;if(timeout()||depth>7||calls>220)return false;
   if(active(s,i))return true;
   int u=s.cur[i].a,tar=target(s,i),e=s.stage[i],hh=dist(s,i,u),sl=slack(s,i,t);
   bool gate=e<starts[i+1],urgent=gate&&deadline(s,i)==t;
   vector<pair<double,int>> choices;
   // Gate transitions are part of the joint action, not phantom reservations.
   if(gate&&u==ev[e].u&&canlaunch(s,e,t)){
    for(int q=off[u];q<off[u+1];q++)if(nb[q]==ev[e].v&&dur[q]==ev[e].d)choices.push_back({-1e6,q});
   }
   if(!urgent)for(int q=off[u];q<off[u+1];q++){
    int w=nb[q],d=dur[q];
    if(region[u]!=region[w]||t+d>cap||t+d+dist(s,i,w)>deadline(s,i))continue;
    if(depth==0){
     if(u==tar)continue;
     if(dist(s,i,w)>hh+(variant%3==2?5:1))continue;
     // Delay early approaches/terminal holds, except after a gate to
     // clear its mouth. Forced blockers may always move within slack.
     int look=variant%3==0?28:variant%3==1?18:40;
     bool just_exit=e>starts[i]&&s.actual[e-1]>=0&&t-s.actual[e-1]-ev[e-1].d<12;
     if(sl>look&&!just_exit)continue;
    }
    double score=dist(s,i,w)+.25*d+(w==s.prev[i]?3.:0.)+min(s.vis[i*nn+w],8)*1.4+noise()*(variant%3?2.5:.15);
    choices.push_back({score,q});
   }
   sort(choices.begin(),choices.end());
   for(auto [sc,q]:choices){
    int w=nb[q],d=dur[q];bool crossing=region[u]!=region[w];
    if(crossing&&(!gate||!canlaunch(s,e,t)))continue;
    Move m{u,w,t,d};vector<int> blockers;bool ok=true;
    for(int j=0;j<n;j++)if(j!=i){
     Move b=s.cur[j];if(!active(s,j))b.t=t;
     if(!collision(m,b))continue;
     if(active(s,j)){ok=false;break;}blockers.push_back(j);
    }
    if(!ok){rejected++;continue;}
    size_t mark=log.size();s.cur[i]=m;log.push_back(i);
    if(crossing){s.actual[e]=t;s.stage[i]++;launched.push_back(e);}
    for(int j:blockers){Move b=s.cur[j];if(!active(s,j))b.t=t;if(!collision(m,b))continue;
     if(active(s,j)||!assign(j,depth+1)){ok=false;break;}forced++;
    }
    if(ok)return true;
    undo(mark);
   }
   return false;
  };
  for(int i:order){
   if(timeout())return false;
   if(active(s,i))continue;
   if(s.stage[i]==starts[i+1]&&s.cur[i].a==n+i)continue;
   calls=0;size_t mark=log.size();if(!assign(i,0))undo(mark);
  }
  for(int i:log)for(int j=0;j<n;j++)if(i!=j){Move b=s.cur[j];if(!active(s,j))b.t=t;if(collision(s.cur[i],b)){undo(0);return false;}}
  for(int i:log){Move m=s.cur[i];auto&p=s.paths[i];if(p.back().second<t)p.push_back({m.a,t});p.push_back({m.b,t+m.d});commits++;}
  for(int i=0;i<n;i++){
   if(!active(s,i))s.age[i]++;
   // After committed joint launches every due event must have launched.
   if(slack(s,i,t+1)<0)return false;
  }
  return true;
 };
 // Bounded receding-horizon beam. Retain complete joint states at each
 // checkpoint; re-expand earlier states when all continuations fail.
 vector<vector<State>> levels;levels.push_back({initial});vector<int> retried(1,0);
 State best=initial;int deepest=0,found=0,k=0;double bestval=1e100;
 while(!timeout()&&k>=0){
  int t0=k*roll;
  if(t0>=cap){for(auto s:levels[k]){
    complete(s,cap);if(quantities(s,cap).second==n){best=move(s);found=1;break;}
   }if(found)break;
  }
  if(t0>=cap||retried[k]>=3){
   if(k==0)break;levels.resize(k);retried.resize(k);k--;backtracks++;continue;
  }
  int end=min(cap,t0+roll);
  vector<pair<double,State>> children;
  for(const State& root:levels[k])for(int b=0;b<branches&&!timeout();b++){
   State s=root;bool ok=true;attempts++;
   int variant=b+retried[k]*branches+k;
   for(int t=t0;t<end&&!timeout();t++)if(!step(s,t,variant)){ok=false;break;}
   if(!ok||timeout())continue;
   complete(s,end);auto q=quantities(s,end);
   if(end>deepest||(end==deepest&&q.first<bestval)){deepest=end;bestval=q.first;best=s;}
   children.emplace_back(q.first,std::move(s));
  }
  retried[k]++;
  if(children.empty()){if(retried[k]>=3&&k>0){levels.resize(k);retried.resize(k);k--;backtracks++;}continue;}
  sort(children.begin(),children.end(),[](auto&a,auto&b){return a.first<b.first;});
  vector<State> next;for(int i=0;i<min(beam,(int)children.size());i++)next.push_back(std::move(children[i].second));
  if(end==cap){for(auto&s:next){if(quantities(s,end).second==n){best=std::move(s);found=1;break;}}if(found)break;continue;}
  levels.resize(k+1);retried.resize(k+1);levels.push_back(std::move(next));retried.push_back(0);k++;
 }
 for(int i=0;i<n;i++){auto&p=best.paths[i];counts[i]=min((int)p.size(),cap+1);for(int j=0;j<counts[i];j++){out_nodes[i*(cap+1)+j]=p[j].first;out_ticks[i*(cap+1)+j]=p[j].second;}}
 copy(best.actual.begin(),best.actual.end(),out_actual);
 stats[0]=checks;stats[1]=cachehits;stats[2]=tries;stats[3]=forced;stats[4]=rollbacks;stats[5]=steps;stats[6]=commits;stats[7]=rejected;stats[8]=maxgoals;stats[9]=maxevents;stats[10]=attempts;stats[11]=backtracks;stats[12]=deepest;
 return found;
}
