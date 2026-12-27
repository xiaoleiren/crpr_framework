// Bounded configuration-space beam/lazy successor search on the V44 roadmap.
// Inspired by LaCAM/PIBT; NOT upstream LaCAM*, not complete or optimal.
// Every joint state includes ALL robots, even robots that have reached goals.
// Transitions use equal-duration analytic rest-to-rest primitives.
// No permanent whole-route reservations. Re-expand a configuration with
// alternative priorities/forced local destinations; parent links allow rollback.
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
#include <limits>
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
struct VecHash {size_t operator()(const vector<int>&v)const{size_t h=0xcbf29ce484222325ULL;for(int x:v){h^=uint32_t(x)+0x9e3779b9;h*=1099511628211ULL;}return h;}};
struct Key{uint64_t a,b;int slot;bool operator==(const Key&o)const{return a==o.a&&b==o.b&&slot==o.slot;}};
struct KeyHash{size_t operator()(const Key&k)const{return k.a*0x9e3779b97f4a7c15ULL^(k.b+0x85ebca77ULL)*0xbf58476d1ce4e5b9ULL^size_t(k.slot);}};
struct Node{vector<int> pos;int tick,parent,trial;double hsum;int goal;};
struct Item{double priority;int id,trial;bool operator<(const Item&o)const{return priority==o.priority?id<o.id:priority>o.priority;}};
extern "C" int joint_plan(const double*xy,int nn,const int*off,const int*nb,const int*dur,
 int n,int stride,int slot,int cap,double dt,double vmax,double amax,double radius,
 int seed,int budget_ms,int branches,int variant,
 const double* const* reserved,int nr,const int* lengths,int* external_votes,int* out_states,int* out_ticks,long long* stats){
 auto t0=chrono::steady_clock::now();
 auto timeout=[&](){return chrono::duration_cast<chrono::milliseconds>(chrono::steady_clock::now()-t0).count()>=budget_ms;};
 const double diam=2*radius+amax*dt*dt/4+1e-9,rr=sq(diam);
 const int maxslot=variant==0?slot:slot+2;
 const int INF=100000000;
 vector<vector<int>> h(n,vector<int>(nn,INF));
 // Minimum rest-to-rest duration used as heuristic; roadmap is symmetric.
 for(int i=0;i<n;i++){
  priority_queue<pair<int,int>,vector<pair<int,int>>,greater<pair<int,int>>> pq;h[i][n+i]=0;pq.push({0,n+i});
  while(!pq.empty()){
   auto [d,u]=pq.top();pq.pop();if(h[i][u]!=d)continue;
   for(int e=off[u];e<off[u+1];e++)if(dur[e]<=maxslot){
    int v=nb[e],nc=d+dur[e];if(nc<h[i][v]){h[i][v]=nc;pq.push({nc,v});}
   }
  }
  if(h[i][i]>=INF)return -1;
 }
 long long checks=0,cached=0,recursive=0,forced=0,rollbacks=0,expanded=0,generated=0,duplicates=0,displaced=0,maxgoals=0,ext_checks=0,ext_hits=0;
 auto fixedpos=[&](int j,int t,int a){return reserved[j][2*min(t,lengths[j]-1)+a];};
 struct Bounds{double lx,ly,hx,hy;};
 vector<Bounds> bounds(static_cast<size_t>(cap)*nr);
 for(int t=0;t<cap;t++)for(int j=0;j<nr;j++){
   double x=fixedpos(j,t*stride,0),y=fixedpos(j,t*stride,1);Bounds b{x,y,x,y};
   for(int k=1;k<=stride;k++){double u=fixedpos(j,t*stride+k,0),v=fixedpos(j,t*stride+k,1);b.lx=min(b.lx,u);b.hx=max(b.hx,u);b.ly=min(b.ly,v);b.hy=max(b.hy,v);}
   bounds[static_cast<size_t>(t)*nr+j]=b;
 }
 // Earliest tick after which a local agent's goal may remain occupied
 // against all fixed external trajectories. This is not a permanent priority
 // within the joint group.
 vector<int> lastbad(n,-1);
 for(int i=0;i<n;i++)for(int t=0;t<cap;t++)for(int j=0;j<nr;j++){
   double x=xy[2*(n+i)],y=xy[2*(n+i)+1];const auto& b=bounds[static_cast<size_t>(t)*nr+j];
   if(x<b.lx-diam||x>b.hx+diam||y<b.ly-diam||y>b.hy+diam)continue;
   for(int k=t*stride;k<(t+1)*stride;k++)if(hit(x-fixedpos(j,k,0),y-fixedpos(j,k,1),x-fixedpos(j,k+1,0),y-fixedpos(j,k+1,1),rr))lastbad[i]=max(lastbad[i],k);
 }
 struct EKey{uint64_t edge;int start,slot;bool operator==(const EKey&o)const{return edge==o.edge&&start==o.start&&slot==o.slot;}};
 struct EHash{size_t operator()(const EKey&k)const{return k.edge*0x9e3779b97f4a7c15ULL^uint64_t(k.start)*0x85ebca77ULL^uint64_t(k.slot);}};
 unordered_map<EKey,int,EHash> extcache;
 auto external_collision=[&](int a,int b,int start,int ticks){
   if(!nr)return false;ext_checks++;
   EKey key{uint64_t(a)*nn+b,start,ticks};
   auto it=extcache.find(key);if(it!=extcache.end()){ext_hits++;if(it->second>=0)external_votes[it->second]++;return it->second>=0;}
   double ax=xy[2*a],ay=xy[2*a+1],dx=xy[2*b]-ax,dy=xy[2*b+1]-ay,l=hypot(dx,dy);
   int fine=ticks*stride;
   bool bad=false;int witness=-1;
   for(int k=0;k<ticks&&!bad;k++){
    double f=frac(l,vmax,amax,k*stride,fine),g=frac(l,vmax,amax,(k+1)*stride,fine);
    double x=ax+dx*f,y=ay+dy*f,xx=ax+dx*g,yy=ay+dy*g;
    for(int j=0;j<nr;j++){
     const auto& ob=bounds[static_cast<size_t>(start+k)*nr+j];
     if(max(x,xx)+diam<ob.lx||min(x,xx)-diam>ob.hx||max(y,yy)+diam<ob.ly||min(y,yy)-diam>ob.hy)continue;
     for(int u=k*stride;u<(k+1)*stride;u++){
      double p=frac(l,vmax,amax,u,fine),q=frac(l,vmax,amax,u+1,fine);
      int z=start*stride+u;
      if(hit(ax+dx*p-fixedpos(j,z,0),ay+dy*p-fixedpos(j,z,1),ax+dx*q-fixedpos(j,z+1,0),ay+dy*q-fixedpos(j,z+1,1),rr)){bad=true;witness=j;break;}
     }
     if(bad)break;
    }
   }
   if(extcache.size()>200000)extcache.clear();extcache.emplace(key,witness);if(witness>=0)external_votes[witness]++;return bad;
 };
 auto permanent=[&](const vector<int>& p,int tick){for(int i=0;i<n;i++)if(p[i]!=n+i||tick*stride<=lastbad[i])return false;return true;};
 unordered_map<Key,bool,KeyHash> cache;cache.reserve(100000);
 auto collision=[&](int a,int b,int c,int d,int ticks){
  checks++;
  double ax=xy[2*a],ay=xy[2*a+1],bx=xy[2*b],by=xy[2*b+1],cx=xy[2*c],cy=xy[2*c+1],dx=xy[2*d],dy=xy[2*d+1];
  if(max(min(ax,bx),min(cx,dx))-min(max(ax,bx),max(cx,dx))>diam||
     max(min(ay,by),min(cy,dy))-min(max(ay,by),max(cy,dy))>diam)return false;
  uint64_t x=uint64_t(a)*nn+b,y=uint64_t(c)*nn+d;Key k{min(x,y),max(x,y),ticks};
  auto it=cache.find(k);if(it!=cache.end()){cached++;return it->second;}
  const int fine=ticks*stride;
  double l=hypot(bx-ax,by-ay),m=hypot(dx-cx,dy-cy);
  auto point=[&](int j){double f=frac(l,vmax,amax,j,fine),g=frac(m,vmax,amax,j,fine);return pair<double,double>{ax+(bx-ax)*f-cx-(dx-cx)*g,ay+(by-ay)*f-cy-(dy-cy)*g};};
  auto refine=[&](auto&& self,int lo,int hi,pair<double,double> p,pair<double,double> q)->bool{
   if(hi-lo<=1)return hit(p.first,p.second,q.first,q.second,rr);
   double err=amax*sq((hi-lo)*dt)/4+1e-8;
   if(!hit(p.first,p.second,q.first,q.second,sq(diam+err)))return false;
   if(hit(p.first,p.second,q.first,q.second,sq(max(0.,diam-err))))return true;
   int mid=(lo+hi)/2;auto z=point(mid);
   return self(self,lo,mid,p,z)||self(self,mid,hi,z,q);
  };
  bool r=refine(refine,0,fine,point(0),point(fine));
  if(cache.size()>300000)cache.clear();cache.emplace(k,r);return r;
 };
 mt19937 rng(seed);
 auto noise=[&](){return generate_canonical<double,32>(rng);};
 const auto eval=[&](const vector<int>&pos){double s=0;int g=0;for(int i=0;i<n;i++){s+=h[i][pos[i]];g+=pos[i]==n+i;}return pair<double,int>{s,g};};
 vector<int> initial(n);iota(initial.begin(),initial.end(),0);
 for(int i=0;i<n;i++)for(int j=0;j<nr;j++)if(sq(xy[2*i]-fixedpos(j,0,0))+sq(xy[2*i+1]-fixedpos(j,0,1))<rr)return -2;
 for(int i=0;i<n;i++)for(int j=0;j<i;j++)if(collision(i,i,j,j,slot))return -2;
 vector<Node> nodes;nodes.reserve(8192);
 auto v=eval(initial);nodes.push_back({initial,0,-1,0,v.first,v.second});
 auto statekey=[&](const vector<int>&pos,int tick){vector<int> v=pos;if(nr)v.push_back(tick);return v;};
 unordered_map<vector<int>,int,VecHash> visited;visited.emplace(statekey(initial,0),0);
 priority_queue<Item> queue;
 auto priority=[&](const Node&nd){return nd.hsum+.10*n*nd.tick+nd.trial*(variant==0?2.:5.)-.3*nd.goal;};
 queue.push({priority(nodes[0]),0,0});int best=0,found=-1;
 // Single joint successor generator. A forced move is a branch decision,
 // not a claim that changing this one robot alone is feasible. Recursively
 // move ALL unassigned agents along the candidate's swept footprint,
 // including agents at goals, and rollback the complete assignment on failure.
 auto successor=[&](const vector<int>&cur,const vector<int>&prev,int ticks,int start,int trial,vector<int>& dest)->bool{
  dest.assign(n,-1);vector<int> order(n),log;vector<double> key(n);iota(order.begin(),order.end(),0);
  for(int i=0;i<n;i++){
   // First branch: longer remaining paths have priority. Later branches
   // vary priority and explore local alternatives without permanent ordering.
   if(cur[i]==n+i)key[i]=-1e6+noise();
   else key[i]=(trial%3==0?h[i][cur[i]]:trial%3==1?-h[i][cur[i]]:0)+(trial?noise()*20:noise()*.001);
  }
  sort(order.begin(),order.end(),[&](int a,int b){return key[a]>key[b];});
  if(trial>=3){int active=0;while(active<n&&cur[order[active]]!=n+order[active])active++;
   if(active>1){int pick=(trial-3)%active;swap(order[0],order[pick]);}
  }
  int branch_agent=trial>=2?order[0]:-1;
  long long calls=0;
  auto undo=[&](size_t mark){while(log.size()>mark){dest[log.back()]=-1;log.pop_back();rollbacks++;}};
  function<bool(int,int)> assign=[&](int i,int depth){
   recursive++;calls++;
   if(timeout()||depth>min(n,18)||calls>4000)return false;
   int u=cur[i];vector<pair<double,int>> choices;
   // Rank remaining lower bound, discourage reversing one macro step;
   // a forced blocker can still wait, retreat, or temporarily vacate a goal.
   choices.push_back({double(h[i][u])+(u==n+i?-1.:2.),u});
   for(int e=off[u];e<off[u+1];e++)if(dur[e]<=ticks){
    int w=nb[e];if(h[i][w]>=INF)continue;
    double sc=h[i][w]+(prev[i]==w?1.5:0.)+(trial?noise()*.9:noise()*.01);
    choices.push_back({sc,w});
   }
   sort(choices.begin(),choices.end());
   if(i==branch_agent&&depth==0&&choices.size()>1){
    size_t ix=1+(trial-2)%min<size_t>(choices.size()-1,5);
    rotate(choices.begin(),choices.begin()+ix,choices.begin()+ix+1);
   }
   for(auto [_,w]:choices){
    if(timeout())return false;
    if(external_collision(u,w,start,ticks))continue;
    bool ok=true;vector<int> blockers;
    for(int j=0;j<n;j++)if(j!=i){
     if(dest[j]>=0){if(collision(u,w,cur[j],dest[j],ticks)){ok=false;break;}}
     else if(collision(u,w,cur[j],cur[j],ticks))blockers.push_back(j);
    }
    if(!ok)continue;
    size_t mark=log.size();dest[i]=w;log.push_back(i);
    for(int j:blockers)if(dest[j]<0){
     forced++;if(!assign(j,depth+1)){ok=false;break;}
    }
    if(ok)return true;
    undo(mark);
   }
   return false;
  };
  for(int i:order)if(dest[i]<0&&!assign(i,0))return false;
  // Defensive final pair validation using the same exact/ambiguous-fine oracle.
  for(int i=0;i<n;i++)for(int j=0;j<i;j++)if(collision(cur[i],dest[i],cur[j],dest[j],ticks))return false;
  return true;
 };
 while(!queue.empty()&&!timeout()&&nodes.size()<100000){
  auto item=queue.top();queue.pop();
  int k=item.id;
  if(item.trial!=nodes[k].trial||visited[statekey(nodes[k].pos,nodes[k].tick)]!=k)continue;
  if(permanent(nodes[k].pos,nodes[k].tick)){found=k;break;}
  if(nodes[k].tick+1>cap||nodes[k].trial>=branches)continue;
  // Copy before vector insertion to avoid invalidated references.
  Node nd=nodes[k];int t=nd.trial;nodes[k].trial++;
  if(nodes[k].trial<branches)queue.push({priority(nodes[k]),k,nodes[k].trial});
  expanded++;
  int ticks=slot;
  if(variant&&t%4==1)ticks=slot+2;
  if(variant&&t%4==2)ticks=max(1,slot-2);
  // Dynamic reservations can require a sub-slot alignment wait, particularly
  // if a fixed robot departs a crossing just before a feasible local move.
  if(variant&&nr&&t%4==3)ticks=1;
  if(nd.tick+ticks>cap)continue;
  vector<int> prev(nd.parent>=0?nodes[nd.parent].pos:vector<int>(n,-1)),dest;
  if(!successor(nd.pos,prev,ticks,nd.tick,t,dest))continue;
  if(dest==nd.pos&&!nr){duplicates++;continue;}
  generated++;
  int newtick=nd.tick+ticks;
  auto state=statekey(dest,newtick);auto it=visited.find(state);
  if(it!=visited.end()&&nodes[it->second].tick<=newtick){duplicates++;continue;}
  auto z=eval(dest);
  int id=int(nodes.size());nodes.push_back({dest,newtick,k,0,z.first,z.second});visited[state]=id;
  maxgoals=max<long long>(maxgoals,z.second);
  if(z.second>nodes[best].goal||(z.second==nodes[best].goal&&z.first<nodes[best].hsum))best=id;
  for(int i=0;i<n;i++)if(nd.pos[i]==n+i&&dest[i]!=n+i)displaced++;
  if(permanent(dest,newtick)){found=id;break;}
  queue.push({priority(nodes[id]),id,0});
 }
 int choose=found>=0?found:best;vector<int> chain;
 for(int k=choose;k>=0;k=nodes[k].parent)chain.push_back(k);
 reverse(chain.begin(),chain.end());
 for(size_t j=0;j<chain.size();j++){
  auto&nd=nodes[chain[j]];copy(nd.pos.begin(),nd.pos.end(),out_states+j*n);out_ticks[j]=nd.tick;
 }
 stats[0]=checks;stats[1]=cached;stats[2]=recursive;stats[3]=forced;stats[4]=rollbacks;stats[5]=expanded;stats[6]=generated;stats[7]=duplicates;stats[8]=displaced;stats[9]=maxgoals;stats[10]=nodes.size();stats[11]=found>=0;stats[12]=ext_checks;stats[13]=ext_hits;
 return int(chain.size());
}
