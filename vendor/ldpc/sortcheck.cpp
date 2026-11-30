// Compare bc.osdcs1 glibc_msort replica vs host glibc qsort vs std::stable_sort (index permutations).
#include <vector>
#include <algorithm>
#include <random>
#include <cstdio>
#include <cmath>
#include <limits>
#include "sort.hpp"
using ldpc::sort::str;
static std::vector<int> by_qsort(const std::vector<double>& v){ int N=v.size(); std::vector<str> o(N); for(int i=0;i<N;i++){o[i].value=v[i];o[i].index=i;} if(N) qsort(o.data(),N,sizeof(str),ldpc::sort::cmp); std::vector<int> r(N); for(int i=0;i<N;i++) r[i]=o[i].index; return r;}
static std::vector<int> by_replica(std::vector<double> v){ int N=v.size(); std::vector<int> c(N); ldpc::sort::soft_decision_col_sort(v,c,N); return c;}
static std::vector<int> by_stable(const std::vector<double>& v){ int N=v.size(); std::vector<str> o(N); for(int i=0;i<N;i++){o[i].value=v[i];o[i].index=i;} std::stable_sort(o.begin(),o.end(),[](const str&a,const str&b){return a.value<b.value;}); std::vector<int> r(N); for(int i=0;i<N;i++) r[i]=o[i].index; return r;}
int main(){
  std::mt19937_64 g(20261014); long trials=0, rep_bad=0, st_bad_nonan=0, st_bad_nan=0, nan_trials=0;
  const double inf=std::numeric_limits<double>::infinity(), nan=std::numeric_limits<double>::quiet_NaN();
  for(int t=0;t<60000;t++){
    int N = (t%10==0) ? (int)(g()%6000) : (int)(g()%200);
    int mode=g()%6; bool usenan = (t%3==0);
    std::vector<double> v(N);
    for(int i=0;i<N;i++){
      double x;
      switch(mode){
        case 0: x = std::uniform_real_distribution<double>(-20,20)(g); break;
        case 1: x = (double)((int)(g()%7)-3); break;                // heavy ties
        case 2: x = (g()%2)? 0.0 : -0.0; break;                     // signed zeros
        case 3: { int k=g()%5; x = k==0?inf:k==1?-inf:(double)(g()%3); } break;
        case 4: x = std::round(std::uniform_real_distribution<double>(-5,5)(g)*4)/4; break;
        default: x = 6.9 ; break;                                  // all equal
      }
      if(usenan && g()%9==0) x = nan;
      v[i]=x;
    }
    bool hasnan=false; for(double x: v) if(std::isnan(x)) hasnan=true;
    auto a=by_qsort(v), b=by_replica(v), c=by_stable(v);
    trials++; if(a!=b) rep_bad++;
    if(hasnan){ nan_trials++; if(a!=c) st_bad_nan++; } else if(a!=c) st_bad_nonan++;
  }
  printf("trials %ld (with NaN %ld): replica!=qsort %ld; stable_sort!=qsort without NaN %ld, with NaN %ld\n",trials,nan_trials,rep_bad,st_bad_nonan,st_bad_nan);
  return rep_bad||st_bad_nonan;
}
