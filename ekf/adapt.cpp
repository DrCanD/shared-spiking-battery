#include <cmath>
#include <algorithm>
using namespace std;
static double clip(double s){return min(1.,max(0.,s));}
static double inverse(const double *v,double x){
 int k=upper_bound(v,v+1001,x)-v;
 if(!k||k>1000)return k?1.:0.;
 return (k-1+(x-v[k-1])/(v[k]-v[k-1]))*.001;
}
#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API
#endif
extern "C" API void predict(int n,double next_k,int start,const double*x,const double*oc,const double*p,double q,double R,double*out){
 const bool two=p[0]==2;
 double kq=p[1],a=exp(-1./p[2]),b=two?exp(-1./p[3]):0.,ra=p[4],rb=p[5];
 double s=.5,u=0,v=0,P=.0025,U=.0001,V=two?.0001:0.,A=0,B=0,C=0;
 for(int t=0;t<n;t++){
  double volt=x[3*t],i=x[3*t+1],T=x[3*t+2];
  if(t){
   s=clip(s+(t>=start?next_k:kq)*i);u=a*u+(1-a)*ra*i;v=b*v+(1-b)*rb*i;
   P+=q;U=a*a*U+(two?1.e-6:1.e-8);V=two?b*b*V+1.e-6:0.;A*=a;B*=b;C*=a*b;
  }
  double delta=0,dd=0;
  for(int z=(t?0:(two?4:1));z>=0;z--){
   if(two){
    double f=clip(s)*5,g=clip((T-20.)/40.)*4;
    int j=min(4,(int)f),k=min(3,(int)g);
    auto line=[&](int J){const double*r=p+6+5*J+k;return (r[0]+(g-k)*(r[1]-r[0]))*i+p[36+J];};
    double l=line(j),r=line(j+1);delta=l+(f-j)*(r-l);dd=5*(r-l);
   }else{delta=(p[6]+p[7]*(T-25))*i+p[8];dd=0;}
   if(z)s=inverse(oc,volt-delta);
  }
  double pos=1000*s;int k=min(999,(int)pos);
  double obs=oc[k]+(pos-k)*(oc[k+1]-oc[k])+delta+u+v;
  double h=1000*(oc[k+1]-oc[k])+dd;
  double x0=P*h+A+B,x1=A*h+U+C,x2=B*h+C+V;
  double m=1./(R+h*x0+x1+x2),e=(volt-obs)*m;
  s=clip(s+x0*e);u+=x1*e;v+=x2*e;
  P-=x0*x0*m;U-=x1*x1*m;V-=x2*x2*m;A-=x0*x1*m;B-=x0*x2*m;C-=x1*x2*m;
  out[t]=s;
 }
}
