"""Exact-form fp32 recurrences with explicit BPTT; no fast math or fused multiply-add.

The architecture and state_dict are unchanged. Compare outputs AND gradients
against the archived PyTorch implementation before using this training engine.
"""
from pathlib import Path
import os,sys,types
import numpy as np,torch
ROOT=Path(__file__).resolve().parent

os.environ.setdefault('CUPY_CACHE_DIR',str(ROOT/'cupy_cache'))
_dll=os.add_dll_directory(str(Path(torch.__file__).parent/'lib')) if os.name=='nt' else None
import cupy as cp

SOURCE=r'''
extern "C" __global__ void ns_forward(const float* x,const float* a,const float* g,const float* k,
 float* s,float* u,float* v,float* m0,float* m1,int B,int T,int H,float umax){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=B*H)return;int b=j/H,h=j%H;
 float u0=0.f,u1=0.f,sp=0.f;
 for(int t=0;t<T;++t){int z=(b*T+t)*H+h;
  float p0=a[h]*u0+x[z]-k[h]*sp;
  u0=fminf(umax,fmaxf(-umax,p0));
  float p1=a[H+h]*u1+g[h]*u0-k[H+h]*sp;
  u1=fminf(umax,fmaxf(-umax,p1));sp=u1>=1.f?1.f:0.f;
  s[z]=sp;u[z]=u0;v[z]=u1;m0[z]=(p0>=-umax&&p0<=umax)?1.f:0.f;m1[z]=(p1>=-umax&&p1<=umax)?1.f:0.f;
 }
}
extern "C" __global__ void ns_backward(const float* ds,const float* a,const float* g,const float* k,
 const float* s,const float* u,const float* v,const float* m0,const float* m1,
 float* dx,float* dp,int B,int T,int H,float slope){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=B*H)return;int b=j/H,h=j%H;
 float cu=0.f,cv=0.f,cs=0.f,da0=0.f,da1=0.f,dg=0.f,dk0=0.f,dk1=0.f;
 for(int t=T-1;t>=0;--t){int z=(b*T+t)*H+h;
  float pu=t?u[z-H]:0.f,pv=t?v[z-H]:0.f,ps=t?s[z-H]:0.f;
  float den=slope*fabsf(v[z]-1.f)+1.f;
  float dv=cv+(ds[z]+cs)/(den*den);float d1=dv*m1[z];
  float du=cu+d1*g[h];float d0=du*m0[z];
  da0+=d0*pu;da1+=d1*pv;dg+=d1*u[z];dk0-=d0*ps;dk1-=d1*ps;
  dx[z]=d0;cu=d0*a[h];cv=d1*a[H+h];cs=-(d0*k[h]+d1*k[H+h]);
 }
 dp[(b*5+0)*H+h]=da0;dp[(b*5+1)*H+h]=da1;dp[(b*5+2)*H+h]=dg;dp[(b*5+3)*H+h]=dk0;dp[(b*5+4)*H+h]=dk1;
}
extern "C" __global__ void leak_forward(const float* x,float* y,int B,int T,int H,float b0,float b1,float b2){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=B*H)return;int b=j/H,h=j%H;float a=0.f,c=0.f,d=0.f;
 for(int t=0;t<T;++t){float v=x[(b*T+t)*H+h];a=b0*a+v;c=b1*c+v;d=b2*d+v;int z=(b*T+t)*3*H+h;y[z]=a;y[z+H]=c;y[z+2*H]=d;}
}
extern "C" __global__ void leak_backward(const float* dy,float* dx,int B,int T,int H,float b0,float b1,float b2){
 int j=blockIdx.x*blockDim.x+threadIdx.x;if(j>=B*H)return;int b=j/H,h=j%H;float a=0.f,c=0.f,d=0.f;
 for(int t=T-1;t>=0;--t){int z=(b*T+t)*3*H+h;a=dy[z]+b0*a;c=dy[z+H]+b1*c;d=dy[z+2*H]+b2*d;dx[(b*T+t)*H+h]=(a+c)+d;}
}
'''
module=cp.RawModule(code=SOURCE,options=('--std=c++11','--fmad=false'))
kernels={n:module.get_function(n) for n in ['ns_forward','ns_backward','leak_forward','leak_backward']}

def arr(t):
    assert t.is_cuda and t.is_contiguous() and t.dtype==torch.float32
    mem=cp.cuda.UnownedMemory(t.data_ptr(),t.numel()*t.element_size(),t)
    return cp.ndarray(tuple(t.shape),dtype=cp.float32,memptr=cp.cuda.MemoryPointer(mem,0))

def launch(name,args,count):
    with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
        kernels[name](((count+127)//128,),(128,),tuple(arr(x) if torch.is_tensor(x) else x for x in args))

class NSFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,a,g,k,slope,umax):
        x=x.contiguous();a=a.contiguous();g=g.contiguous();k=k.contiguous();B,T,H=x.shape
        s,u,v,m0,m1=[torch.empty_like(x) for _ in range(5)]
        launch('ns_forward',(x,a,g,k,s,u,v,m0,m1,np.int32(B),np.int32(T),np.int32(H),np.float32(umax)),B*H)
        ctx.save_for_backward(a,g,k,s,u,v,m0,m1);ctx.slope=slope
        return s
    @staticmethod
    def backward(ctx,ds):
        a,g,k,s,u,v,m0,m1=ctx.saved_tensors;B,T,H=s.shape;dx=torch.empty_like(s);dp=torch.empty((B,5,H),device=s.device)
        launch('ns_backward',(ds.contiguous(),a,g,k,s,u,v,m0,m1,dx,dp,np.int32(B),np.int32(T),np.int32(H),np.float32(ctx.slope)),B*H)
        dp=dp.sum(0)
        return dx,dp[:2],dp[2:3],dp[3:],None,None

class LeakFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,b0,b1,b2):
        x=x.contiguous();B,T,H=x.shape;y=torch.empty((B,T,H*3),device=x.device)
        launch('leak_forward',(x,y,np.int32(B),np.int32(T),np.int32(H),np.float32(b0),np.float32(b1),np.float32(b2)),B*H)
        ctx.betas=(b0,b1,b2);ctx.shape=(B,T,H)
        return y
    @staticmethod
    def backward(ctx,dy):
        B,T,H=ctx.shape;dx=torch.empty((B,T,H),device=dy.device)
        launch('leak_backward',(dy.contiguous(),dx,np.int32(B),np.int32(T),np.int32(H),*[np.float32(b) for b in ctx.betas]),B*H)
        return dx,None,None,None

def accelerate(model,slope):
    def forward(self,x,drive=None):
        assert self.order==2 and self.thr==1.
        return NSFunction.apply(x,torch.sigmoid(self.raw_a),torch.nn.functional.softplus(self.g),torch.nn.functional.softplus(self.k),slope,self.umax)
    def leaky(self,s,betas):
        assert len(betas)==3
        return LeakFunction.apply(s,*betas)
    for n in model.neu:n.forward=types.MethodType(forward,n)
    model._leaky=types.MethodType(leaky,model)
    return model
