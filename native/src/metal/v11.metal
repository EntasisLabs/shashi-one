#include <metal_stdlib>
using namespace metal;
#define ARG constant uint4 &p [[buffer(0)]]
#define IN(n,t,a) , device const t *a [[buffer(n)]]
#define OUT(n,t,a) , device t *a [[buffer(n)]]
#define GRID ,uint r [[threadgroup_position_in_grid]],uint l [[thread_index_in_threadgroup]]
inline float bf(float x){return float(bfloat(x));}
inline float sig(float x){return 1.f/(1.f+exp(-clamp(x,-87.f,87.f)));}
inline float norm2(device const float *x,uint n,uint l){
 float s=0;for(uint i=l;i<n;i+=32)s+=x[i]*x[i];
 return rsqrt(simd_sum(s)/float(n)+1.e-6f);
}
kernel void rms(ARG IN(1,float,x) IN(2,float,w) OUT(3,float,y) GRID){
 x+=4096*(r+p.x);y+=4096*(r+p.y);
 float a=norm2(x,4096,l);for(uint i=l;i<4096;i+=32)y[i]=bf(x[i]*a*w[i]);
}
kernel void add_residual(ARG OUT(1,float,h) IN(2,float,x) GRID){
 uint i=r*32+l;h[i]=bf(h[i]+x[i]);
}
kernel void gated(ARG OUT(1,float,g) IN(2,float,u) GRID){
 uint i=r*32+l;float a=g[i];g[i]=bf(bf(a*bf(sig(a)))*u[i]);
}
// Each prefix of a verification block owns one of four history slots.
// The next block starts from the accepted position, overwriting stale suffixes.
kernel void conv(ARG OUT(1,float,x) OUT(2,float,state) IN(3,float,w) GRID){
 uint i=r*32+l;w+=4*i;
 device float* prev=state+(p.x&3)*24576+i;
 float a=prev[0],b=prev[8192],c=prev[16384];
 for(uint t=0;t<p.z;t++){
   uint pos=t*8192+i;float d=x[pos];
   float v=bf(a*w[0]+b*w[1]+c*w[2]+d*w[3]);
   x[pos]=bf(v*bf(sig(v)));
   a=b;b=c;c=d;
   if(p.z<=4||t+1==p.z){
     device float *next=state+((p.x+t+1)&3)*24576+i;
     next[0]=a;next[8192]=b;next[16384]=c;
   }
 }
}
kernel void unitqk(ARG OUT(1,float,x) GRID){
 uint h=r%32;x+=(r/32)*8192+h*128;float a=norm2(x,128,l);
 for(uint j=l;j<128;j+=32)x[j]=bf(bf(x[j]*a)*(h<16?1.f/128.f:bf(.08838834764831845f)));
}
kernel void decay(ARG OUT(1,float,a) OUT(2,float,b) IN(3,float,d) IN(4,float,la) GRID){
 uint i=r*32+l;float v=bf(a[i]+d[l]);float e=exp(-abs(v));float sp=bf(max(v,0.f)+(e<.0001f?e:log(1.f+e)));
 a[i]=exp(-exp(la[l])*sp);b[i]=bf(sig(b[i]));
}
kernel void delta(ARG IN(1,float4,x) IN(2,float,g) IN(3,float,beta) OUT(4,float4,state) OUT(5,float,y) GRID){
 uint h=r/128,j=(h/2)*32+l,i=r*32+l;
 float4 s=state[(p.x&3)*131072+i];
 for(uint t=0;t<p.z;t++){
   float4 q=x[j],k=x[512+j];s*=g[t*32+h];
   float v=(x[1024+r/4][r%4]-simd_sum(dot(s,k)))*beta[t*32+h];
   s+=k*v;
   if(p.z<=4||t+1==p.z)state[((p.x+t+1)&3)*131072+i]=s;
   float a=simd_sum(dot(s,q));if(!l)y[t*4096+r]=bf(a);
   x+=2048;
 }
}
kernel void finish_delta(ARG OUT(1,float,y) IN(2,float,z) IN(3,float,w) GRID){
 y+=128*r;z+=128*r;float a=norm2(y,128,l);
 for(uint j=l;j<128;j+=32)y[j]=bf(y[j]*a*w[j]*(z[j]*sig(z[j])));
}
kernel void rope_cache(ARG OUT(1,float,q) IN(2,float,k) IN(3,float,v) IN(4,float,qw) IN(5,float,kw) OUT(6,bfloat,keys) OUT(7,bfloat,values) GRID){
 uint t=r/20,pos=p.x+t;r%=20;
 if(t+p.y<p.z&&r<16)return;
 q+=t*8192;k+=t*1024;v+=t*1024;
 bool query=r<16;uint base=query?r*512:(r-16)*256;
 device const float *x=query?q+base:k+base;
 device const float *w=query?qw:kw;
 float a=norm2(x,256,l);
 float angle=float(pos)*pow(1.e7f,-float(l)/32.f),c=cos(angle),s=sin(angle);
 float u=bf(x[l]*a*w[l]),b=bf(x[l+32]*a*w[l+32]);
 for(uint j=l;j<256;j+=32){
   float t=j<32?bf(u*c-b*s):j<64?bf(u*s+b*c):bf(x[j]*a*w[j]);
   if(query)q[base+j]=t;
   else {uint ix=(pos-p.w)*1024+base+j;keys[ix]=bfloat(t);values[ix]=bfloat(v[base+j]);}
 }
}
kernel void attn_score(ARG IN(1,float,q) IN(2,bfloat,k) OUT(3,float,logits) GRID){
 uint stride=p.x+p.z,a=r/stride,h=a%16,t=r%stride;
 if(t>p.x+a/16)return;
 float s=0;for(uint j=l;j<256;j+=32)s+=q[a*512+j]*k[t*1024+(h/4)*256+j];
 s=simd_sum(s);if(!l)logits[r]=s/16.f;
}
kernel void attend(ARG IN(1,float,q) IN(2,bfloat,v) IN(3,float,logits) OUT(4,float,y) GRID){
 uint n=p.x+r/16+1; logits+=r*(p.x+p.z);
 float m=-1.e30f;for(uint t=l;t<n;t+=32)m=max(m,logits[t]);m=simd_max(m);
 float sum=0;for(uint t=l;t<n;t+=32)sum+=exp(logits[t]-m);sum=simd_sum(sum);
 float z[8]={};
 for(uint t=0;t<n;t++){
   float a=exp(logits[t]-m)/sum;
   for(uint i=0;i<8;i++)z[i]+=a*v[t*1024+((r%16)/4)*256+l+32*i];
 }
 for(uint i=0;i<8;i++){uint j=l+32*i;y[r*256+j]=bf(bf(z[i])*bf(sig(q[r*512+256+j])));}
}
kernel void adjust(ARG IN(1,float,z) IN(2,uint,idx) IN(3,float,w) OUT(4,float,coeff) GRID){
 float s=0;for(uint j=l;j<512;j+=32)s+=z[(r/64)*12288+idx[j]]*w[(r%64)*512+j];
 s=simd_sum(s);if(!l)coeff[r]=bf(s);
}
// Avoid overflow in Metal tanh beyond BF16 saturation.
kernel void frame_add(ARG OUT(1,float,y) IN(2,float,c) IN(3,float,f) IN(4,float,scale) GRID){
 uint i=32*(r%128)+l;c+=(r/128)*64;float s=0;
 for(uint j=0;j<32;++j)s+=bf(c[j]*bf(1.f+bf(tanh(clamp(c[j+32],-10.f,10.f)))))*f[j*4096+i];
 y[r*32+l]=bf(y[r*32+l]+bf(bf(s)*scale[0]));
}
// MTP input: separately normalized next embedding and previous target state.
kernel void splice(ARG IN(1,float,e) IN(2,float,h) IN(3,float,ew) IN(4,float,hw) OUT(5,float,y) GRID){
 bool second=r&1;uint i=r/2;
 device const float *x=second?h+4096*(i+p.x):e+4096*i;
 device const float *w=second?hw:ew;
 float f=norm2(x,4096,l);
 for(uint j=l;j<4096;j+=32)y[r*4096+j]=bf(x[j]*f*w[j]);
}

// Project the low-rank residual and prepare the rotated activation.
// The first 16 threadgroups each own a basis vector. The last quantizes
// one whole token for decode, or materializes BF16 for prompt GEMM.
kernel void prepare(ARG IN(1,float4,x) IN(2,bfloat4,v) IN(3,bfloat4,inv)
 OUT(4,float,rank) OUT(5,char4,q) OUT(6,float,step) OUT(7,bfloat4,z) GRID){
 threadgroup float partial[8];
 uint t=r/17,d=r%17,k=p.x/4,lane=l%32;
 x+=t*k;
 if(d<16){
   float s=0;
   for(uint j=l;j<k;j+=256)s+=dot(x[j],float4(v[d*k+j]));
   s=simd_sum(s);
   if(!lane)partial[l/32]=s;
   threadgroup_barrier(mem_flags::mem_threadgroup);
   if(l<32){float a=simd_sum(l<8?partial[l]:0.f);if(!l)rank[t*16+d]=bf(a);}
   return;
 }
 bfloat4 data[12];float4 peak=0;
 for(uint j=l;j<k;j+=256){
   float4 a=float4(bfloat4(x[j]*float4(inv[j])));
   float4 b=float4(a.x+a.y,a.x-a.y,a.z+a.w,a.z-a.w);
   a=float4(b.xy+b.zw,b.xy-b.zw);
   for(ushort i=1;i<32;i*=2){float4 h=simd_shuffle_xor(a,i);a=(lane&i)?h-a:a+h;}
   bfloat4 y=bfloat4(a*.08838834764831845f);
   if(p.z>4)z[t*k+j]=y;
   else {data[j/256]=y;peak=max(peak,abs(float4(y)));}
 }
 if(p.z>4)return;
 float m=simd_max(max(max(peak.x,peak.y),max(peak.z,peak.w)));
 if(!lane)partial[l/32]=m;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float scale=max(simd_max(partial[lane&7]),1.e-20f)/119.f;
 if(!l)step[t]=scale;
 for(uint j=l;j<k;j+=256)q[t*k+j]=char4(clamp(rint(float4(data[j/256])/scale),-119.f,119.f));
}
inline uint six(device const ushort* code,uint i){
 uint off=(3*i)>>1;
 return (uint(code[off])|(uint(code[off+1])<<16))>>((i&1)*8);
}
template<uint B,uint M,uint R>
inline void pairs(uint4 p,device const ushort *code,device const uchar *levels,device const half2 *book,
 device const char4 *q,device const float *step,device const float *factor,device const float *rank,
 device const bfloat *u,device float *y,uint r,uint l){
 uint stride=p.x/8,base=r*R;
 float sums[R][M]={};
 for(uint j=l;j<stride;j+=32){
   char4 x[M][2];
   for(uint t=0;t<M;t++){
     x[t][0]=q[(t*stride+j)*2];x[t][1]=q[(t*stride+j)*2+1];
   }
   ushort4 lo[2];uchar4 hi[2];
   if(B==5){
     uint loc=((base&~7u)*stride+8*j+(base&7))/4;
     for(uint i=0;i<R/4;i++){
       lo[i]=reinterpret_cast<device const ushort4*>(code)[loc+i];
       hi[i]=reinterpret_cast<device const uchar4*>(levels)[loc+i];
     }
   }
   for(uint n=0;n<R;n++){
     uint w,lv;
     if(B==5){
       w=uint(lo[n/4][n%4])|(uint(hi[n/4][n%4])<<16);lv=(w>>15)&480;
     }else{
       uint idx=(base+n)*stride+j;
       w=six(code,idx);lv=((levels[idx>>3]>>(idx&4))&15)<<6;
     }
     half2 v[4];
     for(uint a=0;a<4;a++)v[a]=book[lv|((w>>(a*B))&((1<<B)-1))];
     float4 a=float4(half4(v[0],v[1])),b=float4(half4(v[2],v[3]));
     for(uint t=0;t<M;t++)sums[n][t]+=dot(float4(x[t][0]),a)+dot(float4(x[t][1]),b);
   }
 }
 for(uint n=0;n<R;n++)for(uint t=0;t<M;t++){
   int sum=simd_sum(int(sums[n][t]));
   float delta=simd_sum(l<16?u[(base+n)*16+l]*rank[16*t+l]:0.f);
   if(!l)y[t*p.y+base+n]=bf(bf(float(sum)*(step[t]*factor[base+n]))+bf(delta));
 }
}
#define PAIRS(NAME,B,M,R) kernel void NAME(ARG IN(1,ushort,c) IN(2,uchar,h) IN(3,half2,b) IN(4,char4,q) IN(5,float,s) IN(6,float,f) IN(7,float,a) IN(8,bfloat,u) OUT(9,float,y) GRID){pairs<B,M,R>(p,c,h,b,q,s,f,a,u,y,r*2+l/32,l%32);}
PAIRS(pair51,5,1,8)
PAIRS(pair52,5,2,8)
PAIRS(pair53,5,3,8)
PAIRS(pair54,5,4,4)
PAIRS(pair64,6,4,4)
PAIRS(pair61,6,1,8)
PAIRS(pair62,6,2,8)
PAIRS(pair63,6,3,8)

// Prompt tiles are padded to 32 tokens in scratch. Only valid rows
// participate in the residual, attention and recurrent updates.
kernel void prefill(ARG IN(1,ushort,c) IN(2,uchar,h) IN(3,half,rows) IN(4,half,lut)
 IN(5,half2,table) IN(6,bfloat,x) OUT(7,float,y) GRID){
 threadgroup bfloat w[1024];
 uint K=p.x,N=p.y,B=p.w,base=(r%(N/32))*32,t=r/(N/32)*32+l/64*16,o=(l/32%2)*16;
 simdgroup_float8x8 acc[2][2];
 for(uint a=0;a<2;a++)for(uint b=0;b<2;b++)acc[a][b]=make_filled_simdgroup_matrix<float,8,8>(0.f);
 for(uint j=0;j<K;j+=32){
   uint row=base+l/4,idx=(row*K+j)/8+l%4,word,lv;
   if(B==5){
     uint i=(row&~7u)*(K/8)+(idx%(K/8))*8+(row&7);
     word=uint(c[i])|(uint(h[i])<<16);lv=word>>20;
   }else{word=six(c,idx);lv=(h[idx>>3]>>(idx&4))&15;}
   float scale=float(half(rows[row]*lut[lv]));
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for(uint a=0;a<4;a++){
      float2 v=scale*float2(table[(word>>(B*a))&((1<<B)-1)]);
      w[l*8+2*a]=bfloat(v.x);w[l*8+2*a+1]=bfloat(v.y);
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for(uint z=0;z<32;z+=8){
     simdgroup_matrix<bfloat,8,8> a[2],b[2];
     for(uint i=0;i<2;i++){
       simdgroup_load(a[i],x+(t+8*i)*K+j+z,K);
       simdgroup_load(b[i],w+(o+8*i)*32+z,32,ulong2(0),true);
     }
     for(uint i=0;i<2;i++)for(uint v=0;v<2;v++)
       simdgroup_multiply_accumulate(acc[i][v],a[i],b[v],acc[i][v]);
   }
 }
 for(uint i=0;i<2;i++)for(uint v=0;v<2;v++)
    simdgroup_store(acc[i][v],y+(t+8*i)*N+base+o+8*v,N);
}
kernel void correct(ARG OUT(1,float,y) IN(2,float,rank) IN(3,bfloat,u) GRID){
 uint i=32*r+l;float sum=0;
 for(uint a=0;a<16;a++)sum+=rank[i/p.y*16+a]*u[(i%p.y)*16+a];
 y[i]=bf(bf(y[i])+bf(sum));
}

// Grouped Q4 projections and the ternary vocabulary share one reduction.
// A SIMD group reuses each packed weight across all verifier positions.
template<uint M>
inline void affine(uint4 p,device const uint *w,device const bfloat *sc,device const bfloat *bias,
 device const float4 *x,device float *y,uint r,uint l){
 uint k=p.x/16,n=p.y,base=r*4%n,t0=(r*4/n)*M;
 float sum[4][M]={};
 for(uint i=l;i<k;i+=32){
   uint2 code[4];
   for(uint j=0;j<4;j++){
     uint idx=(base+j)*k+i;
     code[j]=reinterpret_cast<device const uint2*>(w)[idx];
   }
   float a[M][4]={},s[M]={};
   for(uint q=0;q<4;q++){
     float4 z[4];
     for(uint j=0;j<4;j++){
       uint word=code[j][q/2]>>(16*(q%2));
       z[j]=float4(uint4(word)&(uint4(15,240,3840,61440)));
     }
     for(uint t=0;t<M;t++){
       float4 v=x[((t0+t)*k+i)*4+q];
       s[t]+=bf(bf(bf(v.x+v.y)+v.z)+v.w);
       v*=float4(1,.0625f,1.f/256,1.f/4096);
       for(uint j=0;j<4;j++)a[t][j]+=dot(v,z[j]);
     }
   }
   for(uint j=0;j<4;j++){
      uint idx=((base+j)*k+i)/4;
      float scale=sc[idx],b=float(bias[idx]);
      for(uint t=0;t<M;t++)sum[j][t]+=scale*a[t][j]+b*s[t];
   }
 }
 for(uint j=0;j<4;j++)for(uint t=0;t<M;t++){
    float s=simd_sum(sum[j][t]);if(!l)y[(t0+t)*n+base+j]=bf(s);
 }
}
#define AFF(NAME,M) kernel void NAME(ARG IN(1,uint,w) IN(2,bfloat,s) IN(3,bfloat,b) IN(4,float4,x) OUT(5,float,y) GRID){affine<M>(p,w,s,b,x,y,r*2+l/32,l%32);}
AFF(aff1,1)
AFF(aff2,2)
AFF(aff3,3)
AFF(aff4,4)
// Hoist activation sums out of the 219,320 cold vocabulary rows.
kernel void sums16(ARG IN(1,float4,x) OUT(2,float,s) GRID){
 uint i=r*32+l;
 float a=0;
 for(uint q=0;q<4;q++){
   float4 v=x[4*i+q];a+=bf(bf(bf(v.x+v.y)+v.z)+v.w);
 }
 s[i]=a;
}
template<uint M,uint R>
inline void trits(device const uint *w,device const bfloat *gain,device const float *s,
 device const float4 *x,device float *y,uint r,uint l){
 uint base=r*R;
 float score[R][M]={};
 for(uint i=l;i<256;i+=32){
   float a[R][M]={};
   uint words[R];
   for(uint j=0;j<R;j++)words[j]=w[(base+j)*256+i];
   for(uint q=0;q<4;q++){
     float4 z[R];
     for(uint j=0;j<R;j++){
       uint word=words[j]>>(q*8);
       z[j]=float4(uint4(word)&uint4(3,12,48,192));
     }
     for(uint t=0;t<M;t++){
       float4 v=x[4*(256*t+i)+q]*float4(1,.25f,.0625f,.015625f);
       for(uint j=0;j<R;j++)a[j][t]+=dot(v,z[j]);
     }
   }
   for(uint j=0;j<R;j++){
     float scale=gain[(base+j)*16+i/16];
     for(uint t=0;t<M;t++)score[j][t]+=scale*a[j][t]-scale*s[t*256+i];
   }
 }
 for(uint j=0;j<R;j++)for(uint t=0;t<M;t++){
   float v=simd_sum(score[j][t]);if(!l)y[t*219320+base+j]=bf(v);
 }
}
#define TRIT(NAME,M,R) kernel void NAME(ARG IN(1,uint,w) IN(2,bfloat,g) IN(3,float,s) IN(4,float4,x) OUT(5,float,y) GRID){trits<M,R>(w,g,s,x,y,r*2+l/32,l%32);}
TRIT(cold1,1,4)
TRIT(cold2,2,4)
TRIT(cold3,3,4)
TRIT(cold4,4,4)

kernel void basis(ARG IN(1,float,x) IN(2,float,w) OUT(3,float,y) GRID){
 float s=0;for(uint j=l;j<4096;j+=32)s+=x[r/8*4096+j]*w[r%8*4096+j];
 s=simd_sum(s);if(!l)y[r]=bf(s);
}
kernel void select_ids(ARG IN(1,float,hot) IN(2,float,cold) IN(3,float,rank) IN(4,char,u) IN(5,float,scale)
 IN(6,uint,ids) OUT(7,uint2,partial) GRID){
 uint t=r/p.y,i=r%p.y*32+l;
 float best=-INFINITY;uint id=~0u;
 for(;i<p.x;i+=32*p.y){
   float score;
   if(i<29000)score=hot[t*29000+i];
   else{
     uint j=i-29000;float d=0;
     for(uint a=0;a<8;a++)d+=rank[8*t+a]*float(u[j*8+a]);
     score=bf(bf(cold[t*219320+j]*scale[0])+bf(d));
   }
   if(score>best||(score==best&&ids[i]<id)){best=score;id=ids[i];}
 }
 float m=simd_max(best);uint choice=simd_min(m==best?id:~0u);
 if(!l)partial[r]=uint2(as_type<uint>(m),choice);
}
kernel void winner(ARG IN(1,uint2,partial) OUT(2,uint,out) GRID){
 float best=-INFINITY;uint id=~0u;
 for(uint i=l;i<p.y;i+=32){
   uint2 a=partial[r*p.y+i];float s=as_type<float>(a.x);
   if(s>best||(s==best&&a.y<id)){best=s;id=a.y;}
 }
 float m=simd_max(best);uint choice=simd_min(m==best?id:~0u);if(!l)out[r]=choice;
}

// Prompt Q4 uses a dequantized BF16 tile, unlike the grouped GEMV
// reduction for short blocks.
kernel void aff_prompt(ARG IN(1,uint,w) IN(2,bfloat,s) IN(3,bfloat,b) IN(4,float,x) OUT(5,float,y) GRID){
 threadgroup bfloat weights[1024],inputs[1024];
 uint K=p.x,N=p.y,base=(r%(N/32))*32,first=r/(N/32)*32;
 uint row=l/4,col=l%4*8,t=l/64*16,o=(l/32%2)*16;
 simdgroup_float8x8 acc[2][2];
 for(uint a=0;a<2;a++)for(uint j=0;j<2;j++)acc[a][j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
 for(uint j=0;j<K;j+=32){
   uint idx=((base+row)*K+j+col)/8,code=w[idx];
   float scale=s[idx/8],bias=b[idx/8];
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for(uint i=0;i<8;i++){
     weights[l*8+i]=bfloat(bf(scale*float((code>>(4*i))&15))+bias);
     inputs[l*8+i]=bfloat(x[(first+row)*K+j+col+i]);
   }
   threadgroup_barrier(mem_flags::mem_threadgroup);
   for(uint z=0;z<32;z+=8){
     simdgroup_matrix<bfloat,8,8> a[2],v[2];
     for(uint i=0;i<2;i++){
       simdgroup_load(a[i],inputs+(t+8*i)*32+z,32);
       simdgroup_load(v[i],weights+(o+8*i)*32+z,32,ulong2(0),true);
     }
     for(uint i=0;i<2;i++)for(uint c=0;c<2;c++)
       simdgroup_multiply_accumulate(acc[i][c],a[i],v[c],acc[i][c]);
   }
 }
 threadgroup float dst[1024];
 for(uint i=0;i<2;i++)for(uint v=0;v<2;v++)
    simdgroup_store(acc[i][v],dst+(t+8*i)*32+o+8*v,32);
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint j=l;j<1024;j+=128)y[(first+j/32)*N+base+j%32]=bf(dst[j]);
}

// Convert the wire format once during loading. A lane loads the same
// quartet of pair codes for eight adjacent output channels.
kernel void planes(ARG IN(1,uchar,c) IN(2,uchar,lv) OUT(3,ushort,low) OUT(4,uchar,high) GRID){
  uint i=r*32+l,j=i*5/2,row=i/p.x;
  uint w=(uint(c[j])|(uint(c[j+1])<<8)|(uint(c[j+2])<<16))>>(4*(i&1));
  uint level=(lv[i/8]>>(i&4))&15;
  uint index=(row&~7u)*p.x+(i%p.x)*8+(row&7);
  low[index]=ushort(w);
  high[index]=uchar(((w>>16)&15)|(level<<4));
}

kernel void take_last(ARG OUT(1,float,x) GRID){uint i=r*32+l;x[i]=x[p.x*4096+i];}

// Optional Engram telemetry. The verifier never sees these scores.
// Pass the existing greedy token through and measure its exact runner-up.
kernel void draft_margin(ARG IN(1,float,x) IN(2,uint,ids) OUT(3,uint,out) GRID){
  threadgroup float2 a[8];
  threadgroup uint index[8];
  uint top=out[0],other=~0u;
  float best=-INFINITY,next=-INFINITY;
  for(uint i=l;i<29000;i+=256){
    float v=x[i];uint id=ids[i];
    if(id==top)best=v;
    else if(v>next||(v==next&&id<other)){next=v;other=id;}
  }
  float first=simd_max(best),second=simd_max(next);
  uint alt=simd_min(next==second?other:~0u);
  if(!(l%32)){a[l/32]=float2(first,second);index[l/32]=alt;}
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if(l<32){
    float2 v=a[l%8];float m=simd_max(v.x),s=simd_max(v.y);
    uint runner=simd_min(v.y==s?index[l%8]:~0u);
    if(l==0){out[1]=runner;out[2]=as_type<uint>(m-s);}
  }
}
