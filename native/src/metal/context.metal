// Preview 4's 256 Rademacher signs, seed 120381, least significant bit first.
constant uint diagonal[8]={0x60cdd792u,0x4855e557u,0xd47a14f5u,0xfce8dc98u,0x6f57668bu,0x4ae141e7u,0x75bac238u,0xfa85f79au};
inline float sign_dim(uint j){return ((diagonal[j/32]>>(j%32))&1u)?1.f:-1.f;}
// Eight coordinates per lane. Normalized H is its own inverse.
// Forward is HD, inverse is DH. D is the fixed diagonal above.
inline void rotate256(thread float* x,uint l,bool inverse){
  for(uint j=0;j<8;j++)if(!inverse)x[j]*=sign_dim(l*8+j);
  for(uint h=1;h<8;h*=2)for(uint j=0;j<8;j++)if(!(j&h)){
    float a=x[j],b=x[j+h];x[j]=a+b;x[j+h]=a-b;
  }
  for(ushort h=1;h<32;h*=2)for(uint j=0;j<8;j++){
    float other=simd_shuffle_xor(x[j],h);
    x[j]=(l&h)?other-x[j]:x[j]+other;
  }
  for(uint j=0;j<8;j++)x[j]*=0.0625f*(inverse?sign_dim(l*8+j):1.f);
}
kernel void kv_freeze(ARG IN(1,bfloat,dense) OUT(2,uchar,packed) GRID){
  uint bits=p.y,loc=r*256+l*8;float x[8];
  for(uint j=0;j<8;j++)x[j]=float(dense[128*1024+loc+j]);
  rotate256(x,l,false);
  float peak=0;for(uint j=0;j<8;j++)peak=max(peak,abs(x[j]));
  float limit=bits==8?127.f:7.f;
  float scale=max(simd_max(peak)/limit,1.e-6f);
  if(!l)reinterpret_cast<device half*>(packed+p.x*128*bits)[r]=half(scale);
  for(uint j=0;j<8;j++)x[j]=clamp(rint(x[j]/scale),-limit,limit);
  if(bits==8){
    for(uint j=0;j<8;j++)reinterpret_cast<device char*>(packed)[loc+j]=char(x[j]);
  }else for(uint j=0;j<4;j++)packed[loc/2+j]=uchar(x[j]+8)|(uchar(x[j+4]+8)<<4);
}
inline void kv_read(device const uchar *packed,uint idx,uint bits,uint count,uint l,thread float *x){
 uint loc=idx*256+8*l;
 float scale=float(reinterpret_cast<device const half*>(packed+count*128*bits)[idx]);
 if(bits==8) {
    for(uint j=0;j<8;j++)x[j]=float(reinterpret_cast<device const char*>(packed)[loc+j])*scale;
 }else for(uint j=0;j<4;j++){
    uchar a=packed[loc/2+j];x[j]=(float(a&15)-8.f)*scale;x[j+4]=(float(a>>4)-8.f)*scale;
 }
}
// For a long decode split each query/head across tiles of 128 past tokens.
// Tiles never straddle the immutable prefix and the BF16 sink + suffix.
kernel void kv_tile(ARG IN(1,float,q) IN(2,bfloat,k) IN(3,bfloat,v) IN(4,uchar,pk) IN(5,uchar,pv) OUT(6,float,part) GRID){
 uint tiles=(p.x+p.y+127)/128,tile=r%tiles,row=r/tiles,h=(row%16)/4;
 uint first=tile*128,end=min(first+128,p.x+row/16+1);
 if(first>=end)return;
 bool frozen=first<p.z;
 float query[8],z[8]={},scores[4]={};
 for(uint j=0;j<8;j++)query[j]=q[row*512+l*8+j];
 if(frozen)rotate256(query,l,false);
 float peak=-INFINITY;
 for(uint t=first;t<end;t++){
   float x[8];
   if(frozen)kv_read(pk,4*t+h,p.w,p.z,l,x);
   else for(uint j=0;j<8;j++)x[j]=k[(t-p.z)*1024+h*256+8*l+j];
   float dotp=0;for(uint j=0;j<8;j++)dotp+=x[j]*query[j];
   float s=simd_sum(dotp)*.0625f;
   peak=max(peak,s);
   if((t&31)==l)scores[(t-first)/32]=s;
 }
 float sum=0;
 for(uint i=0;i<4;i++){
   scores[i]=(first+32*i+l<end)?exp(scores[i]-peak):0.f;sum+=scores[i];
 }
 sum=simd_sum(sum);
 for(uint t=first;t<end;t++){
   float w=simd_shuffle(scores[(t-first)/32],ushort(t&31));
   float x[8];
   if(frozen)kv_read(pv,4*t+h,p.w,p.z,l,x);
   else for(uint j=0;j<8;j++)x[j]=v[(t-p.z)*1024+h*256+8*l+j];
   for(uint j=0;j<8;j++)z[j]+=w*x[j];
 }
 part+=r*258;
 if(!l){part[256]=peak;part[257]=sum;}
 for(uint j=0;j<8;j++)part[l*8+j]=z[j];
}
kernel void kv_merge(ARG IN(1,float,q) IN(2,float,part) OUT(3,float,y) GRID){
 if(p.x+r/16<2048)return;
 uint tiles=(p.x+p.y+127)/128,n=(p.x+r/16+128)/128;
 part+=r*tiles*258;
 float peak=-INFINITY;
 for(uint i=l;i<n;i+=32)peak=max(peak,part[i*258+256]);
 peak=simd_max(peak);
 float sum=0,exact[8]={},frozen[8]={};
 for(uint i=0;i<n;i++){
   float w=exp(part[i*258+256]-peak);sum+=w*part[i*258+257];
   for(uint j=0;j<8;j++){
     float a=w*part[i*258+8*l+j];
     if(i*128<p.z)frozen[j]+=a;else exact[j]+=a;
   }
 }
 if(p.z)rotate256(frozen,l,true);
 for(uint j=0;j<8;j++){
   uint ix=8*l+j;
   y[r*256+ix]=bf(bf((exact[j]+frozen[j])/sum)*bf(sig(q[r*512+256+ix])));
 }
}

// Long prefill uses BF16 products with FP32 accumulation. Four query heads
// share a scratch stripe, keeping temporary storage linear in history length.
kernel void chunk_q(ARG IN(1,float,q) OUT(2,bfloat,out) GRID){
 uint i=r*32+l;out[i]=i<p.y*4096?bfloat(q[i/256*512+i%256]):bfloat(0.f);
}
kernel void chunk_qk(ARG IN(1,bfloat,q) IN(2,bfloat,k) OUT(3,bfloat,scores) GRID){
 uint sg=l/32,g=r*4+sg,t=(g%(p.z/16))*16;
 uint block=g/(p.z/16),row=block%16*8,h=block/16;
 q+=row*4096+(p.w+h)*256;
 k+=t*1024+(p.w/4)*256;
 simdgroup_float8x8 a=make_filled_simdgroup_matrix<float,8,8>(0.f),b=a;
 for(uint j=0;j<256;j+=8){
   simdgroup_matrix<bfloat,8,8> x,y,z;
   simdgroup_load(x,q+j,4096);
   simdgroup_load(y,k+j,1024,ulong2(0),true);
   simdgroup_load(z,k+j+8192,1024,ulong2(0),true);
   simdgroup_multiply_accumulate(a,x,y,a);
   simdgroup_multiply_accumulate(b,x,z,b);
 }
 threadgroup float tmp[512];
 simdgroup_store(a,tmp+sg*128,16);
 simdgroup_store(b,tmp+sg*128+8,16);
 threadgroup_barrier(mem_flags::mem_threadgroup);
 for(uint i=l%32;i<128;i+=32){
   uint u=row+i/16,v=t+i%16;
   float s=v<=p.x+u&&u<p.y?tmp[sg*128+i]*.0625f:-INFINITY;
   scores[(h*128+u)*p.z+v]=bfloat(s);
 }
}
kernel void chunk_softmax(ARG OUT(1,bfloat,x) GRID){
 x+=r*p.z;
 if((r%128)>=p.y){for(uint i=l;i<p.z;i+=256)x[i]=bfloat(0.f);return;}
 threadgroup float tmp[8];
 float peak=-INFINITY;
 for(uint i=l;i<p.z;i+=256)peak=max(peak,float(x[i]));
 peak=simd_max(peak);if(!(l%32))tmp[l/32]=peak;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 peak=simd_max(tmp[l%8]);
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float denom=0;
 for(uint i=l;i<p.z;i+=256)denom+=exp(float(x[i])-peak);
 denom=simd_sum(denom);if(!(l%32))tmp[l/32]=denom;
 threadgroup_barrier(mem_flags::mem_threadgroup);
 float inv=1.f/simd_sum(l%32<8?tmp[l%8]:0.f);
 for(uint i=l;i<p.z;i+=256)x[i]=bfloat(exp(float(x[i])-peak)*inv);
}
kernel void chunk_pv(ARG IN(1,bfloat,scores) IN(2,bfloat,v) OUT(3,float,part) GRID){
 uint g=r*4+l/32,split=g/1024,h=(g/256)%4,t=(g/16)%16*8,j=(g%16)*16;
 uint start=split*2048,end=min(start+2048,p.z);
 scores+=(h*128+t)*p.z;
 v+=p.w/4*256+j;
 simdgroup_float8x8 a=make_filled_simdgroup_matrix<float,8,8>(0.f),b=a;
 for(uint k=start;k<end;k+=8){
   simdgroup_matrix<bfloat,8,8> x,y,z;
   simdgroup_load(x,scores+k,p.z);
   simdgroup_load(y,v+k*1024,1024);
   simdgroup_load(z,v+k*1024+8,1024);
   simdgroup_multiply_accumulate(a,x,y,a);
   simdgroup_multiply_accumulate(b,x,z,b);
 }
 part+=((split*4+h)*128+t)*256+j;
 simdgroup_store(a,part,256);simdgroup_store(b,part+8,256);
}
kernel void chunk_join(ARG IN(1,float,q) IN(2,float,part) OUT(3,float,y) GRID){
 uint i=r*32+l,t=i/256%128,h=i/32768,j=i%256;
 if(t>=p.y)return;
 float sum=0;
 for(uint k=0;k<(p.z+2047)/2048;k++)sum+=part[k*131072+i];
 uint row=t*16+p.w+h;
 y[row*256+j]=bf(bf(sum)*bf(sig(q[row*512+256+j])));
}
