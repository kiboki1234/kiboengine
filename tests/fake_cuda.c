// Controlador de NVIDIA simulado sobre RAM, para probar kiboengine/swarm_gpu.py sin tarjeta.
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stddef.h>
#include "../kiboengine/swarm_gpu.c"
#ifdef TENSOR  // una tarjeta con núcleos tensoriales: fake_tensor.c
void sure_all(int, const short*, const float*, const float*, const void*, float*, int, int, int, int, int);
static int sures = 0; int fake_sures(void) { return sures; }
int cuDeviceGetAttribute(int* v, int what, int d) { *v = what == 75 ? 8 : 0; return 0; }
#endif
#define M(d) ((void*)(uintptr_t)(d))
static size_t room=(size_t)600<<20, used=0; static int fail=-1, launches=0; static double skew=0;
static volatile int vigils=0; int fake_vigils(void) { return vigils; }
void fake_full(void) { room = used; } // no queda nada libre hasta fake_set
int fake_count(void) { return launches; }
void fake_set(int f, double s) { fail = f; launches = 0; skew = s; used = 0; room = (size_t)600 << 20; }
int cuInit(unsigned f){return 0;} int cuDeviceGet(int*d,int i){*d=0;return 0;}
int cuCtxCreate_v2(void**c,unsigned f,int d){*c=(void*)1;return 0;} int cuCtxDestroy_v2(void*c){used=0;return 0;}
int cuModuleLoadData(void**m,const char*p){*m=(void*)2;return strstr(p,".entry kibo_row(")||strstr(p,".entry kibo_sure12(")?0:218;}
static const char* names[] = {"", "kibo_row", "kibo_lanes", "kibo_dense", "kibo_fold", "kibo_gate", "kibo_silu", "kibo_row4", "kibo_lanes4", "kibo_gelu", "kibo_flip", "kibo_flat4", "kibo_flat6", "kibo_heads", "kibo_keep", "kibo_score", "kibo_peak", "kibo_soft", "kibo_blend", "kibo_shrink", "kibo_crowd", "kibo_narrow", "kibo_tall", "kibo_lanes_tall", "kibo_vigil", "kibo_turn3", "kibo_walk1", "kibo_walk2", "kibo_bytes3", "kibo_trit4", "kibo_fold3", "kibo_add3", "kibo_slim3", "kibo_conv3", "kibo_delta3", "kibo_close3", "kibo_asks3", "kibo_leave3", "kibo_flat3", "kibo_tile0", "kibo_tile1", "kibo_tile2", "kibo_tile3", "kibo_match", "kibo_weigh", "kibo_mingle", "kibo_tile4", "kibo_crowdk", "kibo_narrowk", "kibo_tilek", "kibo_silu2", "kibo_split", "kibo_settle", "kibo_join", "kibo_slender", "kibo_stir", "kibo_recall", "kibo_level", "kibo_drift", "kibo_seal", "kibo_pick", "kibo_tile5", "kibo_poise", "kibo_allot", "kibo_bulge", "kibo_hoard", "kibo_sure2", "kibo_sure8", "kibo_sure12", "kibo_sure13", "kibo_sure14"};
int cuCtxSynchronize(void){return 0;}
int cuCtxSetCurrent(void*c){return 0;} int cuStreamQuery(void*s){return 0;}
int cuModuleGetFunction(void**f,void*m,const char*n){for(int i=1;i<71;i++)if(!strcmp(n,names[i])){*f=(void*)(uintptr_t)i;return 0;}return 500;}
int cuMemGetInfo_v2(size_t*f,size_t*t){*f=room-used;*t=room;return 0;}
// Como la de verdad: rechaza copias que se salen de lo reservado.
static uint64_t from[65536]; static size_t many[65536]; static int spots=0;
static void note(uint64_t p,size_t n){int i=0;while(i<spots&&from[i]!=p)i++;if(i==65536)return;from[i]=p;many[i]=n;if(i==spots)spots++;}
static int inside(uint64_t p,size_t n){for(int i=spots;i--;)if(p>=from[i]&&p+n<=from[i]+many[i])return 1;return 0;}
int cuMemFree_v2(uint64_t p){for(int i=0;i<spots;i++)if(from[i]==p){used-=many[i]<used?many[i]:used;many[i]=0;}free(M(p));return 0;}
int cuMemAlloc_v2(uint64_t*p,size_t n){if(used+n>room)return 2;used+=n;*p=(uintptr_t)malloc(n);note(*p,n);return 0;}
int cuMemcpyHtoD_v2(uint64_t d,const void*s,size_t n){if(!inside(d,n))return 1;memcpy(M(d),s,n);return 0;}
int cuMemFreeHost(void*p){free(p);return 0;}
int cuMemHostAlloc(void**p,size_t n,unsigned f){*p=malloc(n);return 0;}
int cuStreamCreate(void**s,unsigned f){*s=(void*)4;return 0;} int cuStreamWaitEvent(void*s,void*e,unsigned f){return 0;}
int cuEventCreate(void**e,unsigned f){*e=(void*)3;return 0;} int cuEventRecord(void*e,void*s){return 0;} int cuEventSynchronize(void*e){return 0;}
int cuMemcpyDtoHAsync_v2(void*d,uint64_t s,size_t n,void*q){if(!inside(s,n))return 1;memcpy(d,M(s),n);return 0;}
int cuMemcpyHtoDAsync_v2(uint64_t d,const void*s,size_t n,void*q){if(!inside(d,n))return 1;memcpy(M(d),s,n);return 0;}
int cuMemcpyDtoH_v2(void*d,uint64_t s,size_t n){if(!inside(s,n))return 1;memcpy(d,M(s),n);return 0;}
// Las fases entre barreras: todos los hilos de un grupo terminan una antes de empezar la siguiente.
static void tiles(int kind,int blocks,const float*x,const void*w,const u8*sc,const float*bias,float*y,int rows,int cols,int n){
  int across=(rows+ROWS-1)/ROWS; static Sums s[TILE];
#define ALL for(int i=TILE;i--;)
  for(int b=blocks;b--;){ int row=b%across*ROWS, token=b/across*TOKENS; memset(s,0,sizeof s);
    for(int c=0;c<cols;c+=SPAN){ for(int i=0;i<TOKENS*SPAN;i++)box_x[i]=1e30f; ALL tile_load(i,kind,x,w,sc,rows,cols,n,row,token,c); ALL tile_work(i,&s[i]); }
    for(int h=0;h<2;h++)for(int l=1;l<8;l*=2){ ALL tile_give(i,&s[i],l,h); ALL tile_take(i,&s[i],l,h); }
    ALL tile_out(i,&s[i],bias,y,rows,n,row,token); } }
static void match(int blocks,const float*q,const float*k,float*sc,int qs,int seen,int wide,int d,int each,int start,int first,int n,int window){
  int across=(seen+63)/64; static Sums s[TILE];
  for(int b=blocks;b--;){ int k0=b%across*64,q0=b/across*32; memset(s,0,sizeof s);
    for(int c=0;c<d;c+=SPAN){ ALL match_load(i,q,k,qs,seen,d,q0,k0,c); ALL match_work(i,&s[i]); }
    ALL match_give(i,&s[i]);
    ALL match_out(i,&s[i],sc,qs,seen,wide,each,start,first,n,window,q0,k0); } }
static void weigh(int blocks,float*sc,const float*sinks,float*inv,int qs,int wide,int each,int start,int first,int window,float scale){
  for(int b=blocks;b--;){ ALL weigh_peak(i,sc,qs,wide,each,start,first,window,scale,b*32); ALL weigh_sum(i,sc,sinks,qs,wide,each,start,first,window,scale,b*32); ALL weigh_out(i,inv,qs,each,start,first,window,b*32); } }
static void mingle(int blocks,const float*sc,const float*inv,const float*v,float*out,int qs,int seen,int wide,int d,int each,int start,int first,int window){
  int across=(d+63)/64; static Mix m[TILE];
  for(int b=blocks;b--;){ int d0=b%across*64,q0=b/across*ASKS; memset(m,0,sizeof m);
    for(int t=0;t<seen;t+=STEP){ ALL mingle_load(i,sc,inv,v,qs,seen,wide,d,q0,d0,t); ALL mingle_work(i,&m[i],each,start,first,window,q0,t); }
    ALL mingle_out(i,&m[i],out,qs,d,q0,d0); } }
int cuLaunchKernel(void*f,unsigned gx,unsigned gy,unsigned gz,unsigned bx,unsigned by,unsigned bz,unsigned sm,void*st,void**p,void**e){
  if((int)(uintptr_t)f==24){vigils++;return 0;} launches++; if(fail>=0&&launches>fail)return 999;
#define P(i) M(*(uint64_t*)p[i])
#define N(i) (*(int*)p[i])
  int threads=gx*bx;
  switch((int)(uintptr_t)f){
  case 1: if(threads<N(5))return 1; kibo_rows(P(0),P(1),P(2),P(3),P(4),N(5),N(6)); if(skew)((float*)P(4))[0]+=skew; return 0;
  // Al revés, para que ningún hilo dependa del orden.
  case 5: for(int i=threads;i--;)gate(i,P(0),P(1),N(2)); return 0;
  case 7: for(int r=0;r<N(3);r++)((float*)P(2))[r]=row_q4(P(0),P(1),r,N(4)); return 0;
  case 9: for(int i=threads;i--;)gelu(i,P(0),P(1),N(2),N(3)); return 0;
#define EACH(call) for(int i=threads;i--;)call; return 0;
#define F(i) ((float*)P(i))
  case 10: EACH(flip(i,P(0),P(1),N(2),N(3),N(4),N(5)))
  case 11: EACH(flat4(i,P(0),P(1),P(2),N(3),N(4)))
  case 12: EACH(flat6(i,P(0),P(1),P(2),N(3),N(4)))
  case 13: EACH(heads(i,P(0),P(1),P(2),P(3),P(4),P(5),P(6),N(7),N(8),N(9),N(10),N(11),N(12),*(float*)p[13]))
  case 14: EACH(keep_kv(i,P(0),P(1),P(2),N(3),N(4),N(5),N(6),N(7)))
  case 15: EACH(score(i,P(0),P(1),P(2),N(3),N(4),N(5),N(6),N(7)))
  case 16: EACH(peak(i,P(0),P(1),N(2),N(3)))
  case 17: EACH(soft(i,P(0),P(1),N(2),N(3)))
  case 18: EACH(blend(i,P(0),P(1),P(2),N(3),N(4),N(5),N(6),N(7)))
  case 19: EACH(shrink(i,P(0),P(1),P(2),N(3)))
#define E(i) (*(uint64_t*)p[i])
  case 20: EACH(crowd(i,P(0),P(1),P(2),N(3),N(4),N(5),N(6),N(7),E(8),E(9),E(10),E(11),E(12),E(13),E(14),E(15)))
  case 21: EACH(narrow(i,P(0),P(1),P(2),N(3),N(4)))
  case 47: EACH(crowd_k(i,P(0),P(1),P(2),P(3),N(4),N(5),N(6),N(7),N(8),N(9),E(10),E(11),E(12),E(13),E(14),E(15),E(16),E(17)))
  case 48: EACH(narrow_k(i,P(0),P(1),P(2),P(3),N(4),N(5)))
  case 49: if(bx!=TILE)return 1; tiles(N(6),gx,P(0),P(1),0,0,P(2),N(3),N(4),N(5)); return 0;
  case 50: EACH(silu2(i,P(0),P(1),N(2),N(3)))
  case 51: EACH(split(i,P(0),P(1),P(2),P(3),N(4),N(5),N(6),N(7),N(8),*(float*)p[9]))
  case 52: EACH(settle(i,P(0),P(1),P(2),P(3),N(4),N(5),*(float*)p[6]))
  case 53: EACH(join(i,P(0),P(1),N(2),N(3),N(4)))
  case 22: EACH(tall(i,P(0),P(1),P(2),N(3),N(4)))
#define R(i) (*(float*)p[i])
  case 54: EACH(slender(i,P(0),P(1),P(2),P(3),N(4)))
  case 55: EACH(stir(i,P(0),P(1),P(2),P(3),N(4),N(5)))
  case 56: EACH(recall(i,P(0),P(1),N(2),N(3)))
  case 57: EACH(level(i,P(0),N(1),N(2),N(3),N(4),R(5)))
  case 60: EACH(pick(i,P(0),P(1),P(2),N(3),N(4)))
  case 58: EACH(drift(i,P(0),P(1),P(2),P(3),N(4),N(5),N(6),N(7)))
  case 59: EACH(seal(i,P(0),P(1),P(2),P(3),N(4),N(5),N(6),N(7),N(8),R(9)))
  case 25: EACH(turn3(i,P(0),P(1),N(2),N(3),N(4),N(5)))
  case 26: EACH(walk1(i,P(0),P(1),P(2),P(3),P(4),N(5),N(6),N(7)))
  case 27: EACH(walk2(i,P(0),P(1),P(2),P(3),P(4),N(5),N(6),N(7),R(8)))
  case 28: EACH(bytes3(i,P(0),P(1),P(2),P(3),N(4)))
  case 29: EACH(trit4(i,P(0),P(1),P(2),P(3),P(4),N(5),N(6),N(7)))
  case 30: EACH(fold3(i,P(0),P(1),N(2),N(3)))
  case 31: EACH(add3(i,P(0),P(1),N(2)))
  case 32: EACH(slim3(i,P(0),P(1),P(2),P(3),N(4),N(5)))
  case 33: EACH(conv3(i,P(0),P(1),P(2),P(3),N(4),N(5)))
  case 34: EACH(delta3(i,P(0),P(1),P(2),P(3),P(4),P(5),N(6),N(7),N(8),N(9),R(10)))
  case 35: EACH(close3(i,P(0),P(1),P(2),P(3),N(4),N(5),N(6),N(7),R(8)))
  case 36: EACH(asks3(i,P(0),P(1),P(2),P(3),P(4),P(5),N(6),N(7),N(8),N(9),N(10),N(11),R(12)))
  case 37: EACH(leave3(i,P(0),P(1),P(2),N(3),N(4)))
  case 38: EACH(flat3(i,P(0),P(1),P(2),P(3),N(4),N(5)))
  case 39: case 40: case 41: case 42: if(bx!=TILE)return 1; tiles((int)(uintptr_t)f-39,gx,P(0),P(1),P(2),P(3),P(4),N(5),N(6),N(7)); return 0;
  case 61: if(bx!=TILE)return 1; tiles(HALF,gx,P(0),P(1),P(2),P(3),P(4),N(5),N(6),N(7)); return 0;
  case 62: EACH(poise(i,P(0),P(1),P(2),N(3),N(4),R(5)))
  case 63: EACH(allot(i,P(0),P(1),P(2),P(3),N(4),N(5),N(6),N(7),N(8)))
  case 64: EACH(bulge(i,P(0),P(1),N(2),N(3)))
#ifdef TENSOR
  case 66: case 67: case 68: case 69: case 70: {
    static const int kinds[] = {2, 8, 12, 13, 14};
    if (bx != 256) return 1;
    sures++; sure_all(gx,P(0),P(1),P(2),P(3),P(4),N(5),N(6),N(7),kinds[(int)(uintptr_t)f-66],N(8)); return 0;
  }
#endif
  case 65: EACH(hoard(i,P(0),P(1),P(2),N(3),N(4)))
  case 46: if(bx!=TILE)return 1; tiles(TALL,gx,P(0),P(1),P(2),P(3),P(4),N(5),N(6),N(7)); return 0;
  case 43: if(bx!=TILE)return 1; match(gx,P(0),P(1),P(2),N(3),N(4),N(5),N(6),N(7),N(8),N(9),N(10),N(11)); return 0;
  case 44: if(bx!=TILE)return 1; weigh(gx,P(0),P(1),P(2),N(3),N(4),N(5),N(6),N(7),N(8),*(float*)p[9]); return 0;
  case 45: if(bx!=TILE)return 1; mingle(gx,P(0),P(1),P(2),P(3),N(4),N(5),N(6),N(7),N(8),N(9),N(10),N(11)); return 0;
  case 6: for(int i=threads;i--;)silu(i,P(0),P(1),P(2),N(3)); return 0;
  }
  return 1; }
