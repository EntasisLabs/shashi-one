// Single inference thread. Only framework handles and Metal API calls live here.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static id<MTLComputePipelineState> pipelines[64];
static id<MTLBuffer> buffers[8192];
static unsigned used;
static id<MTLCommandBuffer> command, prefix;
static id<MTLComputeCommandEncoder> enc;
int gpu_init(const char *src) {
    @autoreleasepool {
        dev=MTLCreateSystemDefaultDevice();
        if(!dev || ![dev hasUnifiedMemory]) return 0;
        queue=[dev newCommandQueue];
        MTLCompileOptions *opts=[MTLCompileOptions new];
        opts.mathMode=MTLMathModeSafe;
        NSError *error=nil;
        lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:src] options:opts error:&error];
        if(!lib) {NSLog(@"%@",error);return 0;}
        return queue!=nil;
    }
}
int gpu_pipeline(unsigned index,const char *name) {
    @autoreleasepool {
        if(index>=64) return 0;
        NSError *error=nil;
        id<MTLFunction> fn=[lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if(!fn) return 0;
        pipelines[index]=[dev newComputePipelineStateWithFunction:fn error:&error];
        if(!pipelines[index]) {NSLog(@"%@",error);return 0;}
        return pipelines[index].threadExecutionWidth==32 && pipelines[index].maxTotalThreadsPerThreadgroup>=32;
    }
}
static size_t allocated;
unsigned long gpu_size(void){return allocated;}
unsigned gpu_buf(const void *p,size_t n) {
    @autoreleasepool {
        if(used>=8191||!n)return 0;
        id<MTLBuffer> b=p?[dev newBufferWithBytes:p length:n options:MTLResourceStorageModeShared]:[dev newBufferWithLength:n options:MTLResourceStorageModeShared];
        if(!b) return 0;
        allocated+=n;buffers[++used]=b;
        return used;
    }
}
void gpu_zero(unsigned i) {memset(buffers[i].contents,0,buffers[i].length);}
float *gpu_ptr(unsigned i) {return buffers[i].contents;}
void gpu_begin(void) {
    @autoreleasepool {
        command=[queue commandBuffer];
        enc=[command computeCommandEncoder];
    }
}
void gpu_call(unsigned index,unsigned groups,unsigned threads,const unsigned *params,const unsigned *args,unsigned n) {
    [enc setComputePipelineState:pipelines[index]];
    [enc setBytes:params length:16 atIndex:0];
    for(unsigned j=0;j<n;++j)[enc setBuffer:buffers[args[j]] offset:0 atIndex:j+1];
    [enc dispatchThreadgroups:MTLSizeMake(groups,1,1) threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
}
// Submit the first layers while Rust encodes the rest on the same queue.
void gpu_flush(void) {
    @autoreleasepool {
        [enc endEncoding];enc=nil;
        prefix=command;
        [prefix commit];
        gpu_begin();
    }
}
int gpu_end(void) {
    @autoreleasepool {
        [enc endEncoding]; enc=nil;
        [command commit]; [command waitUntilCompleted];
        int ok=command.status==MTLCommandBufferStatusCompleted;
        if(prefix){
            [prefix waitUntilCompleted];
            if(prefix.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",prefix.error);ok=0;}
            prefix=nil;
        }
        if(!ok) NSLog(@"%@",command.error);
        command=nil;return ok;
    }
}

// Synchronous staging buffers are popped in reverse allocation order.
void gpu_pop(unsigned i) {
    if (!i || i != used || command != nil) abort();
    allocated-=buffers[i].length;buffers[used--]=nil;
}

// Rebind a cache handle between completed command buffers. During packing
// only the two exact regions survive. No handle is visible to another worker.
int gpu_replace(unsigned slot, size_t size, size_t sink, size_t skip, size_t tail) {
    @autoreleasepool {
        if (!slot || slot>used || !size || command || prefix) return 0;
        id<MTLBuffer> old=buffers[slot];
        if (sink+tail>size || sink+skip+tail>old.length) return 0;
        if (size==old.length && !skip) return 1;
        id<MTLBuffer> fresh=[dev newBufferWithLength:size options:MTLResourceStorageModeShared];
        if (!fresh) return 0;
        if(sink) memcpy(fresh.contents,old.contents,sink);
        if(tail) memcpy((char*)fresh.contents+sink,(char*)old.contents+sink+skip,tail);
        allocated-=old.length;
        allocated+=size;
        buffers[slot]=fresh;
        return 1;
    }
}
