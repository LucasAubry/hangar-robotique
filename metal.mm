#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mutex>
#include <cstring>

static id<MTLDevice> device;
static id<MTLCommandQueue> queue;
static id<MTLComputePipelineState> pipeline;
static std::once_flag initOnce;
static const char* kernel=R"METAL(
#include <metal_stdlib>
using namespace metal;
uint mixbits(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; return x ^ (x >> 16);
}
float perturb(uint seed) {return float(mixbits(seed) & 0x00ffffffu)/16777215.f;}
kernel void screen(const device float2* grasps [[buffer(0)]],
                   device float* scores [[buffer(1)]], uint index [[thread_position_in_grid]]) {
    // Shared perturbations yield comparable predictions for each candidate.
    uint variant=index/128u, seed=index%128u;
    float2 g=grasps[variant];
    float centre=(perturb(seed+100u)-.5f)*.012f;
    float halfWidth=.014f+(perturb(seed+200u)-.5f)*.003f;
    float cubeHeight=2.f*halfWidth;
    float z=g.y+.002f+(perturb(seed+300u)-.5f)*.004f;
    float contactHeight=max(0.f,min(z+.010f,cubeHeight)-max(z-.010f,0.f));
    float fixedEdge=g.x+.000f;
    float jawGap=.095f;
    float cubeX=centre;
    float slip=0.f;
    float friction=.45f+perturb(seed+400u)*.8f;
    // Planar closing proxy: the mobile jaw pushes the cube towards the fixed jaw.
    for(uint step=0;step<40u;step++){
        jawGap-=.0021f;
        float movingEdge=g.x+jawGap;
        cubeX=min(cubeX,movingEdge-halfWidth);
        float squeeze=max(0.f,fixedEdge-(cubeX-halfWidth));
        float hold=friction*min(1.f,squeeze/.004f)*contactHeight/.020f;
        slip=max(slip,hold);
    }
    float approach=clamp((centre-halfWidth-fixedEdge+.007f)/.009f,0.f,1.f);
    float floorPenalty=clamp((z-.004f)/.006f,0.f,1.f);
    scores[index]=slip*approach*floorPenalty;
}
)METAL";

extern "C" int metal_ready() {
    std::call_once(initOnce, [] {
        @autoreleasepool {
            device=MTLCreateSystemDefaultDevice();
            if (!device) return;
            NSError* err=nil;
            auto library=[device newLibraryWithSource:[NSString stringWithUTF8String:kernel] options:nil error:&err];
            if (!library) return;
            pipeline=[device newComputePipelineStateWithFunction:[library newFunctionWithName:@"screen"] error:&err];
            queue=[device newCommandQueue];
        }
    });
    return pipeline!=nil && queue!=nil;
}
extern "C" int metal_rank(const float* grasps, unsigned count, float* results) {
    @autoreleasepool {
        if (!metal_ready() || !count || count>8192) return 0;
        auto input=[device newBufferWithBytes:grasps length:sizeof(float)*count*2 options:MTLResourceStorageModeShared];
        auto out=[device newBufferWithLength:sizeof(float)*count*128 options:MTLResourceStorageModeShared];
        if (!input||!out) return 0;
        auto cmd=[queue commandBuffer];
        auto enc=[cmd computeCommandEncoder];[enc setComputePipelineState:pipeline];
        [enc setBuffer:input offset:0 atIndex:0];[enc setBuffer:out offset:0 atIndex:1];
        [enc dispatchThreads:MTLSizeMake(count*128,1,1) threadsPerThreadgroup:MTLSizeMake(pipeline.threadExecutionWidth,1,1)];
        [enc endEncoding];[cmd commit];[cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted)return 0;
        const float* p=(const float*)out.contents;
        for(unsigned i=0;i<count;i++){float sum=0; for(unsigned j=0;j<128;j++)sum+=p[i*128+j];results[i]=sum/128.f;}
        return 1;
    }
}
