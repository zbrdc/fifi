// inference_metal bridge: the device and its queue, buffers, compute pipelines and command
// buffers, which Rust opens, fills a dispatch at a time, commits and waits for. Objective-C++,
// compiled by build.rs under the feature native-metal.
//
// Handles. Every handle Rust holds is an object the bridge retains for it: a +1 under automatic
// reference counting, released once by inference_metal_object_free. Rust never retains or
// releases on its own.
//
// Exception boundary. Rust declares every entry point as extern "C", so a foreign exception
// that leaves the bridge is undefined behavior in Rust. Every entry point is noexcept and runs
// its body through guarded(), which catches NSException, C++ and other exceptions, stores the
// text in the per-thread error slot and returns kStatusException. The autorelease pool drains
// there, after the handlers ran.

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mach/mach.h>

// One handle that carries the device and the queue every launch is encoded on. Objective-C
// declarations live at global scope, outside the anonymous namespace below.
@interface FifiMetalRuntime : NSObject
@property(readonly, nonatomic) id<MTLDevice> device;
@property(readonly, nonatomic) id<MTLCommandQueue> queue;
@property(readonly, nonatomic) NSMutableDictionary<NSString *, id<MTLLibrary>> *libraries;
- (instancetype)initWithDevice:(id<MTLDevice>)device queue:(id<MTLCommandQueue>)queue;
@end

@implementation FifiMetalRuntime
- (instancetype)initWithDevice:(id<MTLDevice>)device queue:(id<MTLCommandQueue>)queue {
    self = [super init];
    if (self) {
        _device = device;
        _queue = queue;
        _libraries = [NSMutableDictionary dictionary];
    }
    return self;
}
@end

// One command buffer plus its lazily-opened serial compute encoder. Reusing one serial
// MTLComputeCommandEncoder across consecutive compute dispatches preserves Metal's automatic
// hazard tracking on tracked MTLBuffers while eliminating per-dispatch encoder creation/teardown.
// Any blit fill, commit, or deallocation ends the active compute encoder first.
@interface FifiMetalCommand : NSObject
@property(readonly, nonatomic) id<MTLCommandBuffer> buffer;
@property(strong, nonatomic) id<MTLComputeCommandEncoder> compute;
@property(strong, nonatomic) id<MTLComputePipelineState> lastPipeline;
@property(assign, nonatomic) size_t lastThreadgroupBytes;
@property(assign, nonatomic) size_t computeEncoders;
@property(readonly, nonatomic) BOOL perDispatchEncoder;
- (instancetype)initWithBuffer:(id<MTLCommandBuffer>)buffer perDispatch:(BOOL)perDispatch;
- (void)endCompute;
@end

@implementation FifiMetalCommand
- (instancetype)initWithBuffer:(id<MTLCommandBuffer>)buffer perDispatch:(BOOL)perDispatch {
    self = [super init];
    if (self) {
        _buffer = buffer;
        _compute = nil;
        _lastPipeline = nil;
        _lastThreadgroupBytes = 0;
        _computeEncoders = 0;
        _perDispatchEncoder = perDispatch;
    }
    return self;
}

- (void)endCompute {
    if (_compute != nil) {
        [_compute endEncoding];
        _compute = nil;
        _lastPipeline = nil;
        _lastThreadgroupBytes = 0;
    }
}

- (void)dealloc {
    [self endCompute];
}
@end

namespace {

constexpr int kStatusOk = 0;
constexpr int kStatusInvalid = 1;
constexpr int kStatusFailed = 2;
constexpr int kStatusCommandBuffer = 3;
constexpr int kStatusNoDevice = 4;
constexpr int kStatusException = 100;

constexpr size_t kErrorCapacity = 512;
thread_local char g_last_error[kErrorCapacity] = {0};

void set_error(const char *where, const char *detail) noexcept {
    snprintf(g_last_error, kErrorCapacity, "%s: %s", where, detail ? detail : "no detail");
}

void set_error_ns(const char *where, NSString *detail) noexcept {
    set_error(where, detail ? [detail UTF8String] : nullptr);
}

id<MTLDevice> device_of(void *runtime) {
    return runtime ? ((__bridge FifiMetalRuntime *)runtime).device : nil;
}

template <typename Body>
bool contain(const char *where, Body body) noexcept {
    try {
        @try {
            body();
            return true;
        } @catch (NSException *exception) {
            set_error_ns(where, exception.reason);
        }
    } catch (const std::exception &error) {
        set_error(where, error.what());
    } catch (...) {
        set_error(where, "an exception that carries no text");
    }
    return false;
}

template <typename Body>
int guarded(const char *where, Body body) noexcept {
    g_last_error[0] = 0;
    int status = kStatusFailed;
    bool completed = false;
    @autoreleasepool {
        completed = contain(where, [&] { status = body(); });
    }
    return completed ? status : kStatusException;
}

bool valid_grid(const size_t *grid, const size_t *per_threadgroup) {
    for (int i = 0; i < 3; ++i) {
        if (grid[i] == 0 || grid[i] > UINT32_MAX || per_threadgroup[i] == 0 ||
            per_threadgroup[i] > UINT32_MAX) {
            return false;
        }
    }
    return true;
}

bool is_open(id<MTLCommandBuffer> command) {
    const MTLCommandBufferStatus status = command.status;
    return status == MTLCommandBufferStatusNotEnqueued || status == MTLCommandBufferStatusEnqueued;
}

}  // namespace

extern "C" {

int inference_metal_last_error(char *buffer, size_t capacity) noexcept {
    if (buffer == nullptr || capacity == 0) {
        return kStatusInvalid;
    }
    snprintf(buffer, capacity, "%s", g_last_error);
    return kStatusOk;
}

int inference_metal_runtime_new(void **out) noexcept {
    return guarded("runtime_new", [&]() -> int {
        if (out == nullptr) {
            return kStatusInvalid;
        }
        *out = nullptr;
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (device == nil) {
            set_error("runtime_new", "no Metal device");
            return kStatusNoDevice;
        }
        id<MTLCommandQueue> queue = [device newCommandQueue];
        if (queue == nil) {
            set_error("runtime_new", "the device gave no command queue");
            return kStatusFailed;
        }
        FifiMetalRuntime *runtime = [[FifiMetalRuntime alloc] initWithDevice:device queue:queue];
        *out = (__bridge_retained void *)runtime;
        return kStatusOk;
    });
}

void inference_metal_object_free(void *object) noexcept {
    @autoreleasepool {
        id held = (__bridge_transfer id)object;
        (void)held;
    }
}

int inference_metal_buffer_new(void *runtime, size_t bytes, void **out) noexcept {
    return guarded("buffer_new", [&]() -> int {
        id<MTLDevice> device = device_of(runtime);
        if (device == nil || out == nullptr || bytes == 0) {
            return kStatusInvalid;
        }
        *out = nullptr;
        id<MTLBuffer> buffer =
            [device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (buffer == nil) {
            set_error("buffer_new", "the device gave no buffer");
            return kStatusFailed;
        }
        std::memset(buffer.contents, 0, buffer.length);
        *out = (__bridge_retained void *)buffer;
        return kStatusOk;
    });
}

// The host virtual memory page size used by zero-copy mapped buffers, in bytes.
int inference_metal_page_size(size_t *out) noexcept {
    return guarded("page_size", [&]() -> int {
        if (out == nullptr) {
            return kStatusInvalid;
        }
        vm_size_t page = 0;
        if (host_page_size(mach_host_self(), &page) != KERN_SUCCESS || page == 0) {
            set_error("page_size", "the page size is unknown");
            return kStatusFailed;
        }
        *out = static_cast<size_t>(page);
        return kStatusOk;
    });
}

// The longest buffer the device gives, in bytes: a no-copy buffer over a longer storage would
// throw. No failure: the device reports it.
int inference_metal_max_buffer_length(void *runtime, size_t *out) noexcept {
    return guarded("max_buffer_length", [&]() -> int {
        id<MTLDevice> device = device_of(runtime);
        if (device == nil || out == nullptr) {
            return kStatusInvalid;
        }
        *out = device.maxBufferLength;
        return kStatusOk;
    });
}

// Recommended maximum working-set size in bytes reported by Metal for this device.
int inference_metal_recommended_max_working_set_size(void *runtime, size_t *out) noexcept {
    return guarded("recommended_max_working_set_size", [&]() -> int {
        id<MTLDevice> device = device_of(runtime);
        if (device == nil || out == nullptr) {
            return kStatusInvalid;
        }
        *out = static_cast<size_t>(device.recommendedMaxWorkingSetSize);
        return kStatusOk;
    });
}

// Device name UTF-8 bytes reported by Metal (e.g. "Apple M4 Max"), truncated to `capacity - 1`
// with a trailing NUL byte when `capacity > 0`. Writes the copied byte length to `*out_len`.
int inference_metal_device_name(void *runtime, char *buffer, size_t capacity, size_t *out_len) noexcept {
    return guarded("device_name", [&]() -> int {
        id<MTLDevice> device = device_of(runtime);
        if (device == nil || buffer == nullptr || capacity == 0 || out_len == nullptr) {
            return kStatusInvalid;
        }
        const char *name = device.name ? device.name.UTF8String : "";
        if (name == nullptr) {
            name = "";
        }
        const size_t full = std::strlen(name);
        const size_t copied = full < (capacity - 1) ? full : (capacity - 1);
        if (copied > 0) {
            std::memcpy(buffer, name, copied);
        }
        buffer[copied] = '\0';
        *out_len = copied;
        return kStatusOk;
    });
}

// A buffer with no copy over storage the caller owns and keeps mapped for the buffer's life:
// the pages of a mapped file. Metal wants an address at a page boundary and a length that is
// a multiple of the page size: the length is cut down to one, so the bytes of the last partial
// page are not covered. Nothing here keeps the device from writing; the caller's storage rule
// is read-only.
int inference_metal_buffer_wrap(void *runtime, void *storage, size_t bytes, size_t *wrapped,
                                void **out) noexcept {
    return guarded("buffer_wrap", [&]() -> int {
        id<MTLDevice> device = device_of(runtime);
        if (device == nil || storage == nullptr || out == nullptr || wrapped == nullptr) {
            return kStatusInvalid;
        }
        *out = nullptr;
        *wrapped = 0;
        vm_size_t page = 0;
        if (host_page_size(mach_host_self(), &page) != KERN_SUCCESS || page == 0) {
            set_error("buffer_wrap", "the page size is unknown");
            return kStatusFailed;
        }
        const uintptr_t address = reinterpret_cast<uintptr_t>(storage);
        if (address % page != 0) {
            set_error("buffer_wrap", "the storage does not start at a page boundary");
            return kStatusInvalid;
        }
        const size_t length = bytes - bytes % page;
        if (length == 0) {
            set_error("buffer_wrap", "the storage is shorter than a page");
            return kStatusInvalid;
        }
        id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:storage
                                                         length:length
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:nil];
        if (buffer == nil) {
            set_error("buffer_wrap", "the device gave no buffer over the storage");
            return kStatusFailed;
        }
        *wrapped = length;
        *out = (__bridge_retained void *)buffer;
        return kStatusOk;
    });
}

// A writable zero-copy MTLBuffer sharing the physical pages of a page-aligned IOSurfaceRef
// (e.g. an ANE input/output surface). Retains the IOSurfaceRef for the MTLBuffer's lifetime
// and releases it in the Metal buffer deallocator.
int inference_metal_buffer_wrap_iosurface(void *runtime, void *iosurface, size_t *wrapped,
                                          void **out) noexcept {
    return guarded("buffer_wrap_iosurface", [&]() -> int {
        id<MTLDevice> device = device_of(runtime);
        if (device == nil || iosurface == nullptr || out == nullptr || wrapped == nullptr) {
            return kStatusInvalid;
        }
        *out = nullptr;
        *wrapped = 0;
        vm_size_t page = 0;
        if (host_page_size(mach_host_self(), &page) != KERN_SUCCESS || page == 0) {
            set_error("buffer_wrap_iosurface", "the page size is unknown");
            return kStatusFailed;
        }
        IOSurfaceRef surf = static_cast<IOSurfaceRef>(iosurface);
        void *storage = IOSurfaceGetBaseAddress(surf);
        const size_t alloc = IOSurfaceGetAllocSize(surf);
        const uintptr_t address = reinterpret_cast<uintptr_t>(storage);
        if (storage == nullptr || address % page != 0 || alloc < page) {
            set_error("buffer_wrap_iosurface", "IOSurface is not page-aligned or shorter than a page");
            return kStatusInvalid;
        }
        const size_t length = alloc - alloc % page;
        CFRetain(surf);
        id<MTLBuffer> buffer = [device newBufferWithBytesNoCopy:storage
                                                         length:length
                                                        options:MTLResourceStorageModeShared
                                                    deallocator:^(void *, NSUInteger) {
                                                        CFRelease(surf);
                                                    }];
        if (buffer == nil) {
            CFRelease(surf);
            set_error("buffer_wrap_iosurface", "the device gave no buffer over the IOSurface");
            return kStatusFailed;
        }
        *wrapped = length;
        *out = (__bridge_retained void *)buffer;
        return kStatusOk;
    });
}

uint8_t *inference_metal_buffer_contents(void *buffer) noexcept {
    @autoreleasepool {
        return buffer ? static_cast<uint8_t *>(((__bridge id<MTLBuffer>)buffer).contents)
                      : nullptr;
    }
}

int inference_metal_kernel_new(void *runtime, const char *source, const char *name, void **out,
                               size_t *max_threads) noexcept {
    return guarded("kernel_new", [&]() -> int {
        FifiMetalRuntime *rt = (__bridge FifiMetalRuntime *)runtime;
        id<MTLDevice> device = device_of(runtime);
        if (device == nil || source == nullptr || name == nullptr || out == nullptr ||
            max_threads == nullptr) {
            return kStatusInvalid;
        }
        *out = nullptr;
        *max_threads = 0;
        NSError *error = nil;
        NSString *source_ns = [NSString stringWithUTF8String:source];
        if (source_ns == nil) {
            set_error("kernel_new", "shader source is not valid UTF-8");
            return kStatusInvalid;
        }
        // Cache compiled MTLLibrary per runtime keyed by full UTF-8 source text so multi-entry
        // .metal files parse and compile once per context instead of once per kernel entry point.
        id<MTLLibrary> library = nil;
        @synchronized(rt) {
            library = rt.libraries[source_ns];
        }
        if (library == nil) {
            // Safe math, as the CUDA adapter's resident kernels compile without fast math, and the
            // default math mode follows the SDK's language version. The math mode exists from
            // macOS 15; the Boolean before it carries the same switch.
            MTLCompileOptions *options = [[MTLCompileOptions alloc] init];
            if (@available(macOS 15.0, *)) {
                options.mathMode = MTLMathModeSafe;
            } else {
                options.fastMathEnabled = NO;
            }
            id<MTLLibrary> compiled = [device newLibraryWithSource:source_ns
                                                           options:options
                                                             error:&error];
            if (compiled == nil) {
                // The compile log names the line and column of each error; the description alone
                // says only that the build failed. The SDK declares no constant for the log's key,
                // so its documented name stands here.
                NSString *logs = error.userInfo[@"compileLogs"];
                set_error_ns("kernel_new: the shader did not compile",
                             logs.length > 0 ? logs : error.localizedDescription);
                return kStatusFailed;
            }
            @synchronized(rt) {
                id<MTLLibrary> existing = rt.libraries[source_ns];
                if (existing != nil) {
                    library = existing;
                } else {
                    rt.libraries[source_ns] = compiled;
                    library = compiled;
                }
            }
        }
        id<MTLFunction> function =
            [library newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (function == nil) {
            set_error("kernel_new", "no function of that name in the shader");
            return kStatusInvalid;
        }
        id<MTLComputePipelineState> pipeline =
            [device newComputePipelineStateWithFunction:function error:&error];
        if (pipeline == nil) {
            set_error_ns("kernel_new: the pipeline did not build", error.localizedDescription);
            return kStatusFailed;
        }
        *out = (__bridge_retained void *)pipeline;
        *max_threads = static_cast<size_t>(pipeline.maxTotalThreadsPerThreadgroup);
        return kStatusOk;
    });
}

int inference_metal_command_new(void *runtime, void **out) noexcept {
    return guarded("command_new", [&]() -> int {
        FifiMetalRuntime *holder = (__bridge FifiMetalRuntime *)runtime;
        if (holder == nil || holder.queue == nil || out == nullptr) {
            return kStatusInvalid;
        }
        *out = nullptr;
        id<MTLCommandBuffer> command = [holder.queue commandBuffer];
        if (command == nil) {
            set_error("command_new", "the queue gave no command buffer");
            return kStatusFailed;
        }
        const char *env = std::getenv("FIFI_METAL_PER_DISPATCH_ENCODER");
        const BOOL per_dispatch = (env != nullptr && env[0] == '1' && env[1] == '\0');
        FifiMetalCommand *wrapped =
            [[FifiMetalCommand alloc] initWithBuffer:command perDispatch:per_dispatch];
        *out = (__bridge_retained void *)wrapped;
        return kStatusOk;
    });
}

// Reuses one serial compute encoder across consecutive compute dispatches on tracked buffers;
// any blit fill, commit, or drop closes the compute encoder first. Set
// `FIFI_METAL_PER_DISPATCH_ENCODER=1` to force per-dispatch encoder teardown for A/B timing.
// `threadgroup_bytes` is the threadgroup memory of index 0 for every dispatch, 0 for none.
int inference_metal_command_dispatch(void *held, void *kernel, void *const *buffers,
                                     const size_t *offsets, size_t count, const void *bytes,
                                     size_t bytes_len, const size_t *grid,
                                     const size_t *per_threadgroup, size_t repeats,
                                     size_t threadgroup_bytes) noexcept {
    return guarded("command_dispatch", [&]() -> int {
        FifiMetalCommand *cmd = (__bridge FifiMetalCommand *)held;
        id<MTLComputePipelineState> pipeline = (__bridge id<MTLComputePipelineState>)kernel;
        if (cmd == nil || cmd.buffer == nil || pipeline == nil || buffers == nullptr ||
            offsets == nullptr || count == 0 || count > 30 || bytes == nullptr || bytes_len == 0 ||
            bytes_len > 4096 || grid == nullptr || per_threadgroup == nullptr || repeats == 0 ||
            repeats > (1u << 20) || !valid_grid(grid, per_threadgroup)) {
            return kStatusInvalid;
        }
        const size_t group = per_threadgroup[0] * per_threadgroup[1] * per_threadgroup[2];
        if (group > static_cast<size_t>(pipeline.maxTotalThreadsPerThreadgroup)) {
            return kStatusInvalid;
        }
        if (threadgroup_bytes > static_cast<size_t>(pipeline.device.maxThreadgroupMemoryLength)) {
            return kStatusInvalid;
        }
        for (size_t i = 0; i < count; ++i) {
            if (buffers[i] == nullptr || offsets[i] % 4 != 0) {
                return kStatusInvalid;
            }
        }
        if (!is_open(cmd.buffer)) {
            set_error("command_dispatch", "the command buffer is committed: it takes no dispatch");
            return kStatusInvalid;
        }
        id<MTLComputeCommandEncoder> encoder = cmd.compute;
        if (encoder == nil) {
            encoder = [cmd.buffer computeCommandEncoder];
            if (encoder == nil) {
                set_error("command_dispatch", "the command buffer gave no compute encoder");
                return kStatusFailed;
            }
            cmd.compute = encoder;
            cmd.lastPipeline = nil;
            cmd.lastThreadgroupBytes = 0;
            cmd.computeEncoders += 1;
        }
        if (cmd.lastPipeline != pipeline) {
            [encoder setComputePipelineState:pipeline];
            cmd.lastPipeline = pipeline;
        }
        // Metal gives a kernel no threadgroup memory unless its length is set: a dispatch
        // without it runs and reads zeros.
        if (threadgroup_bytes > 0 && cmd.lastThreadgroupBytes != threadgroup_bytes) {
            [encoder setThreadgroupMemoryLength:threadgroup_bytes atIndex:0];
            cmd.lastThreadgroupBytes = threadgroup_bytes;
        }
        for (size_t i = 0; i < count; ++i) {
            [encoder setBuffer:(__bridge id<MTLBuffer>)buffers[i] offset:offsets[i] atIndex:i];
        }
        [encoder setBytes:bytes length:bytes_len atIndex:count];
        const MTLSize threads = MTLSizeMake(grid[0], grid[1], grid[2]);
        const MTLSize per_group =
            MTLSizeMake(per_threadgroup[0], per_threadgroup[1], per_threadgroup[2]);
        for (size_t r = 0; r < repeats; ++r) {
            [encoder dispatchThreads:threads threadsPerThreadgroup:per_group];
        }
        if (cmd.perDispatchEncoder) {
            [cmd endCompute];
        }
        return kStatusOk;
    });
}

// Encodes a fill of `bytes` bytes with zero at byte `offset` of the buffer, behind the work
// encoded before it. Closes any open compute encoder before opening the blit encoder.
int inference_metal_command_fill(void *held, void *buffer, size_t offset, size_t bytes) noexcept {
    return guarded("command_fill", [&]() -> int {
        FifiMetalCommand *cmd = (__bridge FifiMetalCommand *)held;
        id<MTLBuffer> target = (__bridge id<MTLBuffer>)buffer;
        if (cmd == nil || cmd.buffer == nil || target == nil || bytes == 0) {
            return kStatusInvalid;
        }
        if (offset > target.length || bytes > target.length - offset) {
            return kStatusInvalid;
        }
        if (!is_open(cmd.buffer)) {
            set_error("command_fill", "the command buffer is committed: it takes no fill");
            return kStatusInvalid;
        }
        [cmd endCompute];
        id<MTLBlitCommandEncoder> encoder = [cmd.buffer blitCommandEncoder];
        if (encoder == nil) {
            set_error("command_fill", "the command buffer gave no blit encoder");
            return kStatusFailed;
        }
        [encoder fillBuffer:target range:NSMakeRange(offset, bytes) value:0];
        [encoder endEncoding];
        return kStatusOk;
    });
}

int inference_metal_command_copy(void *held, void *src_buffer, size_t src_offset,
                                 void *dst_buffer, size_t dst_offset, size_t bytes) noexcept {
    return guarded("command_copy", [&]() -> int {
        FifiMetalCommand *cmd = (__bridge FifiMetalCommand *)held;
        id<MTLBuffer> src = (__bridge id<MTLBuffer>)src_buffer;
        id<MTLBuffer> dst = (__bridge id<MTLBuffer>)dst_buffer;
        if (cmd == nil || cmd.buffer == nil || src == nil || dst == nil || bytes == 0) {
            return kStatusInvalid;
        }
        if (src_offset > src.length || bytes > src.length - src_offset ||
            dst_offset > dst.length || bytes > dst.length - dst_offset) {
            return kStatusInvalid;
        }
        if (src == dst && src_offset < dst_offset + bytes && dst_offset < src_offset + bytes) {
            set_error("command_copy", "overlapping ranges within one buffer");
            return kStatusInvalid;
        }
        if (!is_open(cmd.buffer)) {
            set_error("command_copy", "the command buffer is committed: it takes no copy");
            return kStatusInvalid;
        }
        [cmd endCompute];
        id<MTLBlitCommandEncoder> encoder = [cmd.buffer blitCommandEncoder];
        if (encoder == nil) {
            set_error("command_copy", "the command buffer gave no blit encoder");
            return kStatusFailed;
        }
        [encoder copyFromBuffer:src
                   sourceOffset:src_offset
                       toBuffer:dst
              destinationOffset:dst_offset
                           size:bytes];
        [encoder endEncoding];
        return kStatusOk;
    });
}

int inference_metal_command_commit(void *held) noexcept {
    return guarded("command_commit", [&]() -> int {
        FifiMetalCommand *cmd = (__bridge FifiMetalCommand *)held;
        if (cmd == nil || cmd.buffer == nil) {
            return kStatusInvalid;
        }
        if (!is_open(cmd.buffer)) {
            set_error("command_commit", "the command buffer is committed already");
            return kStatusInvalid;
        }
        [cmd endCompute];
        [cmd.buffer commit];
        return kStatusOk;
    });
}

// Returns the number of compute encoders opened on this command buffer so far.
int inference_metal_command_encoder_count(void *held, size_t *out) noexcept {
    return guarded("command_encoder_count", [&]() -> int {
        FifiMetalCommand *cmd = (__bridge FifiMetalCommand *)held;
        if (cmd == nil || out == nullptr) {
            return kStatusInvalid;
        }
        *out = cmd.computeEncoders;
        return kStatusOk;
    });
}

// Returns the GPU time of the command buffer in nanoseconds, 0 when the device reports none.
int inference_metal_command_wait(void *held, uint64_t *gpu_ns) noexcept {
    return guarded("command_wait", [&]() -> int {
        FifiMetalCommand *cmd = (__bridge FifiMetalCommand *)held;
        if (cmd == nil || cmd.buffer == nil || gpu_ns == nullptr) {
            return kStatusInvalid;
        }
        if (is_open(cmd.buffer)) {
            set_error("command_wait", "the command buffer is not committed");
            return kStatusInvalid;
        }
        [cmd.buffer waitUntilCompleted];
        if (cmd.buffer.status != MTLCommandBufferStatusCompleted) {
            set_error_ns("command_wait: the command buffer did not complete",
                         cmd.buffer.error.localizedDescription);
            return kStatusCommandBuffer;
        }
        const CFTimeInterval start = cmd.buffer.GPUStartTime;
        const CFTimeInterval end = cmd.buffer.GPUEndTime;
        *gpu_ns = end > start ? static_cast<uint64_t>((end - start) * 1e9) : 0;
        return kStatusOk;
    });
}

}  // extern "C"
