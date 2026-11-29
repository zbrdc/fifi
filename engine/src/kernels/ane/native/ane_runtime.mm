// ane_runtime.mm — Generalized Apple Neural Engine (ANE) MIL runtime and page-aligned IOSurface
// bridge for Metal+ANE co-execution.
//
// Uses private AppleNeuralEngine APIs via objc_msgSend with selector probing, cross-process flock
// around model compilation, per-thread error reporting, and a noexcept exception boundary so no
// Objective-C or C++ exception ever crosses the extern "C" FFI boundary into Rust.
//
// All compute graphs use native ANE 1x1 `conv` over channel-major FP16 surfaces `[1, C, 1, S]`
// (S >= 32), avoiding the matmul channel-shift quirk while keeping intermediate SwiGLU activations
// resident in ANE on-chip SRAM.

#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <dlfcn.h>
#import <objc/message.h>
#import <objc/runtime.h>

#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mach/mach.h>
#include <memory>
#include <mutex>
#include <vector>

#include <fcntl.h>
#include <limits.h>
#include <sys/file.h>
#include <unistd.h>

namespace {

constexpr int kStatusOk = 0;
constexpr int kStatusInvalid = 1;
constexpr int kStatusUnavailable = 2;
constexpr int kStatusCompileFailed = 4;
constexpr int kStatusLoadFailed = 5;
constexpr int kStatusEvalFailed = 6;
constexpr int kStatusSurfaceFailed = 7;
constexpr int kStatusLockTimeout = 17;
constexpr int kStatusException = 100;

constexpr std::chrono::milliseconds kCompileLockTimeout{120000};
constexpr std::chrono::milliseconds kFreeLockTimeout{30000};
constexpr size_t kErrorCapacity = 512;

std::mutex g_ane_mutex;
thread_local char g_last_error[kErrorCapacity] = {0};

Class g_desc = Nil;
Class g_inmem = Nil;
Class g_request = Nil;
Class g_io = Nil;
bool g_loaded = false;

void set_error_text(const char *message) noexcept {
    snprintf(g_last_error, kErrorCapacity, "%s", message ? message : "unknown error");
}

void set_error_detail(const char *where, const char *kind, const char *detail) noexcept {
    snprintf(g_last_error, kErrorCapacity, "%s: %s: %s", where, kind,
             detail ? detail : "no detail");
}

void set_error_ns(const char *where, NSError *error) noexcept {
    NSString *desc = error ? [error description] : @"unknown error";
    snprintf(g_last_error, kErrorCapacity, "%s: %s", where,
             desc ? [desc UTF8String] : "unknown error");
}

void record_objc_exception(const char *where, NSException *exception) noexcept {
    @try {
        const char *name = [[exception name] UTF8String];
        const char *reason = [[exception reason] UTF8String];
        snprintf(g_last_error, kErrorCapacity, "%s: Objective-C exception %s: %s", where,
                 name ? name : "unnamed", reason ? reason : "no reason");
    } @catch (...) {
        set_error_detail(where, "Objective-C exception", "description unreadable");
    }
}

template <typename Body>
bool contain(const char *where, bool record, Body body) noexcept {
    try {
        @try {
            body();
            return true;
        } @catch (NSException *exception) {
            if (record) record_objc_exception(where, exception);
        }
    } catch (const std::exception &error) {
        if (record) set_error_detail(where, "C++ exception", error.what());
    } catch (...) {
        if (record) set_error_detail(where, "native exception", "unknown exception type");
    }
    return false;
}

template <typename Body>
int guarded(const char *where, Body body) noexcept {
    int status = kStatusException;
    @autoreleasepool {
        g_last_error[0] = '\0';
        if (!contain(where, true, [&] { status = body(); })) status = kStatusException;
    }
    return status;
}

template <typename Body>
int pooled(const char *where, Body body) noexcept {
    int status = kStatusException;
    @autoreleasepool {
        if (!contain(where, true, [&] { status = body(); })) status = kStatusException;
    }
    return status;
}

class ProcessLock {
  public:
    ProcessLock() = default;
    ProcessLock(const ProcessLock &) = delete;
    ProcessLock &operator=(const ProcessLock &) = delete;
    ~ProcessLock() { release(); }

    bool acquire(std::chrono::milliseconds timeout) noexcept {
        char path[PATH_MAX] = {0};
        const bool found = contain("ANE runtime lock path", true, [&] {
            @autoreleasepool {
                NSString *file = [NSTemporaryDirectory()
                    stringByAppendingPathComponent:@"inference-engine-ane-bridge.lock"];
                snprintf(path, sizeof(path), "%s", [file fileSystemRepresentation]);
            }
        });
        if (!found) return false;
        fd_ = open(path, O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd_ < 0) {
            snprintf(g_last_error, kErrorCapacity, "ANE runtime lock open failed: %s",
                     strerror(errno));
            return false;
        }
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        for (;;) {
            if (flock(fd_, LOCK_EX | LOCK_NB) == 0) return true;
            const int reason = errno;
            if (reason != EWOULDBLOCK && reason != EINTR) {
                snprintf(g_last_error, kErrorCapacity, "ANE runtime lock failed: %s",
                         strerror(reason));
                release();
                return false;
            }
            if (std::chrono::steady_clock::now() >= deadline) {
                set_error_text("timed out waiting for another process compiling an ANE program");
                release();
                return false;
            }
            usleep(20 * 1000);
        }
    }

    void release() noexcept {
        if (fd_ >= 0) {
            flock(fd_, LOCK_UN);
            close(fd_);
            fd_ = -1;
        }
    }

  private:
    int fd_ = -1;
};

class SurfaceLock {
  public:
    SurfaceLock(IOSurfaceRef surface, IOSurfaceLockOptions options) noexcept
        : surface_(surface),
          options_(options),
          status_(IOSurfaceLock(surface, options, nullptr)),
          held_(status_ == KERN_SUCCESS) {}
    SurfaceLock(const SurfaceLock &) = delete;
    SurfaceLock &operator=(const SurfaceLock &) = delete;
    ~SurfaceLock() {
        if (held_) IOSurfaceUnlock(surface_, options_, nullptr);
    }
    bool held() const { return held_; }
    kern_return_t lock_status() const { return status_; }
    kern_return_t unlock() noexcept {
        if (!held_) return KERN_SUCCESS;
        held_ = false;
        return IOSurfaceUnlock(surface_, options_, nullptr);
    }

  private:
    IOSurfaceRef surface_;
    IOSurfaceLockOptions options_;
    kern_return_t status_;
    bool held_;
};

class TempModelDir {
  public:
    explicit TempModelDir(NSString *path) : path_(path) {}
    TempModelDir(const TempModelDir &) = delete;
    TempModelDir &operator=(const TempModelDir &) = delete;
    ~TempModelDir() { remove(); }
    void remove() noexcept {
        if (path_ == nil) return;
        NSString *path = path_;
        path_ = nil;
        contain("ANE temp dir removal", false, [&] {
            [[NSFileManager defaultManager] removeItemAtPath:path error:nil];
        });
    }

  private:
    NSString *path_;
};

bool unload_model(id model, bool record) noexcept {
    return contain("ANE model unload", record, [&] {
        NSError *unused = nil;
        ((BOOL(*)(id, SEL, unsigned int, NSError **))objc_msgSend)(
            model, @selector(unloadWithQoS:error:), 21, &unused);
    });
}

class ModelLoadGuard {
  public:
    explicit ModelLoadGuard(id model) : model_(model) {}
    ModelLoadGuard(const ModelLoadGuard &) = delete;
    ModelLoadGuard &operator=(const ModelLoadGuard &) = delete;
    ~ModelLoadGuard() {
        if (armed_) unload_model(model_, false);
    }
    void disarm() { armed_ = false; }

  private:
    id model_;
    bool armed_ = true;
};

struct RequiredSelector {
    Class owner;
    const char *class_name;
    SEL selector;
    bool class_method;
};

bool ensure_ane() {
    if (g_loaded) return true;
    void *fw = dlopen(
        "/System/Library/PrivateFrameworks/AppleNeuralEngine.framework/AppleNeuralEngine",
        RTLD_NOW);
    const char *load_err = fw ? nullptr : dlerror();
    g_desc = NSClassFromString(@"_ANEInMemoryModelDescriptor");
    g_inmem = NSClassFromString(@"_ANEInMemoryModel");
    g_request = NSClassFromString(@"_ANERequest");
    g_io = NSClassFromString(@"_ANEIOSurfaceObject");
    if (!(g_desc && g_inmem && g_request && g_io)) {
        if (load_err) {
            set_error_detail("ANE private classes unavailable", "dlopen", load_err);
        } else {
            set_error_text("ANE private classes unavailable");
        }
        return false;
    }
    const RequiredSelector required[] = {
        {g_desc, "_ANEInMemoryModelDescriptor", @selector(modelWithMILText:weights:optionsPlist:),
         true},
        {g_inmem, "_ANEInMemoryModel", @selector(inMemoryModelWithDescriptor:), true},
        {g_inmem, "_ANEInMemoryModel", @selector(hexStringIdentifier), false},
        {g_inmem, "_ANEInMemoryModel", @selector(unloadWithQoS:error:), false},
        {g_inmem, "_ANEInMemoryModel", @selector(compileWithQoS:options:error:), false},
        {g_inmem, "_ANEInMemoryModel", @selector(loadWithQoS:options:error:), false},
        {g_inmem, "_ANEInMemoryModel", @selector(evaluateWithQoS:options:request:error:), false},
        {g_request, "_ANERequest",
         @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
         true},
        {g_io, "_ANEIOSurfaceObject", @selector(objectWithIOSurface:), true},
    };
    for (const RequiredSelector &item : required) {
        const bool ok = item.class_method
                            ? [item.owner respondsToSelector:item.selector]
                            : [item.owner instancesRespondToSelector:item.selector];
        if (!ok) {
            snprintf(g_last_error, kErrorCapacity,
                     "ANE private selector unavailable: %c[%s %s]", item.class_method ? '+' : '-',
                     item.class_name, sel_getName(item.selector));
            return false;
        }
    }
    g_loaded = true;
    return true;
}

// Builds a single-chunk ANE MIL BLOBFILE containing `count` raw IEEE-754 binary16 values.
NSData *make_fp16_blob(const uint16_t *values, size_t count) {
    if (values == nullptr || count == 0) {
        set_error_text("FP16 weight blob received empty input");
        return nil;
    }
    const size_t payload = count * 2;
    NSMutableData *data = [NSMutableData dataWithLength:128 + payload];
    if (data == nil) {
        set_error_text("FP16 weight blob allocation failed");
        return nil;
    }
    uint8_t *buf = static_cast<uint8_t *>([data mutableBytes]);
    const uint32_t count_val = 1u;
    const uint32_t version_val = 2u;
    std::memcpy(buf + 0, &count_val, 4);
    std::memcpy(buf + 4, &version_val, 4);
    uint8_t *ch = buf + 64;
    const uint32_t sentinel = 0xDEADBEEFu;
    const uint32_t dtype_fp16 = 1u;
    const uint64_t data_size = static_cast<uint64_t>(payload);
    const uint64_t data_offset = 128u;
    std::memcpy(ch + 0, &sentinel, 4);
    std::memcpy(ch + 4, &dtype_fp16, 4);
    std::memcpy(ch + 8, &data_size, 8);
    std::memcpy(ch + 16, &data_offset, 8);
    std::memcpy(buf + 128, values, payload);
    return static_cast<NSData *>(data);
}

struct WeightFile {
    NSString *rel_path;
    NSData *data;
};

struct AneProgramHandle {
    void *model = nullptr;        // CFBridgingRetain(_ANEInMemoryModel)
    void *cached_req = nullptr;   // CFBridgingRetain(_ANERequest)
    IOSurfaceRef cached_in = nullptr;
    IOSurfaceRef cached_out = nullptr;
    size_t in_bytes = 0;
    size_t out_bytes = 0;
};

void release_quietly(void *obj) noexcept {
    if (obj) {
        contain("ANE object release", false, [&] { CFRelease(obj); });
    }
}

struct ProgDeleter {
    void operator()(AneProgramHandle *h) const noexcept {
        if (!h) return;
        release_quietly(h->cached_req);
        release_quietly(h->model);
        delete h;
    }
};

using UniqueProg = std::unique_ptr<AneProgramHandle, ProgDeleter>;

int compile_mil_program(NSString *mil_text, const std::vector<WeightFile> &files, size_t in_bytes,
                        size_t out_bytes, void **out_prog) {
    if (!ensure_ane()) return kStatusUnavailable;
    NSData *mil = [mil_text dataUsingEncoding:NSUTF8StringEncoding];
    if (mil == nil) {
        set_error_text("ANE MIL text encoding failed");
        return kStatusCompileFailed;
    }
    NSMutableDictionary *weights_dict = [NSMutableDictionary dictionaryWithCapacity:files.size()];
    for (const WeightFile &wf : files) {
        NSString *key = [NSString stringWithFormat:@"@model_path/%@", wf.rel_path];
        weights_dict[key] = @{@"offset" : @0, @"data" : wf.data};
    }
    id desc = ((id(*)(Class, SEL, id, id, id))objc_msgSend)(
        g_desc, @selector(modelWithMILText:weights:optionsPlist:), mil, weights_dict, nil);
    if (desc == nil) {
        set_error_text("ANE descriptor creation returned nil");
        return kStatusCompileFailed;
    }
    id mdl = ((id(*)(Class, SEL, id))objc_msgSend)(
        g_inmem, @selector(inMemoryModelWithDescriptor:), desc);
    if (mdl == nil) {
        set_error_text("ANE inMemoryModel creation returned nil");
        return kStatusCompileFailed;
    }
    ModelLoadGuard load_guard(mdl);
    id hx = ((id(*)(id, SEL))objc_msgSend)(mdl, @selector(hexStringIdentifier));
    if (hx == nil || ![hx isKindOfClass:[NSString class]] || [hx length] == 0 ||
        [hx hasPrefix:@"."] || [hx rangeOfString:@"/"].location != NSNotFound) {
        set_error_text("ANE model identifier is missing or unsafe");
        return kStatusCompileFailed;
    }
    NSString *model_path = [NSTemporaryDirectory() stringByAppendingPathComponent:hx];
    TempModelDir model_dir(model_path);
    NSFileManager *fm = [NSFileManager defaultManager];
    NSError *err = nil;
    if (![fm createDirectoryAtPath:[model_path stringByAppendingPathComponent:@"weights"]
            withIntermediateDirectories:YES
                             attributes:@{NSFilePosixPermissions : @0700}
                                  error:&err]) {
        set_error_ns("ANE temp directory create", err);
        return kStatusCompileFailed;
    }
    if (![mil writeToFile:[model_path stringByAppendingPathComponent:@"model.mil"]
                  options:NSDataWritingAtomic
                    error:&err]) {
        set_error_ns("ANE model.mil write", err);
        return kStatusCompileFailed;
    }
    for (const WeightFile &wf : files) {
        if (![wf.data writeToFile:[model_path stringByAppendingPathComponent:wf.rel_path]
                          options:NSDataWritingAtomic
                            error:&err]) {
            set_error_ns("ANE weight blob write", err);
            return kStatusCompileFailed;
        }
    }
    if (!((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            mdl, @selector(compileWithQoS:options:error:), 21, @{}, &err)) {
        set_error_ns("ANE compile", err);
        return kStatusCompileFailed;
    }
    if (!((BOOL(*)(id, SEL, unsigned int, id, NSError **))objc_msgSend)(
            mdl, @selector(loadWithQoS:options:error:), 21, @{}, &err)) {
        set_error_ns("ANE load", err);
        return kStatusLoadFailed;
    }
    model_dir.remove();
    UniqueProg h(new (std::nothrow) AneProgramHandle());
    if (!h) {
        set_error_text("ANE program handle allocation failed");
        return kStatusLoadFailed;
    }
    h->model = (void *)CFBridgingRetain(mdl);
    h->in_bytes = in_bytes;
    h->out_bytes = out_bytes;
    load_guard.disarm();
    *out_prog = h.release();
    return kStatusOk;
}

NSString *mil_linear(size_t in_dim, size_t out_dim, size_t spatial) {
    NSMutableString *m = [NSMutableString string];
    [m appendString:@"program(1.3)\n"
                    @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
                    @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
                    @"{\"coremltools-version\", \"9.0\"}})]\n{\n"];
    [m appendFormat:@"    func main<ios18>(tensor<fp16, [1, %zu, 1, %zu]> x) {\n", in_dim,
                    spatial];
    [m appendString:@"        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"];
    [m appendString:@"        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"];
    [m appendString:@"        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"];
    [m appendString:@"        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"];
    [m appendString:@"        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"];
    [m appendFormat:@"        tensor<fp16, [%zu, %zu, 1, 1]> W = const()[name=string(\"W\"), "
                    @"val=tensor<fp16, [%zu, %zu, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/w.bin\"), offset=uint64(64)))];\n",
                    out_dim, in_dim, out_dim, in_dim];
    [m appendFormat:@"        tensor<fp16, [1, %zu, 1, %zu]> y = conv(dilations=dl, groups=gr, "
                    @"pad=pd, pad_type=pt, strides=st, weight=W, x=x)[name=string(\"y\")];\n",
                    out_dim, spatial];
    [m appendString:@"    } -> (y);\n}\n"];
    return [m copy];
}

NSString *mil_swiglu_mlp(size_t hidden, size_t inter, size_t spatial, bool has_gate_scale) {
    NSMutableString *m = [NSMutableString string];
    [m appendString:@"program(1.3)\n"
                    @"[buildInfo = dict<string, string>({{\"coremlc-component-MIL\", \"3510.2.1\"}, "
                    @"{\"coremlc-version\", \"3505.4.1\"}, {\"coremltools-component-milinternal\", \"\"}, "
                    @"{\"coremltools-version\", \"9.0\"}})]\n{\n"];
    [m appendFormat:@"    func main<ios18>(tensor<fp16, [1, %zu, 1, %zu]> x) {\n", hidden,
                    spatial];
    [m appendString:@"        string pt = const()[name=string(\"pt\"), val=string(\"valid\")];\n"];
    [m appendString:@"        tensor<int32, [2]> st = const()[name=string(\"st\"), val=tensor<int32, [2]>([1, 1])];\n"];
    [m appendString:@"        tensor<int32, [4]> pd = const()[name=string(\"pd\"), val=tensor<int32, [4]>([0, 0, 0, 0])];\n"];
    [m appendString:@"        tensor<int32, [2]> dl = const()[name=string(\"dl\"), val=tensor<int32, [2]>([1, 1])];\n"];
    [m appendString:@"        int32 gr = const()[name=string(\"gr\"), val=int32(1)];\n"];
    [m appendFormat:@"        tensor<fp16, [%zu, %zu, 1, 1]> Wg = const()[name=string(\"Wg\"), "
                    @"val=tensor<fp16, [%zu, %zu, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/wg.bin\"), offset=uint64(64)))];\n",
                    inter, hidden, inter, hidden];
    [m appendFormat:@"        tensor<fp16, [%zu, %zu, 1, 1]> Wu = const()[name=string(\"Wu\"), "
                    @"val=tensor<fp16, [%zu, %zu, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/wu.bin\"), offset=uint64(64)))];\n",
                    inter, hidden, inter, hidden];
    [m appendFormat:@"        tensor<fp16, [%zu, %zu, 1, 1]> Wd = const()[name=string(\"Wd\"), "
                    @"val=tensor<fp16, [%zu, %zu, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/wd.bin\"), offset=uint64(64)))];\n",
                    hidden, inter, hidden, inter];
    [m appendFormat:@"        tensor<fp16, [1, %zu, 1, %zu]> g = conv(dilations=dl, groups=gr, "
                    @"pad=pd, pad_type=pt, strides=st, weight=Wg, x=x)[name=string(\"g\")];\n",
                    inter, spatial];
    [m appendFormat:@"        tensor<fp16, [1, %zu, 1, %zu]> u = conv(dilations=dl, groups=gr, "
                    @"pad=pd, pad_type=pt, strides=st, weight=Wu, x=x)[name=string(\"u\")];\n",
                    inter, spatial];
    [m appendFormat:@"        tensor<fp16, [1, %zu, 1, %zu]> sg = sigmoid(x=g)[name=string(\"sg\")];\n",
                    inter, spatial];
    [m appendFormat:@"        tensor<fp16, [1, %zu, 1, %zu]> silu = mul(x=g, y=sg)[name=string(\"silu\")];\n",
                    inter, spatial];
    [m appendFormat:@"        tensor<fp16, [1, %zu, 1, %zu]> act = mul(x=silu, y=u)[name=string(\"act\")];\n",
                    inter, spatial];
    [m appendFormat:@"        tensor<fp16, [1, %zu, 1, %zu]> y = conv(dilations=dl, groups=gr, "
                    @"pad=pd, pad_type=pt, strides=st, weight=Wd, x=act)[name=string(\"y\")];\n",
                    hidden, spatial];
    if (has_gate_scale) {
        [m appendFormat:@"        tensor<fp16, [1, %zu, 1, 1]> Ws = const()[name=string(\"Ws\"), "
                        @"val=tensor<fp16, [1, %zu, 1, 1]>(BLOBFILE(path=string(\"@model_path/weights/ws.bin\"), offset=uint64(64)))];\n",
                        hidden, hidden];
        [m appendFormat:@"        tensor<fp16, [1, 1, 1, %zu]> sc = conv(dilations=dl, groups=gr, "
                        @"pad=pd, pad_type=pt, strides=st, weight=Ws, x=x)[name=string(\"sc\")];\n",
                        spatial];
        [m appendFormat:@"        tensor<fp16, [1, 1, 1, %zu]> sc_sig = sigmoid(x=sc)[name=string(\"sc_sig\")];\n",
                        spatial];
        [m appendFormat:@"        tensor<fp16, [1, %zu, 1, %zu]> yg = mul(x=y, y=sc_sig)[name=string(\"yg\")];\n",
                        hidden, spatial];
        [m appendString:@"    } -> (yg);\n}\n"];
    } else {
        [m appendString:@"    } -> (y);\n}\n"];
    }
    return [m copy];
}

}  // namespace

extern "C" {

int fifi_ane_last_error(char *buffer, size_t capacity) noexcept {
    if (!buffer || capacity == 0) return kStatusInvalid;
    snprintf(buffer, capacity, "%s", g_last_error);
    return kStatusOk;
}

int fifi_ane_is_available(int *out_available) noexcept {
    return guarded("fifi_ane_is_available", [&]() -> int {
        if (!out_available) return kStatusInvalid;
        std::lock_guard<std::mutex> lock(g_ane_mutex);
        *out_available = ensure_ane() ? 1 : 0;
        return kStatusOk;
    });
}

int fifi_ane_surface_new(size_t bytes, void **out_surface, size_t *out_alloc_bytes) noexcept {
    return guarded("fifi_ane_surface_new", [&]() -> int {
        if (bytes == 0 || !out_surface || !out_alloc_bytes) return kStatusInvalid;
        *out_surface = nullptr;
        *out_alloc_bytes = 0;
        vm_size_t page = 0;
        if (host_page_size(mach_host_self(), &page) != KERN_SUCCESS || page == 0) {
            set_error_text("failed to query host page size");
            return kStatusSurfaceFailed;
        }
        const size_t aligned = ((bytes + page - 1) / page) * page;
        IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)@{
            (id)kIOSurfaceWidth : @(aligned),
            (id)kIOSurfaceHeight : @1,
            (id)kIOSurfaceBytesPerElement : @1,
            (id)kIOSurfaceBytesPerRow : @(aligned),
            (id)kIOSurfaceAllocSize : @(aligned),
            (id)kIOSurfacePixelFormat : @0,
        });
        if (!surf) {
            set_error_text("IOSurfaceCreate returned null");
            return kStatusSurfaceFailed;
        }
        const size_t actual = IOSurfaceGetAllocSize(surf);
        if (actual < aligned) {
            CFRelease(surf);
            set_error_text("IOSurface allocation smaller than requested");
            return kStatusSurfaceFailed;
        }
        *out_surface = (void *)surf;
        *out_alloc_bytes = actual;
        return kStatusOk;
    });
}

void fifi_ane_surface_free(void *surface) noexcept {
    if (surface) {
        release_quietly(surface);
    }
}

int fifi_ane_surface_write_f32_to_f16(void *surface, const float *src, size_t rows, size_t cols,
                                      size_t spatial) noexcept {
    return guarded("fifi_ane_surface_write_f32_to_f16", [&]() -> int {
        if (!surface || !src || rows == 0 || cols == 0 || rows > spatial) return kStatusInvalid;
        IOSurfaceRef surf = static_cast<IOSurfaceRef>(surface);
        const size_t need = cols * spatial * 2;
        if (IOSurfaceGetAllocSize(surf) < need) return kStatusInvalid;
        SurfaceLock lock(surf, (IOSurfaceLockOptions)0);
        if (!lock.held()) {
            set_error_text("IOSurfaceLock failed for write");
            return kStatusSurfaceFailed;
        }
        _Float16 *dst = static_cast<_Float16 *>(IOSurfaceGetBaseAddress(surf));
        if (!dst) {
            set_error_text("IOSurface base address is null");
            return kStatusSurfaceFailed;
        }
        for (size_t c = 0; c < cols; ++c) {
            _Float16 *chan = dst + c * spatial;
            for (size_t t = 0; t < rows; ++t) {
                chan[t] = (_Float16)src[t * cols + c];
            }
            for (size_t t = rows; t < spatial; ++t) {
                chan[t] = (_Float16)0.0f;
            }
        }
        if (lock.unlock() != KERN_SUCCESS) {
            set_error_text("IOSurfaceUnlock failed after write");
            return kStatusSurfaceFailed;
        }
        return kStatusOk;
    });
}

int fifi_ane_surface_read_f16_to_f32(void *surface, float *dst, size_t rows, size_t cols,
                                     size_t spatial) noexcept {
    return guarded("fifi_ane_surface_read_f16_to_f32", [&]() -> int {
        if (!surface || !dst || rows == 0 || cols == 0 || rows > spatial) return kStatusInvalid;
        IOSurfaceRef surf = static_cast<IOSurfaceRef>(surface);
        const size_t need = cols * spatial * 2;
        if (IOSurfaceGetAllocSize(surf) < need) return kStatusInvalid;
        SurfaceLock lock(surf, kIOSurfaceLockReadOnly);
        if (!lock.held()) {
            set_error_text("IOSurfaceLock failed for read");
            return kStatusSurfaceFailed;
        }
        const _Float16 *src = static_cast<const _Float16 *>(IOSurfaceGetBaseAddress(surf));
        if (!src) {
            set_error_text("IOSurface base address is null");
            return kStatusSurfaceFailed;
        }
        for (size_t c = 0; c < cols; ++c) {
            const _Float16 *chan = src + c * spatial;
            for (size_t t = 0; t < rows; ++t) {
                dst[t * cols + c] = (float)chan[t];
            }
        }
        if (lock.unlock() != KERN_SUCCESS) {
            set_error_text("IOSurfaceUnlock failed after read");
            return kStatusSurfaceFailed;
        }
        return kStatusOk;
    });
}

int fifi_ane_linear_new(size_t in_dim, size_t out_dim, size_t spatial, const uint16_t *weight_f16,
                        void **out_prog) noexcept {
    if (!out_prog || !weight_f16 || in_dim == 0 || out_dim == 0 || spatial < 32) {
        return kStatusInvalid;
    }
    *out_prog = nullptr;
    ProcessLock plock;
    if (!plock.acquire(kCompileLockTimeout)) return kStatusLockTimeout;
    return guarded("fifi_ane_linear_new", [&]() -> int {
        std::lock_guard<std::mutex> lock(g_ane_mutex);
        return pooled("fifi_ane_linear_new", [&]() -> int {
            NSData *w_blob = make_fp16_blob(weight_f16, out_dim * in_dim);
            if (w_blob == nil) return kStatusCompileFailed;
            NSString *mil = mil_linear(in_dim, out_dim, spatial);
            std::vector<WeightFile> files = {{@"weights/w.bin", w_blob}};
            return compile_mil_program(mil, files, in_dim * spatial * 2, out_dim * spatial * 2,
                                       out_prog);
        });
    });
}

int fifi_ane_swiglu_mlp_new(size_t hidden, size_t inter, size_t spatial, const uint16_t *w_gate_f16,
                            const uint16_t *w_up_f16, const uint16_t *w_down_f16,
                            const uint16_t *w_scale_f16, void **out_prog) noexcept {
    if (!out_prog || !w_gate_f16 || !w_up_f16 || !w_down_f16 || hidden == 0 || inter == 0 ||
        spatial < 32) {
        return kStatusInvalid;
    }
    *out_prog = nullptr;
    ProcessLock plock;
    if (!plock.acquire(kCompileLockTimeout)) return kStatusLockTimeout;
    return guarded("fifi_ane_swiglu_mlp_new", [&]() -> int {
        std::lock_guard<std::mutex> lock(g_ane_mutex);
        return pooled("fifi_ane_swiglu_mlp_new", [&]() -> int {
            NSData *bg = make_fp16_blob(w_gate_f16, inter * hidden);
            NSData *bu = make_fp16_blob(w_up_f16, inter * hidden);
            NSData *bd = make_fp16_blob(w_down_f16, hidden * inter);
            if (bg == nil || bu == nil || bd == nil) return kStatusCompileFailed;
            std::vector<WeightFile> files = {
                {@"weights/wg.bin", bg},
                {@"weights/wu.bin", bu},
                {@"weights/wd.bin", bd},
            };
            const bool has_scale = (w_scale_f16 != nullptr);
            if (has_scale) {
                NSData *bs = make_fp16_blob(w_scale_f16, hidden);
                if (bs == nil) return kStatusCompileFailed;
                files.push_back({@"weights/ws.bin", bs});
            }
            NSString *mil = mil_swiglu_mlp(hidden, inter, spatial, has_scale);
            const size_t io_bytes = hidden * spatial * 2;
            return compile_mil_program(mil, files, io_bytes, io_bytes, out_prog);
        });
    });
}

int fifi_ane_eval(void *prog, void *in_surface, void *out_surface, uint64_t *out_ns) noexcept {
    return guarded("fifi_ane_eval", [&]() -> int {
        if (!prog || !in_surface || !out_surface) return kStatusInvalid;
        AneProgramHandle *h = static_cast<AneProgramHandle *>(prog);
        IOSurfaceRef in_s = static_cast<IOSurfaceRef>(in_surface);
        IOSurfaceRef out_s = static_cast<IOSurfaceRef>(out_surface);
        if (IOSurfaceGetAllocSize(in_s) < h->in_bytes ||
            IOSurfaceGetAllocSize(out_s) < h->out_bytes) {
            set_error_text("IOSurface smaller than compiled ANE program I/O");
            return kStatusInvalid;
        }
        std::lock_guard<std::mutex> lock(g_ane_mutex);
        return pooled("fifi_ane_eval", [&]() -> int {
            if (h->cached_req == nullptr || h->cached_in != in_s || h->cached_out != out_s) {
                id w_in = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
                    g_io, @selector(objectWithIOSurface:), in_s);
                id w_out = ((id(*)(Class, SEL, IOSurfaceRef))objc_msgSend)(
                    g_io, @selector(objectWithIOSurface:), out_s);
                if (w_in == nil || w_out == nil) {
                    set_error_text("ANE IOSurface wrapper creation failed");
                    return kStatusEvalFailed;
                }
                id req = ((id(*)(Class, SEL, id, id, id, id, id, id, id))objc_msgSend)(
                    g_request,
                    @selector(requestWithInputs:inputIndices:outputs:outputIndices:weightsBuffer:perfStats:procedureIndex:),
                    @[ w_in ], @[ @0 ], @[ w_out ], @[ @0 ], nil, nil, @0);
                if (req == nil) {
                    set_error_text("ANE request creation failed");
                    return kStatusEvalFailed;
                }
                release_quietly(h->cached_req);
                h->cached_req = (void *)CFBridgingRetain(req);
                h->cached_in = in_s;
                h->cached_out = out_s;
            }
            const auto t0 = std::chrono::steady_clock::now();
            NSError *err = nil;
            BOOL ok = ((BOOL(*)(id, SEL, unsigned int, id, id, NSError **))objc_msgSend)(
                (__bridge id)h->model, @selector(evaluateWithQoS:options:request:error:), 21, @{},
                (__bridge id)h->cached_req, &err);
            const auto t1 = std::chrono::steady_clock::now();
            if (!ok) {
                set_error_ns("ANE evaluate", err);
                return kStatusEvalFailed;
            }
            if (out_ns) {
                *out_ns = static_cast<uint64_t>(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count());
            }
            return kStatusOk;
        });
    });
}

int fifi_ane_prog_free(void *prog) noexcept {
    if (!prog) return kStatusOk;
    ProcessLock plock;
    (void)plock.acquire(kFreeLockTimeout);
    return guarded("fifi_ane_prog_free", [&]() -> int {
        UniqueProg h(static_cast<AneProgramHandle *>(prog));
        std::lock_guard<std::mutex> lock(g_ane_mutex);
        return pooled("fifi_ane_prog_free", [&]() -> int {
            int status = kStatusOk;
            if (h->model != nullptr && !unload_model((__bridge id)h->model, true)) {
                status = kStatusException;
            }
            h.reset();
            return status;
        });
    });
}

}  // extern "C"
