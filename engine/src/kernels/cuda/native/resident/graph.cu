/*
 * Stream capture, instantiate, launch, and event-record node swaps of executable graphs behind the
 * C ABI in graph.h. One graph per step; the code uses the ordinary CUDA runtime capture and graph
 * API.
 *
 * Every exported function has C linkage, takes and returns C types only, and wraps its body in
 * try/catch, like the other adapter files. capture_begin and capture_end report their failures at
 * INFERENCE_CUDA_STAGE_CAPTURE; the Rust side keeps the closed list of statuses that do not latch
 * the backend. graph_launch is launch-only. The only synchronize here is the one in
 * graph_exec_destroy (an executable graph is destroyed only after the device is known to be
 * idle).
 */
#include <cuda_runtime.h>

#include <stddef.h>
#include <stdlib.h>

#include "abi.h"
#include "device.h"
#include "resident/graph.h"

namespace {

struct GraphEventTable {
    cudaGraph_t graph;
    cudaGraphNode_t *nodes;
    void **initial_events;
    size_t count;
};

int finish(const Failure &failure, int *out_stage) {
    report_stage(out_stage, failure.stage);
    return (int)failure.err;
}

void destroy_event_table(GraphEventTable *table, bool destroy_graph) {
    if (table == NULL) {
        return;
    }
    if (destroy_graph && table->graph != NULL) {
        (void)cudaGraphDestroy(table->graph);
    }
    free(table->nodes);
    free(table->initial_events);
    free(table);
}

/* Returns the index of ptr in events[0..count], or count when absent. */
size_t find_event_index(void *const *events, size_t count, void *ptr) {
    for (size_t i = 0; i < count; ++i) {
        if (events[i] == ptr) {
            return i;
        }
    }
    return count;
}

/* Allocates and populates table for all cudaGraphNodeTypeEventRecord nodes in graph.
 * Checks node types once and refuses to retain template graphs with duplicate event handles
 * (which cannot be swapped bijectively). Transfers ownership of graph to *out_table only when
 * event_count > 0, all initial events are unique, and no failure occurs. */
void collect_event_nodes(cudaGraph_t graph, size_t total_nodes, GraphEventTable **out_table,
                         size_t *out_event_nodes, Failure &failure) {
    *out_table = NULL;
    *out_event_nodes = 0;
    if (total_nodes == 0) {
        return;
    }
    cudaGraphNode_t *all_nodes = (cudaGraphNode_t *)calloc(total_nodes, sizeof(cudaGraphNode_t));
    cudaGraphNode_t *event_nodes = (cudaGraphNode_t *)calloc(total_nodes, sizeof(cudaGraphNode_t));
    if (all_nodes == NULL || event_nodes == NULL) {
        free(all_nodes);
        free(event_nodes);
        failure.record(cudaErrorMemoryAllocation, INFERENCE_CUDA_STAGE_CAPTURE);
        return;
    }
    size_t fetched = total_nodes;
    failure.record(cudaGraphGetNodes(graph, all_nodes, &fetched), INFERENCE_CUDA_STAGE_CAPTURE);
    size_t event_count = 0;
    for (size_t i = 0; i < fetched && failure.ok(); ++i) {
        cudaGraphNodeType node_type = cudaGraphNodeTypeEmpty;
        failure.record(cudaGraphNodeGetType(all_nodes[i], &node_type),
                       INFERENCE_CUDA_STAGE_CAPTURE);
        if (failure.ok() && node_type == cudaGraphNodeTypeEventRecord) {
            event_nodes[event_count++] = all_nodes[i];
        }
    }
    free(all_nodes);
    if (!failure.ok() || event_count == 0) {
        free(event_nodes);
        return;
    }
    GraphEventTable *table = (GraphEventTable *)calloc(1, sizeof(GraphEventTable));
    if (table == NULL) {
        free(event_nodes);
        failure.record(cudaErrorMemoryAllocation, INFERENCE_CUDA_STAGE_CAPTURE);
        return;
    }
    table->nodes = (cudaGraphNode_t *)calloc(event_count, sizeof(cudaGraphNode_t));
    table->initial_events = (void **)calloc(event_count, sizeof(void *));
    if (table->nodes == NULL || table->initial_events == NULL) {
        destroy_event_table(table, false);
        free(event_nodes);
        failure.record(cudaErrorMemoryAllocation, INFERENCE_CUDA_STAGE_CAPTURE);
        return;
    }
    size_t filled = 0;
    bool duplicate_event = false;
    for (size_t i = 0; i < event_count && failure.ok(); ++i) {
        cudaEvent_t ev = NULL;
        failure.record(cudaGraphEventRecordNodeGetEvent(event_nodes[i], &ev),
                       INFERENCE_CUDA_STAGE_CAPTURE);
        if (!failure.ok()) {
            break;
        }
        if (ev == NULL) {
            destroy_event_table(table, false);
            free(event_nodes);
            failure.record(cudaErrorInvalidValue, INFERENCE_CUDA_STAGE_CAPTURE);
            return;
        }
        if (find_event_index(table->initial_events, filled, (void *)ev) != filled) {
            duplicate_event = true;
            break;
        }
        table->nodes[filled] = event_nodes[i];
        table->initial_events[filled] = (void *)ev;
        ++filled;
    }
    free(event_nodes);
    if (!failure.ok() || duplicate_event) {
        // Unswappable duplicate-event graphs release the template graph immediately.
        destroy_event_table(table, false);
        return;
    }
    table->graph = graph;
    table->count = filled;
    *out_table = table;
    *out_event_nodes = filled;
}

/* Validates that orig_events and new_events have no NULLs, no duplicates, and map bijectively onto
 * table->initial_events before any CUDA call. */
bool valid_event_swap(const GraphEventTable *table, void *const *orig_events,
                      void *const *new_events, size_t count) {
    if (count == 0 || count != table->count) {
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (orig_events[i] == NULL || new_events[i] == NULL) {
            return false;
        }
        for (size_t j = 0; j < i; ++j) {
            if (orig_events[j] == orig_events[i] || new_events[j] == new_events[i]) {
                return false;
            }
        }
        if (find_event_index(table->initial_events, table->count, orig_events[i]) == table->count) {
            return false;
        }
    }
    return true;
}

/* Instantiates graph into *exec and reads its node count; records the first failure. */
void instantiate(cudaGraph_t graph, cudaGraphExec_t *exec, size_t *nodes, Failure &failure) {
    failure.record(cudaGraphGetNodes(graph, NULL, nodes), INFERENCE_CUDA_STAGE_CAPTURE);
    if (failure.ok()) {
        failure.record(cudaGraphInstantiate(exec, graph, 0), INFERENCE_CUDA_STAGE_CAPTURE);
    }
}

#ifdef INFERENCE_CUDA_FAULT_QUALIFICATION
/* armed == 0 writes nothing: that launch only loads the kernel (CUDA 12 loads modules lazily at the
 * first launch, which a capture forbids), so a replay fault can be captured. */
__global__ void write_through_null_graph(float *target, int armed) {
    if (armed != 0) {
        target[threadIdx.x] = 1.0f;
    }
}

int launch_null_write(void *stream, int armed, int *out_stage) {
    report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
    if (stream == NULL) {
        return INFERENCE_CUDA_INVALID_ARGUMENT;
    }
    Failure failure;
    write_through_null_graph<<<1, 32, 0, (cudaStream_t)stream>>>(NULL, armed);
    failure.record(cudaGetLastError(), INFERENCE_CUDA_STAGE_LAUNCH);
    return finish(failure, out_stage);
}
#endif

}  // namespace

extern "C" int inference_cuda_capture_begin(void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (stream == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        // A stale non-sticky error must not be taken for the capture's own.
        (void)cudaGetLastError();
        Failure failure;
        failure.record(cudaStreamBeginCapture((cudaStream_t)stream, cudaStreamCaptureModeThreadLocal),
                       INFERENCE_CUDA_STAGE_CAPTURE);
        return finish(failure, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_capture_end(void *stream, int instantiate_graph, void **out_exec,
                                          size_t *out_nodes, void **out_event_table,
                                          size_t *out_event_nodes, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (stream == NULL || out_exec == NULL || out_nodes == NULL || out_event_table == NULL ||
            out_event_nodes == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        *out_exec = NULL;
        *out_nodes = 0;
        *out_event_table = NULL;
        *out_event_nodes = 0;
        Failure failure;
        cudaGraph_t graph = NULL;
        cudaGraphExec_t exec = NULL;
        GraphEventTable *table = NULL;
        size_t nodes = 0;
        size_t event_nodes = 0;
        failure.record(cudaStreamEndCapture((cudaStream_t)stream, &graph),
                       INFERENCE_CUDA_STAGE_CAPTURE);
        if (graph != NULL) {
            if (failure.ok() && instantiate_graph != 0) {
                instantiate(graph, &exec, &nodes, failure);
                if (failure.ok()) {
                    collect_event_nodes(graph, nodes, &table, &event_nodes, failure);
                }
            }
            if (table == NULL) {
                // Non-timed graphs (and failed paths) destroy the captured graph immediately.
                failure.record(cudaGraphDestroy(graph), INFERENCE_CUDA_STAGE_CAPTURE);
            }
        }
        // "Clean end" means the stream has left capture mode, whatever the end returned.
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        const cudaError_t query = cudaStreamIsCapturing((cudaStream_t)stream, &capture);
        if (query != cudaSuccess || capture != cudaStreamCaptureStatusNone) {
            if (exec != NULL) {
                (void)cudaGraphExecDestroy(exec);
            }
            destroy_event_table(table, true);
            (void)cudaGetLastError();
            report_stage(out_stage, INFERENCE_CUDA_STAGE_CAPTURE);
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        if (failure.ok()) {
            *out_exec = (void *)exec;
            *out_nodes = nodes;
            *out_event_table = (void *)table;
            *out_event_nodes = event_nodes;
        } else {
            if (exec != NULL) {
                (void)cudaGraphExecDestroy(exec);
            }
            destroy_event_table(table, true);
        }
        // The capture statuses are not sticky: leave nothing for the next call to pick up.
        (void)cudaGetLastError();
        return finish(failure, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_graph_event_table_initial_events(void *event_table, void **out_events,
                                                               size_t capacity, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (event_table == NULL || out_events == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const GraphEventTable *table = (const GraphEventTable *)event_table;
        if (capacity < table->count) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        for (size_t i = 0; i < table->count; ++i) {
            out_events[i] = table->initial_events[i];
        }
        return (int)cudaSuccess;
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_graph_exec_set_events(void *exec, void *event_table,
                                                    void *const *orig_events,
                                                    void *const *new_events, size_t count,
                                                    int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (exec == NULL || event_table == NULL || orig_events == NULL || new_events == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        const GraphEventTable *table = (const GraphEventTable *)event_table;
        if (!valid_event_swap(table, orig_events, new_events, count)) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        for (size_t i = 0; i < count && failure.ok(); ++i) {
            const size_t idx =
                find_event_index(table->initial_events, table->count, orig_events[i]);
            failure.record(cudaGraphExecEventRecordNodeSetEvent((cudaGraphExec_t)exec,
                                                                table->nodes[idx],
                                                                (cudaEvent_t)new_events[i]),
                           INFERENCE_CUDA_STAGE_CAPTURE);
        }
        return finish(failure, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_stream_is_capturing(void *stream, int *out_capturing,
                                                  int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (stream == NULL || out_capturing == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        *out_capturing = 0;
        Failure failure;
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        failure.record(cudaStreamIsCapturing((cudaStream_t)stream, &capture),
                       INFERENCE_CUDA_STAGE_CAPTURE);
        if (failure.ok()) {
            *out_capturing = capture != cudaStreamCaptureStatusNone;
        }
        return finish(failure, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_graph_launch(void *exec, void *stream, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (exec == NULL || stream == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        Failure failure;
        failure.record(cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream),
                       INFERENCE_CUDA_STAGE_LAUNCH);
        return finish(failure, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_graph_exec_destroy(void *exec, void *event_table, int *out_stage) {
    try {
        report_stage(out_stage, INFERENCE_CUDA_STAGE_NONE);
        if (exec == NULL) {
            return INFERENCE_CUDA_INVALID_ARGUMENT;
        }
        (void)cudaGetLastError();
        Failure failure;
        failure.record(cudaDeviceSynchronize(), INFERENCE_CUDA_STAGE_SYNCHRONIZE);
        // A replay with unknown completion is not destroyed.
        if (failure.ok()) {
            failure.record(cudaGraphExecDestroy((cudaGraphExec_t)exec),
                           INFERENCE_CUDA_STAGE_ALLOCATE);
            if (event_table != NULL) {
                destroy_event_table((GraphEventTable *)event_table, true);
            }
        }
        (void)cudaGetLastError();
        return finish(failure, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

#ifdef INFERENCE_CUDA_FAULT_QUALIFICATION
extern "C" int inference_cuda_fault_null_write_warm(void *stream, int *out_stage) {
    try {
        return launch_null_write(stream, 0, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}

extern "C" int inference_cuda_fault_null_write_launch(void *stream, int *out_stage) {
    try {
        return launch_null_write(stream, 1, out_stage);
    } catch (...) {
        return INFERENCE_CUDA_NATIVE_EXCEPTION;
    }
}
#endif
