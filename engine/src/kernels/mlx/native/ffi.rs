use std::ffi::{c_char, c_void};

pub(super) use mlx_sys::{
    mlx_array, mlx_device, mlx_device_type, mlx_device_type__MLX_GPU, mlx_dtype,
    mlx_dtype__MLX_BFLOAT16, mlx_dtype__MLX_FLOAT16, mlx_dtype__MLX_FLOAT32, mlx_dtype__MLX_INT16,
    mlx_dtype__MLX_INT32, mlx_dtype__MLX_INT64, mlx_dtype__MLX_UINT8, mlx_dtype__MLX_UINT32,
    mlx_error_handler_func, mlx_optional_dtype, mlx_optional_int, mlx_stream, mlx_vector_array,
};

/// The empty array handle. MLX reads it as an absent optional argument, and freeing it does nothing.
pub(super) const NULL_ARRAY: mlx_array = mlx_array {
    ctx: std::ptr::null_mut(),
};

/// An optional integer argument. `None` leaves the argument to MLX.
pub(super) fn optional_int(value: Option<i32>) -> mlx_optional_int {
    mlx_optional_int {
        value: value.unwrap_or(0),
        has_value: value.is_some(),
    }
}

unsafe extern "C" {
    #[link_name = "inference_mlx_max_threadgroup_memory"]
    pub(super) fn mlx_max_threadgroup_memory() -> usize;
    #[link_name = "inference_mlx_recommended_working_set"]
    pub(super) fn mlx_recommended_working_set() -> usize;
    #[link_name = "inference_mlx_set_error_handler"]
    pub(super) fn mlx_set_error_handler(
        handler: mlx_error_handler_func,
        data: *mut c_void,
        destructor: Option<unsafe extern "C" fn(*mut c_void)>,
    );
    #[link_name = "inference_mlx_zeros"]
    pub(super) fn mlx_zeros(
        result: *mut mlx_array,
        shape: *const i32,
        rank: usize,
        dtype: mlx_dtype,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_device_new_type"]
    pub(super) fn mlx_device_new_type(device_type: mlx_device_type, index: i32) -> mlx_device;
    #[link_name = "inference_mlx_device_is_available"]
    pub(super) fn mlx_device_is_available(available: *mut bool, device: mlx_device) -> i32;
    #[link_name = "inference_mlx_device_free"]
    pub(super) fn mlx_device_free(device: mlx_device) -> i32;
    #[link_name = "inference_mlx_stream_new_thread_unsafe"]
    pub(super) fn mlx_stream_new_thread_unsafe(device: mlx_device) -> mlx_stream;
    #[link_name = "inference_mlx_stream_set"]
    pub(super) fn mlx_stream_set(destination: *mut mlx_stream, source: mlx_stream) -> i32;
    #[link_name = "inference_mlx_set_default_stream"]
    pub(super) fn mlx_set_default_stream(stream: mlx_stream) -> i32;
    #[link_name = "inference_mlx_stream_free"]
    pub(super) fn mlx_stream_free(stream: mlx_stream) -> i32;
    #[link_name = "inference_mlx_synchronize"]
    pub(super) fn mlx_synchronize(stream: mlx_stream) -> i32;
    #[cfg(feature = "native-fault-qualification")]
    #[link_name = "inference_mlx_qualification_sync_count"]
    pub(super) fn mlx_qualification_sync_count() -> u64;
    #[cfg(feature = "native-fault-qualification")]
    #[link_name = "inference_mlx_selected_operation_count"]
    pub(super) fn mlx_selected_operation_count() -> u64;
    /// CPU-only count of non-null outputs successfully freed by the Delta rows error cleanup.
    #[cfg(all(test, feature = "native-fault-qualification"))]
    #[link_name = "inference_mlx_compile_delta_rows_cleanup_count"]
    pub(super) fn mlx_compile_delta_rows_cleanup_count() -> u64;
    /// Prints the lazy graph of `outputs` into one malloced buffer. The buffer is
    /// NUL-terminated, `len` bytes long, and owned by the caller: free it with
    /// `mlx_free_string`. The dump fills no output array, so — like `mlx_async_eval` — it takes
    /// part in no selection of the qualification operation faults and no counted fault applies.
    #[cfg(feature = "native-fault-qualification")]
    #[link_name = "inference_mlx_graph_print"]
    pub(super) fn mlx_graph_print(
        out: *mut *mut c_char,
        len: *mut usize,
        outputs: *const mlx_array,
        count: usize,
    ) -> i32;
    /// Frees a buffer that `mlx_graph_print` returned. A null pointer is nothing to free.
    #[cfg(feature = "native-fault-qualification")]
    #[link_name = "inference_mlx_free_string"]
    pub(super) fn mlx_free_string(text: *mut c_char);
    #[link_name = "inference_mlx_array_set_data"]
    pub(super) fn mlx_array_set_data(
        array: *mut mlx_array,
        data: *const c_void,
        shape: *const i32,
        rank: i32,
        dtype: mlx_dtype,
    ) -> i32;
    /// Wraps `data` as an array that MLX may use in place. MLX calls `dtor(payload)` once after MLX
    /// no longer needs the memory.
    #[link_name = "inference_mlx_array_new_data_managed_payload"]
    pub(super) fn mlx_array_new_data_managed_payload(
        result: *mut mlx_array,
        data: *mut c_void,
        shape: *const i32,
        dim: i32,
        dtype: mlx_dtype,
        payload: *mut c_void,
        dtor: Option<unsafe extern "C" fn(*mut c_void)>,
        stream: mlx_stream,
    ) -> i32;
    /// The OS page size in bytes, or 0 for a failed query.
    #[link_name = "inference_page_size"]
    pub(super) fn inference_page_size() -> usize;
    #[link_name = "inference_mlx_start_memory_pressure"]
    pub(super) fn mlx_start_memory_pressure() -> i32;
    #[link_name = "inference_mlx_memory_pressure"]
    pub(super) fn mlx_memory_pressure() -> u32;
    #[link_name = "inference_mlx_process_io"]
    pub(super) fn mlx_process_io(read_bytes: *mut u64, peak_bytes: *mut u64) -> i32;
    #[cfg(test)]
    #[link_name = "inference_mlx_process_rss_bytes"]
    pub(super) fn mlx_process_rss_bytes(bytes: *mut u64) -> i32;
    #[cfg(feature = "native-fault-qualification")]
    #[link_name = "inference_mlx_process_usage"]
    pub(super) fn mlx_process_usage(read_bytes: *mut u64, footprint_bytes: *mut u64) -> i32;
    #[link_name = "inference_mlx_array_free"]
    pub(super) fn mlx_array_free(array: mlx_array) -> i32;
    #[link_name = "inference_mlx_vector_array_new"]
    pub(super) fn mlx_vector_array_new() -> mlx_vector_array;
    #[link_name = "inference_mlx_vector_array_append_value"]
    pub(super) fn mlx_vector_array_append_value(vec: mlx_vector_array, value: mlx_array) -> i32;
    #[link_name = "inference_mlx_vector_array_free"]
    pub(super) fn mlx_vector_array_free(vec: mlx_vector_array) -> i32;
    #[link_name = "inference_mlx_memory_stats"]
    pub(super) fn mlx_memory_stats(active: *mut usize, cache: *mut usize, peak: *mut usize) -> i32;
    #[link_name = "inference_mlx_reset_peak_memory"]
    pub(super) fn mlx_reset_peak_memory() -> i32;
    #[cfg(test)]
    #[link_name = "inference_mlx_row_invariant_products"]
    pub(super) fn mlx_row_invariant_products() -> bool;
    #[link_name = "inference_mlx_set_row_invariant_products"]
    pub(super) fn mlx_set_row_invariant_products(on: bool);
    #[link_name = "inference_mlx_set_cache_limit"]
    pub(super) fn mlx_set_cache_limit(previous: *mut usize, limit: usize) -> i32;
    #[link_name = "inference_mlx_eval"]
    pub(super) fn mlx_eval(outputs: mlx_vector_array) -> i32;
    /// Submits the graph of `outputs` without waiting. The submission fills no output array.
    /// Thus the submission takes part in no selection of the qualification hooks and consumes no
    /// operation-fault slot. Only the un-counted submission fault of the shim applies.
    #[link_name = "inference_mlx_async_eval"]
    pub(super) fn mlx_async_eval(outputs: mlx_vector_array) -> i32;
    #[link_name = "inference_mlx_quantized_matmul"]
    pub(super) fn mlx_quantized_matmul(
        result: *mut mlx_array,
        activation: mlx_array,
        weight: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        transpose: bool,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_matmul"]
    pub(super) fn mlx_matmul(
        result: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_astype"]
    pub(super) fn mlx_astype(
        result: *mut mlx_array,
        input: mlx_array,
        dtype: mlx_dtype,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_resident_astype"]
    pub(super) fn mlx_resident_astype(
        result: *mut mlx_array,
        input: mlx_array,
        dtype: mlx_dtype,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_gather_qmm"]
    pub(super) fn mlx_gather_qmm(
        result: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        lhs_indices: mlx_array,
        rhs_indices: mlx_array,
        transpose: bool,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        sorted_indices: bool,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_gather_mm"]
    pub(super) fn mlx_gather_mm(
        result: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        lhs_indices: mlx_array,
        rhs_indices: mlx_array,
        sorted_indices: bool,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_take_axis"]
    pub(super) fn mlx_take_axis(
        result: *mut mlx_array,
        a: mlx_array,
        indices: mlx_array,
        axis: i32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_dequantize"]
    pub(super) fn mlx_dequantize(
        result: *mut mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        global_scale: mlx_array,
        dtype: mlx_optional_dtype,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_contiguous"]
    pub(super) fn mlx_contiguous(
        result: *mut mlx_array,
        input: mlx_array,
        allow_col_major: bool,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_slice_prefix"]
    pub(super) fn mlx_slice_prefix(
        result: *mut mlx_array,
        input: mlx_array,
        steps: i32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_concat_pair"]
    pub(super) fn mlx_concat_pair(
        result: *mut mlx_array,
        first: mlx_array,
        second: mlx_array,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_expand_batch"]
    pub(super) fn mlx_expand_batch(
        result: *mut mlx_array,
        input: mlx_array,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_softmax"]
    pub(super) fn mlx_softmax(
        result: *mut mlx_array,
        input: mlx_array,
        precise: bool,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_silu"]
    pub(super) fn mlx_silu(result: *mut mlx_array, input: mlx_array, stream: mlx_stream) -> i32;
    #[link_name = "inference_mlx_add"]
    pub(super) fn mlx_add(
        result: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_multiply"]
    pub(super) fn mlx_multiply(
        result: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_sigmoid"]
    pub(super) fn mlx_sigmoid(result: *mut mlx_array, input: mlx_array, stream: mlx_stream) -> i32;
    #[link_name = "inference_mlx_exp"]
    pub(super) fn mlx_exp(result: *mut mlx_array, input: mlx_array, stream: mlx_stream) -> i32;
    #[link_name = "inference_mlx_sqrt"]
    pub(super) fn mlx_sqrt(result: *mut mlx_array, input: mlx_array, stream: mlx_stream) -> i32;
    #[link_name = "inference_mlx_rsqrt"]
    pub(super) fn mlx_rsqrt(result: *mut mlx_array, input: mlx_array, stream: mlx_stream) -> i32;
    #[link_name = "inference_mlx_negative"]
    pub(super) fn mlx_negative(result: *mut mlx_array, input: mlx_array, stream: mlx_stream)
    -> i32;
    #[link_name = "inference_mlx_abs"]
    pub(super) fn mlx_abs(result: *mut mlx_array, input: mlx_array, stream: mlx_stream) -> i32;
    #[link_name = "inference_mlx_sign"]
    pub(super) fn mlx_sign(result: *mut mlx_array, input: mlx_array, stream: mlx_stream) -> i32;
    #[link_name = "inference_mlx_subtract"]
    pub(super) fn mlx_subtract(
        result: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_divide"]
    pub(super) fn mlx_divide(
        result: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_maximum"]
    pub(super) fn mlx_maximum(
        result: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_logaddexp"]
    pub(super) fn mlx_logaddexp(
        result: *mut mlx_array,
        a: mlx_array,
        b: mlx_array,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_broadcast_to"]
    pub(super) fn mlx_broadcast_to(
        result: *mut mlx_array,
        input: mlx_array,
        shape: *const i32,
        shape_len: usize,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_reshape"]
    pub(super) fn mlx_reshape(
        result: *mut mlx_array,
        input: mlx_array,
        shape: *const i32,
        shape_len: usize,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_sum_axis"]
    pub(super) fn mlx_sum_axis(
        result: *mut mlx_array,
        input: mlx_array,
        axis: i32,
        keep_dims: bool,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_mean_axis"]
    pub(super) fn mlx_mean_axis(
        result: *mut mlx_array,
        input: mlx_array,
        axis: i32,
        keep_dims: bool,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_max_axis"]
    pub(super) fn mlx_max_axis(
        result: *mut mlx_array,
        input: mlx_array,
        axis: i32,
        keep_dims: bool,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_transpose_axes"]
    pub(super) fn mlx_transpose_axes(
        result: *mut mlx_array,
        input: mlx_array,
        axes: *const i32,
        axes_len: usize,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_expand_dims"]
    pub(super) fn mlx_expand_dims(
        result: *mut mlx_array,
        input: mlx_array,
        axis: i32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_repeat_axis"]
    pub(super) fn mlx_repeat_axis(
        result: *mut mlx_array,
        input: mlx_array,
        repeats: i32,
        axis: i32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_slice"]
    pub(super) fn mlx_slice(
        result: *mut mlx_array,
        input: mlx_array,
        start: *const i32,
        stop: *const i32,
        strides: *const i32,
        rank: usize,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_slice_update"]
    pub(super) fn mlx_slice_update(
        result: *mut mlx_array,
        target: mlx_array,
        update: mlx_array,
        start: *const i32,
        stop: *const i32,
        strides: *const i32,
        rank: usize,
        stream: mlx_stream,
    ) -> i32;
    /// `mlx_slice_update` for a target that the caller consumed: the node keeps the target array
    /// alive, so the adapter releases its own handle right after the call.
    #[link_name = "inference_mlx_kv_append"]
    pub(super) fn mlx_kv_append(
        result: *mut mlx_array,
        target: mlx_array,
        update: mlx_array,
        start: *const i32,
        stop: *const i32,
        strides: *const i32,
        rank: usize,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_concatenate_axis"]
    pub(super) fn mlx_concatenate_axis(
        result: *mut mlx_array,
        parts: *const mlx_array,
        count: usize,
        axis: i32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_argmax_axis"]
    pub(super) fn mlx_argmax_axis(
        result: *mut mlx_array,
        input: mlx_array,
        axis: i32,
        keep_dims: bool,
        stream: mlx_stream,
    ) -> i32;

    #[link_name = "inference_mlx_finite_health"]
    pub(super) fn mlx_finite_health(
        result: *mut mlx_array,
        input: mlx_array,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_argsort_axis"]
    pub(super) fn mlx_argsort_axis(
        result: *mut mlx_array,
        input: mlx_array,
        axis: i32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_resident_take_axis"]
    pub(super) fn mlx_resident_take_axis(
        result: *mut mlx_array,
        input: mlx_array,
        indices: mlx_array,
        axis: i32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_resident_take_along_axis"]
    pub(super) fn mlx_resident_take_along_axis(
        result: *mut mlx_array,
        input: mlx_array,
        indices: mlx_array,
        axis: i32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_clamp_indices"]
    pub(super) fn mlx_clamp_indices(
        result: *mut mlx_array,
        indices: mlx_array,
        upper: u32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_resident_gather_qmm"]
    pub(super) fn mlx_resident_gather_qmm(
        result: *mut mlx_array,
        x: mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        lhs_indices: mlx_array,
        rhs_indices: mlx_array,
        transpose: bool,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        sorted_indices: bool,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_resident_dequantize"]
    pub(super) fn mlx_resident_dequantize(
        result: *mut mlx_array,
        w: mlx_array,
        scales: mlx_array,
        biases: mlx_array,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        global_scale: mlx_array,
        dtype: mlx_optional_dtype,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_rope_scaled"]
    pub(super) fn mlx_rope_scaled(
        result: *mut mlx_array,
        input: mlx_array,
        dims: i32,
        base: f32,
        scale: f32,
        offset: i32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_grouped_attention"]
    pub(super) fn mlx_grouped_attention(
        result: *mut mlx_array,
        queries: mlx_array,
        keys: mlx_array,
        values: mlx_array,
        scale: f32,
        causal: bool,
        stream: mlx_stream,
    ) -> i32;
    /// Grouped attention over the first `len` positions of capacity buffers: the shim builds the
    /// two `mlx_slice` prefix views with no `mlx_contiguous` and runs the fused attention on them.
    #[link_name = "inference_mlx_grouped_attention_prefix"]
    pub(super) fn mlx_grouped_attention_prefix(
        result: *mut mlx_array,
        queries: mlx_array,
        keys: mlx_array,
        values: mlx_array,
        len: i32,
        scale: f32,
        causal: bool,
        stream: mlx_stream,
    ) -> i32;
    /// Affine row quantization: the shim unpacks the `mlx_quantize` result vector into the
    /// three caller handles and frees the vector on every path. The injected faults strike
    /// the codes output.
    #[link_name = "inference_mlx_quantize_rows"]
    pub(super) fn mlx_quantize_rows(
        codes: *mut mlx_array,
        scales: *mut mlx_array,
        biases: *mut mlx_array,
        x: mlx_array,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    /// Quantized attention over the first `len` positions of quantized capacity buffers. One
    /// composite shim covers the six prefix views, the reshapes, the two `mlx_quantized_matmul`
    /// calls, the causal chunk mask, and the F32 softmax.
    #[link_name = "inference_mlx_quantized_attention_prefix"]
    pub(super) fn mlx_quantized_attention_prefix(
        result: *mut mlx_array,
        queries: mlx_array,
        k_codes: mlx_array,
        k_scales: mlx_array,
        k_biases: mlx_array,
        v_codes: mlx_array,
        v_scales: mlx_array,
        v_biases: mlx_array,
        len: i32,
        scale: f32,
        causal: bool,
        group_size: mlx_optional_int,
        bits: mlx_optional_int,
        mode: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    /// The gated delta rule as one Metal kernel. `dims` holds B, T, Hk, Dk, Hv, Dv. `source` is
    /// NUL-terminated. Both outputs are lazy. Faults strike `y`.
    #[link_name = "inference_mlx_gated_delta"]
    pub(super) fn mlx_gated_delta(
        y: *mut mlx_array,
        state_out: *mut mlx_array,
        q: mlx_array,
        k: mlx_array,
        v: mlx_array,
        g: mlx_array,
        beta: mlx_array,
        state: mlx_array,
        dims: *const i32,
        source: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    /// The gdn_post fused kernel (Q36_FUSED_PREFILL=1): gated RMS norm and gate.
    #[link_name = "inference_mlx_gdn_post"]
    pub(super) fn mlx_gdn_post(
        o_out: *mut mlx_array,
        core: mlx_array,
        z_in: mlx_array,
        norm_w: mlx_array,
        eps: f32,
        dims: *const i32,
        source: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    /// The moe_combine fused kernel (Q36_FUSED_PREFILL=1): un-sort + gate + sum +
    /// shared fold + cast.
    #[link_name = "inference_mlx_moe_combine"]
    pub(super) fn mlx_moe_combine(
        out: *mut mlx_array,
        eo: mlx_array,
        inverse: mlx_array,
        gates: mlx_array,
        so: mlx_array,
        raw: mlx_array,
        dims: *const i32,
        source: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    /// The attn_gate fused kernel (Q36_FUSED_PREFILL=1): transpose + sigmoid gate + cast.
    #[link_name = "inference_mlx_attn_gate"]
    pub(super) fn mlx_attn_gate(
        o_out: *mut mlx_array,
        att: mlx_array,
        qp: mlx_array,
        dims: *const i32,
        source: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    /// The act_mul fused kernel (Q36_FUSED_PREFILL=1): SwiGLU activation. Output is lazy bf16.
    #[link_name = "inference_mlx_act_mul"]
    pub(super) fn mlx_act_mul(
        h_out: *mut mlx_array,
        g_in: mlx_array,
        u_in: mlx_array,
        dims: *const i32,
        source: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_inkling_expert_kernel"]
    pub(super) fn mlx_inkling_expert_kernel(
        output: *mut mlx_array,
        projected: mlx_array,
        route_weights: mlx_array,
        dims: *const i32,
        source: *const c_char,
        header: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_inkling_gguf"]
    pub(super) fn mlx_inkling_gguf(
        output: *mut mlx_array,
        activation: mlx_array,
        payload: mlx_array,
        codes: mlx_array,
        dims: *const i32,
        source: *const c_char,
        header: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    /// The router_topk fused kernel (Q36 decode MoE): the stable top-k selection and renormalized
    /// gates of one router probability row in ONE launch. `dims` holds [rows, experts, top_k,
    /// k_max, renorm]. `ids_shape`/`gates_shape` set the output ranks (`[k]`/`[k, 1, 1]` eager,
    /// `[B, k]`/`[B, k, 1, 1]` compiled). Outputs are lazy: ids U32 in rank order, gates F32.
    /// Faults strike `ids_out`.
    #[link_name = "inference_mlx_router_topk"]
    pub(super) fn mlx_router_topk(
        ids_out: *mut mlx_array,
        gates_out: *mut mlx_array,
        probs: mlx_array,
        dims: *const i32,
        ids_shape: *const i32,
        ids_rank: i32,
        gates_shape: *const i32,
        gates_rank: i32,
        source: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    /// The gdn_prep fused kernel (Q36_FUSED_PREFILL=1): ONE kernel for the whole
    /// DeltaNet pre-recurrence chain. `dims` holds rows. All six outputs are lazy F32.
    /// Faults strike `q_out`.
    #[link_name = "inference_mlx_gdn_prep"]
    pub(super) fn mlx_gdn_prep(
        q_out: *mut mlx_array,
        k_out: *mut mlx_array,
        v_out: *mut mlx_array,
        g_out: *mut mlx_array,
        beta_out: *mut mlx_array,
        ring_out: *mut mlx_array,
        u_in: mlx_array,
        a_in: mlx_array,
        b_in: mlx_array,
        ring: mlx_array,
        taps: mlx_array,
        last: mlx_array,
        neg_exp_a_log: mlx_array,
        dt_bias: mlx_array,
        dims: *const i32,
        qk_eps: mlx_array,
        sqrt_kd: mlx_array,
        source: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    /// The delta_middle fused kernel (`Q36_FUSED_DECODE=1`): the same six F32 outputs
    /// as `mlx_gdn_prep` in their decode shapes, over ONE slot. `dims` is [kh, kd, vh, vd, cd],
    /// and the ring has three taps. `u_in`/`a_in`/`b_in` are the raw activation-dtype projection
    /// rows of the slot. A non-zero status is a native failure of the adapter.
    #[link_name = "inference_mlx_delta_middle"]
    pub(super) fn mlx_delta_middle(
        q_out: *mut mlx_array,
        k_out: *mut mlx_array,
        v_out: *mut mlx_array,
        g_out: *mut mlx_array,
        beta_out: *mut mlx_array,
        ring_out: *mut mlx_array,
        u_in: mlx_array,
        a_in: mlx_array,
        b_in: mlx_array,
        ring: mlx_array,
        taps: mlx_array,
        last: mlx_array,
        neg_exp_a_log: mlx_array,
        dt_bias: mlx_array,
        dims: *const i32,
        qk_eps: mlx_array,
        sqrt_kd: mlx_array,
        source: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    /// The flash-delta gated rule (Q36_FLASH_DELTA=1): the same contract as `mlx_gated_delta`
    /// above, through the `gated_delta_wy` program. The contract keeps the same operands, dims, F32
    /// outputs, and NUL-terminated `source`. The placeholder body is the vendored recurrent kernel.
    /// The chunked WY-form body lands in its place. Both outputs are lazy. Faults strike `y`.
    #[link_name = "inference_mlx_flash_delta"]
    pub(super) fn mlx_flash_delta(
        y: *mut mlx_array,
        state_out: *mut mlx_array,
        q: mlx_array,
        k: mlx_array,
        v: mlx_array,
        g: mlx_array,
        beta: mlx_array,
        state: mlx_array,
        dims: *const i32,
        source: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    /// The fused 8-bit KV decode attention as two Metal kernels. `dims` holds QH, KVH, D, REP, CAP,
    /// GSZ. `len` and `nb` are the prefix length and the block count. `pass1_source`
    /// and `pass2_source` are NUL-terminated. The output is lazy. Faults strike `result`.
    #[link_name = "inference_mlx_quantized_attention_decode"]
    pub(super) fn mlx_quantized_attention_decode(
        result: *mut mlx_array,
        queries: mlx_array,
        k_codes: mlx_array,
        k_scales: mlx_array,
        k_biases: mlx_array,
        v_codes: mlx_array,
        v_scales: mlx_array,
        v_biases: mlx_array,
        dims: *const i32,
        len: i32,
        nb: i32,
        scale: f32,
        pass1_source: *const c_char,
        pass2_source: *const c_char,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_fused_sdpa"]
    pub(super) fn mlx_fused_sdpa(
        result: *mut mlx_array,
        queries: mlx_array,
        keys: mlx_array,
        values: mlx_array,
        scale: f32,
        mask_mode: *const c_char,
        mask: mlx_array,
        sinks: mlx_array,
        force_fused: i32,
        stream: mlx_stream,
    ) -> i32;

    #[link_name = "inference_mlx_q8_flash_prefill"]
    pub(super) fn mlx_q8_flash_prefill(
        result: *mut mlx_array,
        queries: mlx_array,
        k_codes: mlx_array,
        k_scales: mlx_array,
        k_biases: mlx_array,
        v_codes: mlx_array,
        v_scales: mlx_array,
        v_biases: mlx_array,
        dims: *const i32,
        rows: i32,
        length: i32,
        cap: i32,
        scale: f32,
        kernel_sinks: mlx_array,
        window: i32,
        kvq8: i32,
        source: *const c_char,
        stream: mlx_stream,
    ) -> i32;

    /// Stage 1 of the compile seam: compiles one closure that replays the gated delta kernel with
    /// the fixed cache key `fun_id` (shapeless false). This function applies the closure once to
    /// the six operands. Both outputs are lazy. A non-zero status means MLX refused to trace
    /// or evaluate the custom Metal kernel under compile. Test builds only, like its only caller.
    #[cfg(test)]
    #[link_name = "inference_mlx_compile_probe"]
    pub(super) fn mlx_compile_probe(
        y: *mut mlx_array,
        state_out: *mut mlx_array,
        q: mlx_array,
        k: mlx_array,
        v: mlx_array,
        g: mlx_array,
        beta: mlx_array,
        state: mlx_array,
        dims: *const i32,
        source: *const c_char,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    /// Graph-cache timing probe (test builds only): a fixed-shape rows=1 stand-in for one Flint
    /// layer's non-attention op chain (13 adapter ops). This function compiles the stand-in with
    /// the fixed cache key `fun_id` (shapeless false) and applies it once. The output is lazy.
    /// `inputs` holds the 10 operands in x, wq, wk, wv, wo, wg, wu, wd, gamma1, gamma2 order.
    #[cfg(all(test, feature = "native-fault-qualification"))]
    #[link_name = "inference_mlx_compile_add_chain_probe"]
    pub(super) fn mlx_compile_add_chain_probe(
        out: *mut mlx_array,
        inputs: *const mlx_array,
        inputs_num: usize,
        m: u32,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    #[cfg(all(test, feature = "native-fault-qualification"))]
    #[link_name = "inference_mlx_compile_flint_layer_body_entries"]
    pub(super) fn mlx_compile_flint_layer_body_entries() -> u64;
    #[cfg(all(test, feature = "native-fault-qualification"))]
    #[link_name = "inference_mlx_compile_flint_layer_probe"]
    pub(super) fn mlx_compile_flint_layer_probe(
        out: *mut mlx_array,
        inputs: *const mlx_array,
        inputs_num: usize,
        eps: f32,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    /// The Flint decode tail (post-attention residual + RMS + dense SwiGLU) as one compiled closure
    /// (graph-cache slice 1). `inputs` holds the 12 closure inputs x, attended, gamma, then
    /// gate/up/down packed triples (payload, scales, biases-or-NULL). `group`/`bits`/`mode` hold
    /// the quantization of each packed weight (mode: 0 affine, 1 mxfp4, 2 mxfp8). The output is
    /// lazy. A non-zero status is a native failure of the adapter.
    #[link_name = "inference_mlx_compile_flint_tail"]
    pub(super) fn mlx_compile_flint_tail(
        out: *mut mlx_array,
        inputs: *const mlx_array,
        inputs_num: usize,
        eps: f32,
        group: *const i32,
        bits: *const i32,
        mode: *const i32,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    /// The whole-layer DeltaNet chunk closure (B1): one compiled entry for one DELTA-mixer layer
    /// of the chunk prefill. That layer covers input norm, projections, fused
    /// prep/recurrence/post, mixer residual, and the folded device-routed MoE rows sequence.
    /// `dims` holds hidden, kh, kd, vh, vd, cd, taps, kw, kw2, experts, top_k, renorm. `quant`
    /// holds mode, group, bits per weight for the ten packed weights. `inputs` holds the 44 caller
    /// inputs. The wrapper appends the two gather row-index operands itself, per the window's row
    /// count. The four outputs (out [T,H], rec, ring, health [T]) are lazy. A non-zero status is a
    /// native failure of the adapter.
    #[link_name = "inference_mlx_compile_delta_layer"]
    pub(super) fn mlx_compile_delta_layer(
        out: *mut mlx_array,
        rec: *mut mlx_array,
        ring: *mut mlx_array,
        health: *mut mlx_array,
        inputs: *const mlx_array,
        inputs_num: usize,
        dims: *const i32,
        quant: *const i32,
        eps: f32,
        activation: mlx_dtype,
        prep_source: *const c_char,
        delta_source: *const c_char,
        post_source: *const c_char,
        router_source: *const c_char,
        owner: usize,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    #[cfg(test)]
    #[link_name = "inference_mlx_compile_flint_tail_body_entries"]
    pub(super) fn mlx_compile_flint_tail_body_entries() -> u64;
    /// The DeltaNet decode block as one compiled closure (behind `qwen36.compile`). `dims` holds
    /// hidden, kh, kd, vh, vd, cd, taps, kw, kw2. `quant` holds mode, group, bits per weight
    /// for qkv, z, b, a, out. `inputs` holds the 26 closure inputs of the block input order.
    /// `activation` is the activation dtype the block casts its output to (`to_act`). The three
    /// outputs (out, rec, ring) are lazy. A non-zero status is a native failure of the adapter.
    #[link_name = "inference_mlx_compile_delta_block"]
    pub(super) fn mlx_compile_delta_block(
        out: *mut mlx_array,
        rec: *mut mlx_array,
        ring: *mut mlx_array,
        inputs: *const mlx_array,
        inputs_num: usize,
        dims: *const i32,
        quant: *const i32,
        eps: f32,
        activation: mlx_dtype,
        source: *const c_char,
        middle_source: *const c_char,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    /// Staged B2/4/8 DeltaNet closure. Inputs are the canonical 26, then rec/ring pairs for
    /// slots 1..B. Outputs are out, then B rec/ring pairs. Both counts are checked natively.
    /// Shapes specialize under the same delta fun_id. Native failure remains terminal.
    #[link_name = "inference_mlx_compile_delta_rows"]
    pub(super) fn mlx_compile_delta_rows(
        outputs: *mut mlx_array,
        outputs_num: usize,
        inputs: *const mlx_array,
        inputs_num: usize,
        dims: *const i32,
        quant: *const i32,
        eps: f32,
        activation: mlx_dtype,
        source: *const c_char,
        middle_source: *const c_char,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    /// The device-routed MoE decode block as one compiled closure (behind `qwen36.compile`). `dims`
    /// holds hidden, experts, top_k, renorm (0 or 1). `quant` holds mode, group, bits per weight
    /// for the shared gate, up, down and the gate, up, down stacks. `inputs` holds the 21 closure
    /// inputs of the block input order. `activation` is the activation dtype the block casts its
    /// output to. The four outputs (out, ids, gates, health) are lazy. A non-zero status is a
    /// native failure of the adapter.
    #[link_name = "inference_mlx_compile_moe_block"]
    pub(super) fn mlx_compile_moe_block(
        out: *mut mlx_array,
        ids: *mut mlx_array,
        gates: *mut mlx_array,
        health: *mut mlx_array,
        inputs: *const mlx_array,
        inputs_num: usize,
        dims: *const i32,
        quant: *const i32,
        eps: f32,
        activation: mlx_dtype,
        router_source: *const c_char,
        owner: usize,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    /// The attention pre-RoPE block as one compiled closure (behind `qwen36.compile`). `dims` holds
    /// hidden, heads, kv_heads, width. `quant` holds mode, group, bits per weight for the q, k, v
    /// projections. `inputs` holds the 13 closure inputs. Those inputs are the raw residual stream,
    /// then the q, k, v packed triples, then q_norm, k_norm, then the folded input norm weight.
    /// `eps` is the RMS norm epsilon. The four outputs (q, k, v, gate) are lazy. A non-zero status
    /// is a native failure of the adapter.
    #[link_name = "inference_mlx_compile_attn_pre_block"]
    pub(super) fn mlx_compile_attn_pre_block(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        gate: *mut mlx_array,
        inputs: *const mlx_array,
        inputs_num: usize,
        dims: *const i32,
        quant: *const i32,
        eps: f32,
        activation: mlx_dtype,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    /// The attention post-core block as one compiled closure (behind `qwen36.compile`). `dims`
    /// holds heads, width, hidden. `quant` holds mode, group, bits of the output projection weight.
    /// `inputs` holds the 6 closure inputs. First come the attention core output
    /// `[1, heads, 1, width]` and the gate `[heads, width]`. Next come the packed output weight
    /// triple and the raw residual stream `[1, hidden]` of the folded residual add. The single
    /// output is lazy. A non-zero status is a native failure of the adapter.
    #[link_name = "inference_mlx_compile_attn_post_block"]
    pub(super) fn mlx_compile_attn_post_block(
        out: *mut mlx_array,
        inputs: *const mlx_array,
        inputs_num: usize,
        dims: *const i32,
        quant: *const i32,
        activation: mlx_dtype,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    /// The attention-layer PRE closure of the chunk prefill as one compiled closure (window
    /// attention closure, behind the `Q36_COMPILED_LAYER` env var only). This closure covers the
    /// input RMS norm, the q, k, v projections, the q and k head norms, and the gate slice. `dims`
    /// holds hidden, heads, kv_heads, width. `quant` holds mode, group, bits per weight for the q,
    /// k, v projections. `inputs` holds the 13 closure inputs. Those inputs are the residual stream
    /// `[T, H]`, then the q, k, v packed triples, then q_norm, k_norm, then the folded input norm
    /// weight. The four outputs (q `[1, heads, T, width]`, k and v `[1, kv_heads, T, width]`, gate
    /// `[T, heads, width]`) are lazy. A non-zero status is a native failure of the adapter.
    #[link_name = "inference_mlx_compile_attn_pre_layer_block"]
    pub(super) fn mlx_compile_attn_pre_layer_block(
        q: *mut mlx_array,
        k: *mut mlx_array,
        v: *mut mlx_array,
        gate: *mut mlx_array,
        inputs: *const mlx_array,
        inputs_num: usize,
        dims: *const i32,
        quant: *const i32,
        eps: f32,
        activation: mlx_dtype,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    /// The attention-layer POST closure of the chunk prefill as one compiled closure (window
    /// attention closure, behind the `Q36_COMPILED_LAYER` env var only). This closure covers the
    /// composite gate chain, the output projection, the mixer residual, and the folded
    /// device-routed MoE rows sequence. `dims` holds hidden, heads, width, experts, top_k, renorm.
    /// `quant` holds mode, group, bits per weight for the six packed weights (o_proj, shared gate,
    /// shared up, shared down, gate/up stack, down stack). `inputs` holds the 24 caller inputs.
    /// First come the attention core output `[1, heads, T, width]`, the gate `[T, heads, width]`,
    /// and the residual stream `[T, H]`. Next come the o_proj triple, the post norm, the transposed
    /// router, and the three shared-expert triples. Last come the shared scalar head weight and the
    /// two stack triples. The wrapper appends the two gather row-index operands itself, per the
    /// window's row count. The two outputs (out `[T, H]`, health `[T]`) are lazy. A non-zero status
    /// is a native failure of the adapter.
    #[link_name = "inference_mlx_compile_attn_post_layer"]
    pub(super) fn mlx_compile_attn_post_layer(
        out: *mut mlx_array,
        health: *mut mlx_array,
        inputs: *const mlx_array,
        inputs_num: usize,
        dims: *const i32,
        quant: *const i32,
        eps: f32,
        activation: mlx_dtype,
        owner: usize,
        fun_id: usize,
        stream: mlx_stream,
    ) -> i32;
    /// Clears the calling thread's MLX compile cache. The measurement harness calls this between
    /// runs. The adapter teardown calls this after its pending work completes and before its
    /// stream and device are released. The cache is thread-local.
    #[link_name = "inference_mlx_compile_clear_cache"]
    pub(super) fn mlx_compile_clear_cache() -> i32;
    /// Reads the process-wide counts of compiled closure-body entries of the three block kinds.
    /// These are the authoritative trace counts of the seam. A body entry means MLX traced the
    /// closure (or returned the uncompiled function, which runs the body on every call). A cache
    /// hit replays the compiled tape without entering the body.
    #[link_name = "inference_mlx_compile_trace_counts"]
    pub(super) fn mlx_compile_trace_counts(delta: *mut u64, moe: *mut u64, attn: *mut u64);
    /// Zeroes the counts of [`mlx_compile_trace_counts`]. Test builds only, from the test-only
    /// counter reset of `compile_stats`.
    #[cfg(test)]
    #[link_name = "inference_mlx_compile_reset_trace_counts"]
    pub(super) fn mlx_compile_reset_trace_counts();
    #[link_name = "inference_mlx_rms_norm"]
    pub(super) fn mlx_rms_norm(
        result: *mut mlx_array,
        x: mlx_array,
        weight: mlx_array,
        eps: f32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_rope"]
    pub(super) fn mlx_rope(
        result: *mut mlx_array,
        x: mlx_array,
        dims: i32,
        theta: f32,
        offset: i32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_attention"]
    pub(super) fn mlx_attention(
        result: *mut mlx_array,
        query: mlx_array,
        key: mlx_array,
        value: mlx_array,
        scale: f32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_attention_output"]
    pub(super) fn mlx_attention_output(
        result: *mut mlx_array,
        input: mlx_array,
        dim: i32,
        stream: mlx_stream,
    ) -> i32;
    #[link_name = "inference_mlx_array_eval"]
    pub(super) fn mlx_array_eval(array: mlx_array) -> i32;
    #[link_name = "inference_mlx_array_is_row_contiguous"]
    pub(super) fn _mlx_array_is_row_contiguous(result: *mut bool, array: mlx_array) -> i32;
    #[link_name = "inference_mlx_array_dtype"]
    pub(super) fn mlx_array_dtype(array: mlx_array) -> mlx_dtype;
    #[link_name = "inference_mlx_array_ndim"]
    pub(super) fn mlx_array_ndim(array: mlx_array) -> usize;
    #[link_name = "inference_mlx_array_size"]
    pub(super) fn mlx_array_size(array: mlx_array) -> usize;
    #[link_name = "inference_mlx_array_shape"]
    pub(super) fn mlx_array_shape(array: mlx_array) -> *const i32;
    #[link_name = "inference_mlx_array_data_float32"]
    pub(super) fn mlx_array_data_float32(array: mlx_array) -> *const f32;
    #[link_name = "inference_mlx_array_data_uint8"]
    pub(super) fn mlx_array_data_uint8(array: mlx_array) -> *const u8;
    #[link_name = "inference_mlx_array_data_uint16"]
    pub(super) fn mlx_array_data_uint16(array: mlx_array) -> *const u16;
    #[link_name = "inference_mlx_array_data_uint32"]
    pub(super) fn mlx_array_data_uint32(array: mlx_array) -> *const u32;
    #[link_name = "inference_mlx_array_data_int16"]
    pub(super) fn mlx_array_data_int16(array: mlx_array) -> *const i16;
    #[link_name = "inference_mlx_array_data_int32"]
    pub(super) fn mlx_array_data_int32(array: mlx_array) -> *const i32;
    #[link_name = "inference_mlx_array_data_int64"]
    pub(super) fn mlx_array_data_int64(array: mlx_array) -> *const i64;
}
