//! One Vulkan device with its compute queue.
//!
//! [`VulkanContext::new`] opens the loader, creates an instance, and selects a physical device.
//! The selector is a substring of the device name. Without a selector, the context takes the
//! first compute device that supports Vulkan 1.3 or newer. The context owns the loader, the
//! instance, and the logical device, and it reports the device limits in a [`VulkanCapabilities`]
//! record.
//!
//! The Vulkan bindings of `ash` 0.38 destroy nothing on drop. The drop of the context destroys
//! the pipelines, then the logical device, then the instance. The loader handle is a field, so
//! its library stays loaded until the instance is gone.

use std::{ffi::CStr, sync::OnceLock};

use ash::vk;

use super::pipeline::{ComputePipeline, PipelineId};
use crate::EngError;

/// The operation name of every failure of this module, so a `Backend` error names its stage.
const OPERATION: &str = "vulkan context";

/// The number of pipeline slots of a context. It equals the number of [`PipelineId`] values.
const PIPELINE_SLOTS: usize = 22;
const _: () = assert!(PipelineId::ALL.len() == PIPELINE_SLOTS);

/// Builds the `Backend` failure of this module.
fn fail(message: impl Into<String>) -> EngError {
    EngError::Backend {
        operation: OPERATION,
        message: message.into(),
    }
}

/// What the planner assumes about one Vulkan device.
///
/// The record holds the device limits and memory heap totals. The backend derives buffer offsets,
/// storage ranges, workgroup sizes, and subgroup sizes from it. A kernel reads the subgroup size
/// from here, because a software rasterizer reports a small subgroup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VulkanCapabilities {
    /// The device name that the driver reports.
    pub device_name: String,
    /// The device class that the driver reports.
    pub device_type: vk::PhysicalDeviceType,
    /// The highest Vulkan version that the device supports, as `(major, minor, patch)`.
    pub api_version: (u32, u32, u32),
    /// The vendor identifier of the device.
    pub vendor_id: u32,
    /// The device identifier that the vendor assigns.
    pub device_id: u32,
    /// Total bytes across memory heaps carrying the device-local flag. This value overlaps
    /// `host_visible_heap_bytes` on unified-memory and CPU devices. Do not sum the two totals.
    pub device_local_heap_bytes: u64,
    /// Total bytes across unique memory heaps referenced by host-visible memory types. This value
    /// overlaps `device_local_heap_bytes` on unified-memory and CPU devices. Do not sum the two
    /// totals.
    pub host_visible_heap_bytes: u64,
    /// The required alignment of a storage buffer offset.
    pub min_storage_buffer_offset_alignment: u64,
    /// The largest range that one storage buffer descriptor covers.
    pub max_storage_buffer_range: u64,
    /// The shared memory that one workgroup uses, in bytes.
    pub max_compute_shared_memory_size: u32,
    /// The largest number of invocations in one workgroup.
    pub max_compute_workgroup_invocations: u32,
    /// The largest workgroup count in each dimension.
    pub max_compute_workgroup_count: [u32; 3],
    /// The largest push constant block, in bytes.
    pub max_push_constants_size: u32,
    /// The default subgroup size of the device.
    pub subgroup_size: u32,
    /// The smallest subgroup size that the device supports.
    pub min_subgroup_size: u32,
    /// The largest subgroup size that the device supports.
    pub max_subgroup_size: u32,
    /// Whether compute shaders support basic and arithmetic subgroup operations.
    pub subgroup_arithmetic: bool,
    /// Whether compute pipelines support fixed full subgroups of size 32.
    /// Requires 8 subgroups, 256 invocations, and 16384 bytes of shared memory.
    pub subgroup_size_32_control: bool,
    /// The largest number of memory allocations that the device supports at once.
    pub max_memory_allocation_count: u32,
    /// The queue family of the compute queue.
    pub queue_family: u32,
}

impl VulkanCapabilities {
    /// Formats a concise summary of the device limits and memory heap sizes.
    pub fn summary(&self) -> String {
        let (maj, min, patch) = self.api_version;
        let [gx, gy, gz] = self.max_compute_workgroup_count;
        format!(
            "{} type={:?} api={maj}.{min}.{patch} vendor=0x{:04x} device=0x{:04x} \
             device_local_bytes={} host_visible_bytes={} min_ssbo_align={} max_ssbo_range={} \
             max_shmem={} max_wg_inv={} max_wg_count=[{gx},{gy},{gz}] max_push={} \
             subgroup={}/{}/{} subgroup_arith={} sub32_ctrl={} max_allocs={} queue_family={}",
            self.device_name,
            self.device_type,
            self.vendor_id,
            self.device_id,
            self.device_local_heap_bytes,
            self.host_visible_heap_bytes,
            self.min_storage_buffer_offset_alignment,
            self.max_storage_buffer_range,
            self.max_compute_shared_memory_size,
            self.max_compute_workgroup_invocations,
            self.max_push_constants_size,
            self.min_subgroup_size,
            self.subgroup_size,
            self.max_subgroup_size,
            self.subgroup_arithmetic,
            self.subgroup_size_32_control,
            self.max_memory_allocation_count,
            self.queue_family,
        )
    }
}

/// One Vulkan device with its compute queue.
///
/// Every object that the context hands out must be gone before the context drops.
pub struct VulkanContext {
    // The pipelines come first: the drop of the context takes them out and destroys them before
    // the logical device.
    pipelines: [OnceLock<ComputePipeline>; PIPELINE_SLOTS],
    device: ash::Device,
    instance: ash::Instance,
    // The loader is never read. The field keeps its library loaded until the instance is gone.
    #[allow(dead_code)]
    entry: ash::Entry,
    physical_device: vk::PhysicalDevice,
    queue: vk::Queue,
    memory_properties: vk::PhysicalDeviceMemoryProperties,
    capabilities: VulkanCapabilities,
}

impl VulkanContext {
    /// Opens the Vulkan device whose name contains `selector`. Without a selector, it opens the
    /// first compute device that supports Vulkan 1.3 or newer.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a missing loader, for a selector without a device, and
    /// for a failed Vulkan call. The message of a missing device lists the device names.
    pub fn new(selector: Option<&str>) -> Result<Self, EngError> {
        Self::open_with(|instance| open_device(instance, selector))
    }

    /// Opens the Vulkan device at `index` in the instance device list.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a missing loader, an out-of-range index, an unsupported
    /// device, or a failed Vulkan call.
    pub fn open_index(index: usize) -> Result<Self, EngError> {
        Self::open_with(|instance| open_device_index(instance, index))
    }

    /// Creates a Vulkan 1.3 instance and initializes the device chosen by `opener`.
    fn open_with(
        opener: impl FnOnce(
            &ash::Instance,
        )
            -> Result<(vk::PhysicalDevice, String, u32, ash::Device, bool), EngError>,
    ) -> Result<Self, EngError> {
        // SAFETY: the call reads the Vulkan loader of the platform and returns an entry whose
        // functions are valid until its library is unloaded. The context keeps the entry as a
        // field until the instance is destroyed.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|error| fail(format!("load the Vulkan loader: {error}")))?;
        let application = vk::ApplicationInfo::default()
            .application_name(c"fifi")
            .api_version(vk::API_VERSION_1_3);
        // SAFETY: `entry` is a loaded loader, and the create info outlives the call.
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&application),
                None,
            )
        }
        .map_err(|error| fail(format!("create the instance: {error}")))?;
        let (physical_device, name, queue_family, device, subgroup_size_control_enabled) =
            match opener(&instance) {
                Ok(opened) => opened,
                Err(error) => {
                    // SAFETY: the instance is valid, the failed step created no device, and no
                    // object of the instance is in use.
                    unsafe { instance.destroy_instance(None) };
                    return Err(error);
                }
            };
        // SAFETY: the device was created with one queue at index zero of `queue_family`.
        let queue = unsafe { device.get_device_queue(queue_family, 0) };
        // SAFETY: the physical device comes from the instance.
        let memory_properties =
            unsafe { instance.get_physical_device_memory_properties(physical_device) };
        let capabilities = read_capabilities(
            &instance,
            physical_device,
            name,
            queue_family,
            &memory_properties,
            subgroup_size_control_enabled,
        );
        Ok(Self {
            pipelines: [const { OnceLock::new() }; PIPELINE_SLOTS],
            device,
            instance,
            entry,
            physical_device,
            queue,
            memory_properties,
            capabilities,
        })
    }

    /// Opens the Vulkan device named by `FIFI_VULKAN_DEVICE`.
    ///
    /// An unset value, an empty value, or `auto` opens the first Vulkan 1.3 compute device. Any
    /// other value matches a substring of the device name.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::BadRequest`] for a non-UTF-8 selector and [`EngError::Backend`] for a
    /// missing loader, a missing device, or a failed call.
    pub fn from_env() -> Result<Self, EngError> {
        match Self::selector_from_env()? {
            VulkanDeviceSelector::Unset | VulkanDeviceSelector::Auto => Self::new(None),
            VulkanDeviceSelector::Substring(selector) => Self::new(Some(&selector)),
        }
    }

    /// Reads the `FIFI_VULKAN_DEVICE` device selector from the process environment.
    pub(crate) fn selector_from_env() -> Result<VulkanDeviceSelector, EngError> {
        parse_device_selector(std::env::var("FIFI_VULKAN_DEVICE"))
    }

    /// Lists `(physical_device_index, device_name)` for every compute-capable Vulkan 1.3 device.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a missing loader or a failed Vulkan call.
    pub fn enumerate_devices() -> Result<Vec<(usize, String)>, EngError> {
        // SAFETY: the loader stays in scope until the temporary instance is destroyed.
        let entry = unsafe { ash::Entry::load() }
            .map_err(|error| fail(format!("load the Vulkan loader: {error}")))?;
        let application = vk::ApplicationInfo::default()
            .application_name(c"fifi")
            .api_version(vk::API_VERSION_1_3);
        // SAFETY: `entry` is loaded, and `application` outlives the call.
        let instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default().application_info(&application),
                None,
            )
        }
        .map_err(|error| fail(format!("create the instance: {error}")))?;
        let result = (|| {
            // SAFETY: `instance` is valid, and the call reads the device list.
            let devices = unsafe { instance.enumerate_physical_devices() }
                .map_err(|error| fail(format!("enumerate the physical devices: {error}")))?;
            let mut found = Vec::new();
            for (index, physical_device) in devices.into_iter().enumerate() {
                if compute_queue_family(&instance, physical_device).is_none() {
                    continue;
                }
                // SAFETY: `physical_device` comes from the enumeration above.
                let properties =
                    unsafe { instance.get_physical_device_properties(physical_device) };
                if properties.api_version >= vk::API_VERSION_1_3 {
                    found.push((index, device_name(&properties)));
                }
            }
            Ok(found)
        })();
        // SAFETY: no logical device or child object was created on this temporary instance.
        unsafe { instance.destroy_instance(None) };
        result
    }

    /// The limits of the device.
    pub fn capabilities(&self) -> &VulkanCapabilities {
        &self.capabilities
    }

    /// The pipeline `id`, built on first use.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a failed pipeline build.
    pub fn pipeline(&self, id: PipelineId) -> Result<&ComputePipeline, EngError> {
        let slot = &self.pipelines[id.index()];
        match slot.get() {
            Some(pipeline) => Ok(pipeline),
            None => {
                // A thread that fills the slot during this build builds the same pipeline, so
                // the slot keeps that one.
                let _ = slot.set(ComputePipeline::new(self, id.shader(), &[])?);
                slot.get()
                    .ok_or_else(|| fail("the pipeline slot is empty after its build"))
            }
        }
    }

    /// The logical device of this context.
    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// The instance that owns the logical device.
    pub fn instance(&self) -> &ash::Instance {
        &self.instance
    }

    /// The physical device behind the logical device.
    pub fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device
    }

    /// The compute queue of this context.
    pub fn queue(&self) -> vk::Queue {
        self.queue
    }

    /// The queue family of the compute queue.
    pub fn queue_family(&self) -> u32 {
        self.capabilities.queue_family
    }

    /// The memory types and memory heaps of the device.
    pub fn memory_properties(&self) -> &vk::PhysicalDeviceMemoryProperties {
        &self.memory_properties
    }

    /// The index of the first memory type that `requirements` permits and that carries every
    /// flag in `flags`.
    pub fn memory_type(
        &self,
        requirements: vk::MemoryRequirements,
        flags: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let count = (self.memory_properties.memory_type_count as usize)
            .min(self.memory_properties.memory_types.len());
        self.memory_properties.memory_types[..count]
            .iter()
            .enumerate()
            .find(|(index, memory_type)| {
                let permitted = requirements.memory_type_bits & (1u32 << index);
                permitted != 0 && memory_type.property_flags.contains(flags)
            })
            .map(|(index, _)| index as u32)
    }
}

impl Drop for VulkanContext {
    /// Destroys the pipelines, then the logical device, then the instance.
    fn drop(&mut self) {
        let pipelines = std::mem::replace(
            &mut self.pipelines,
            [const { OnceLock::new() }; PIPELINE_SLOTS],
        );
        drop(pipelines);
        // SAFETY: every pipeline of the context is gone, and every submission of the device has
        // waited for its fence.
        unsafe { self.device.destroy_device(None) };
        // SAFETY: the logical device is gone, and no other object of the instance is in use.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// Parsed value of the `FIFI_VULKAN_DEVICE` device selector.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum VulkanDeviceSelector {
    /// The variable is unset or empty.
    Unset,
    /// The variable selects the first Vulkan 1.3 compute device.
    Auto,
    /// The variable selects a device whose name contains the string.
    Substring(String),
}

/// Parses a raw `FIFI_VULKAN_DEVICE` lookup result.
fn parse_device_selector(
    value: Result<String, std::env::VarError>,
) -> Result<VulkanDeviceSelector, EngError> {
    match value {
        Ok(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                Ok(VulkanDeviceSelector::Unset)
            } else if trimmed.eq_ignore_ascii_case("auto") {
                Ok(VulkanDeviceSelector::Auto)
            } else {
                Ok(VulkanDeviceSelector::Substring(trimmed.to_owned()))
            }
        }
        Err(std::env::VarError::NotPresent) => Ok(VulkanDeviceSelector::Unset),
        Err(std::env::VarError::NotUnicode(_)) => Err(EngError::BadRequest(
            "FIFI_VULKAN_DEVICE is not valid UTF-8".to_owned(),
        )),
    }
}

/// Validates version and queue support, then creates one compute queue on `physical_device`.
fn create_device_for_physical(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    name: String,
) -> Result<(vk::PhysicalDevice, String, u32, ash::Device, bool), EngError> {
    // SAFETY: the physical device comes from the enumeration of `instance`, and the call reads
    // its properties.
    let version = unsafe { instance.get_physical_device_properties(physical_device) }.api_version;
    if version < vk::API_VERSION_1_3 {
        return Err(fail(format!(
            "device {name} supports Vulkan {}.{}, and the backend needs 1.3",
            vk::api_version_major(version),
            vk::api_version_minor(version),
        )));
    }
    let queue_family = compute_queue_family(instance, physical_device)
        .ok_or_else(|| fail(format!("device {name} has no compute queue family")))?;
    let mut supported_v13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut features2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut supported_v13);
    // SAFETY: `physical_device` is valid and the feature chain outlives the call.
    unsafe { instance.get_physical_device_features2(physical_device, &mut features2) };
    let enable_sub_ctrl =
        supported_v13.subgroup_size_control != 0 && supported_v13.compute_full_subgroups != 0;
    let mut enabled_v13 = vk::PhysicalDeviceVulkan13Features::default()
        .subgroup_size_control(true)
        .compute_full_subgroups(true);
    let queues = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family)
        .queue_priorities(&[1.0])];
    let mut create_info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
    if enable_sub_ctrl {
        create_info = create_info.push_next(&mut enabled_v13);
    }
    // SAFETY: the device comes from the instance, and `create_info` plus any chained feature
    // struct outlive the call.
    let device = unsafe { instance.create_device(physical_device, &create_info, None) }
        .map_err(|error| fail(format!("create the device {name}: {error}")))?;
    Ok((physical_device, name, queue_family, device, enable_sub_ctrl))
}

/// Selects the compute device of `instance` that `selector` names and opens it with one queue.
fn open_device(
    instance: &ash::Instance,
    selector: Option<&str>,
) -> Result<(vk::PhysicalDevice, String, u32, ash::Device, bool), EngError> {
    let (physical_device, name) = select_device(instance, selector)?;
    create_device_for_physical(instance, physical_device, name)
}

/// Opens the physical device at `index` in `instance` with one compute queue.
fn open_device_index(
    instance: &ash::Instance,
    index: usize,
) -> Result<(vk::PhysicalDevice, String, u32, ash::Device, bool), EngError> {
    // SAFETY: `instance` is a valid instance, and the call reads the device list.
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|error| fail(format!("enumerate the physical devices: {error}")))?;
    let physical_device = *devices.get(index).ok_or_else(|| {
        fail(format!(
            "device index {index} is out of range for {} Vulkan devices",
            devices.len()
        ))
    })?;
    // SAFETY: `physical_device` comes from the enumeration above.
    let properties = unsafe { instance.get_physical_device_properties(physical_device) };
    create_device_for_physical(instance, physical_device, device_name(&properties))
}

/// Chooses the index of the first qualifying compute device from `(api_version, name)` pairs.
fn choose_compute_device(
    candidates: &[(u32, String)],
    selector: Option<&str>,
) -> Result<usize, EngError> {
    if candidates.is_empty() {
        return Err(fail(
            "no device has a compute queue; the compute devices are []",
        ));
    }
    let available = candidates
        .iter()
        .map(|(_, name)| name.as_str())
        .collect::<Vec<_>>()
        .join(", ");
    match selector {
        None => {
            if let Some(index) = candidates
                .iter()
                .position(|(version, _)| *version >= vk::API_VERSION_1_3)
            {
                return Ok(index);
            }
            let rejected = candidates
                .iter()
                .map(|(version, name)| {
                    format!(
                        "{name} ({}.{})",
                        vk::api_version_major(*version),
                        vk::api_version_minor(*version)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            Err(fail(format!(
                "no compute device supports Vulkan 1.3 or newer; the compute devices are [{rejected}]"
            )))
        }
        Some(wanted) => {
            if let Some(index) = candidates.iter().position(|(version, name)| {
                name.contains(wanted) && *version >= vk::API_VERSION_1_3
            }) {
                return Ok(index);
            }
            if let Some((version, name)) = candidates.iter().find(|(_, name)| name.contains(wanted))
            {
                return Err(fail(format!(
                    "device {name} supports Vulkan {}.{}, and the backend needs 1.3",
                    vk::api_version_major(*version),
                    vk::api_version_minor(*version),
                )));
            }
            Err(fail(format!(
                "no device is named like {wanted:?}; the compute devices are [{available}]"
            )))
        }
    }
}

/// Selects the first qualifying compute device whose name contains `selector`. Takes the first
/// Vulkan 1.3 compute device for `None`.
fn select_device(
    instance: &ash::Instance,
    selector: Option<&str>,
) -> Result<(vk::PhysicalDevice, String), EngError> {
    // SAFETY: `instance` is a valid instance, and the call reads the device list.
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|error| fail(format!("enumerate the physical devices: {error}")))?;
    let mut handles = Vec::new();
    let mut candidates = Vec::new();
    for physical_device in devices {
        if compute_queue_family(instance, physical_device).is_none() {
            continue;
        }
        // SAFETY: the physical device comes from the enumeration above.
        let properties = unsafe { instance.get_physical_device_properties(physical_device) };
        handles.push(physical_device);
        candidates.push((properties.api_version, device_name(&properties)));
    }
    let index = choose_compute_device(&candidates, selector)?;
    Ok((handles[index], candidates[index].1.clone()))
}

/// The index of the first queue family that supports compute work.
fn compute_queue_family(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
) -> Option<u32> {
    // SAFETY: the physical device comes from an enumeration of `instance`.
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical_device) };
    families
        .iter()
        .position(|family| family.queue_flags.contains(vk::QueueFlags::COMPUTE))
        .map(|index| index as u32)
}

/// The device name of `properties`.
fn device_name(properties: &vk::PhysicalDeviceProperties) -> String {
    // SAFETY: the driver fills `device_name` with a NUL-terminated string.
    unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// Computes device-local and host-visible heap totals from `memory_properties`.
fn heap_totals(memory_properties: &vk::PhysicalDeviceMemoryProperties) -> (u64, u64) {
    let heap_count =
        (memory_properties.memory_heap_count as usize).min(memory_properties.memory_heaps.len());
    let type_count =
        (memory_properties.memory_type_count as usize).min(memory_properties.memory_types.len());
    let mut device_local_heap_bytes = 0u64;
    for heap in &memory_properties.memory_heaps[..heap_count] {
        if heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
            device_local_heap_bytes = device_local_heap_bytes.saturating_add(heap.size);
        }
    }
    let mut host_visible_heaps = [false; vk::MAX_MEMORY_HEAPS];
    for memory_type in &memory_properties.memory_types[..type_count] {
        if memory_type
            .property_flags
            .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            && let Some(seen) = host_visible_heaps.get_mut(memory_type.heap_index as usize)
        {
            *seen = true;
        }
    }
    let mut host_visible_heap_bytes = 0u64;
    for (heap, seen) in memory_properties.memory_heaps[..heap_count]
        .iter()
        .zip(&host_visible_heaps[..heap_count])
    {
        if *seen {
            host_visible_heap_bytes = host_visible_heap_bytes.saturating_add(heap.size);
        }
    }
    (device_local_heap_bytes, host_visible_heap_bytes)
}

/// Reads the limits of `physical_device` into a capability record.
fn read_capabilities(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    name: String,
    queue_family: u32,
    memory_properties: &vk::PhysicalDeviceMemoryProperties,
    subgroup_size_control_enabled: bool,
) -> VulkanCapabilities {
    let mut subgroup = vk::PhysicalDeviceSubgroupProperties::default();
    let mut size_control = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
    let mut properties = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut subgroup)
        .push_next(&mut size_control);
    // SAFETY: the chain is `properties`, then `subgroup`, then `size_control`. All three live for
    // the call.
    unsafe { instance.get_physical_device_properties2(physical_device, &mut properties) };
    let device = properties.properties;
    let limits = &device.limits;
    let (device_local_heap_bytes, host_visible_heap_bytes) = heap_totals(memory_properties);
    let subgroup_arithmetic = subgroup
        .supported_stages
        .contains(vk::ShaderStageFlags::COMPUTE)
        && subgroup
            .supported_operations
            .contains(vk::SubgroupFeatureFlags::BASIC | vk::SubgroupFeatureFlags::ARITHMETIC);
    let subgroup_size_32_control = subgroup_size_control_enabled
        && size_control
            .required_subgroup_size_stages
            .contains(vk::ShaderStageFlags::COMPUTE)
        && size_control.min_subgroup_size <= 32
        && size_control.max_subgroup_size >= 32
        && size_control.max_compute_workgroup_subgroups >= 8
        && limits.max_compute_work_group_invocations >= 256
        && limits.max_compute_shared_memory_size >= 16_384;
    VulkanCapabilities {
        device_name: name,
        device_type: device.device_type,
        api_version: (
            vk::api_version_major(device.api_version),
            vk::api_version_minor(device.api_version),
            vk::api_version_patch(device.api_version),
        ),
        vendor_id: device.vendor_id,
        device_id: device.device_id,
        device_local_heap_bytes,
        host_visible_heap_bytes,
        min_storage_buffer_offset_alignment: limits.min_storage_buffer_offset_alignment,
        max_storage_buffer_range: u64::from(limits.max_storage_buffer_range),
        max_compute_shared_memory_size: limits.max_compute_shared_memory_size,
        max_compute_workgroup_invocations: limits.max_compute_work_group_invocations,
        max_compute_workgroup_count: limits.max_compute_work_group_count,
        max_push_constants_size: limits.max_push_constants_size,
        subgroup_size: subgroup.subgroup_size,
        min_subgroup_size: size_control.min_subgroup_size,
        max_subgroup_size: size_control.max_subgroup_size,
        subgroup_arithmetic,
        subgroup_size_32_control,
        max_memory_allocation_count: limits.max_memory_allocation_count,
        queue_family,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The name that the Mesa software rasterizer reports.
    const LAVAPIPE: &str = "llvmpipe";

    fn assert_common_capabilities(context: &VulkanContext) {
        let capabilities = context.capabilities();
        assert!(capabilities.min_storage_buffer_offset_alignment <= 256);
        assert!(capabilities.max_storage_buffer_range >= 1 << 27);
        assert!(capabilities.max_compute_workgroup_invocations >= 128);
        assert!(capabilities.min_subgroup_size <= capabilities.subgroup_size);
        assert!(capabilities.subgroup_size <= capabilities.max_subgroup_size);
        assert!(capabilities.max_memory_allocation_count >= 4096);
        assert!(capabilities.device_local_heap_bytes > 0);
        assert!(capabilities.host_visible_heap_bytes > 0);
        assert_eq!(capabilities.queue_family, context.queue_family());
    }

    #[test]
    fn choose_compute_device_skips_old_device_for_auto_selection() {
        let devices = vec![
            (vk::make_api_version(0, 1, 2, 0), "Old GPU".to_owned()),
            (vk::make_api_version(0, 1, 4, 0), "Modern GPU".to_owned()),
        ];
        assert_eq!(choose_compute_device(&devices, None).expect("pick"), 1);
    }

    #[test]
    fn choose_compute_device_refuses_when_all_devices_are_below_1_3() {
        let devices = vec![
            (vk::make_api_version(0, 1, 1, 0), "Old A".to_owned()),
            (vk::make_api_version(0, 1, 2, 5), "Old B".to_owned()),
        ];
        let error = choose_compute_device(&devices, None).expect_err("refused");
        let desc = error.describe();
        assert!(desc.contains("Vulkan 1.3"), "{desc}");
        assert!(desc.contains("Old A (1.1)"), "{desc}");
        assert!(desc.contains("Old B (1.2)"), "{desc}");
    }

    #[test]
    fn choose_compute_device_refuses_old_selector_and_prefers_newer_match() {
        let old_only = vec![(vk::make_api_version(0, 1, 2, 0), "Acme GPU".to_owned())];
        let error = choose_compute_device(&old_only, Some("Acme")).expect_err("refused");
        let desc = error.describe();
        assert!(desc.contains("Acme GPU"), "{desc}");
        assert!(desc.contains("Vulkan 1.2"), "{desc}");
        assert!(desc.contains("1.3"), "{desc}");

        let mixed = vec![
            (vk::make_api_version(0, 1, 2, 0), "Acme Old".to_owned()),
            (vk::make_api_version(0, 1, 3, 0), "Acme New".to_owned()),
        ];
        assert_eq!(
            choose_compute_device(&mixed, Some("Acme")).expect("pick newer"),
            1
        );
    }

    #[test]
    fn choose_compute_device_lists_devices_for_missing_selector() {
        let devices = vec![
            (vk::make_api_version(0, 1, 4, 0), "Alpha GPU".to_owned()),
            (vk::make_api_version(0, 1, 4, 0), "Beta GPU".to_owned()),
        ];
        let error = choose_compute_device(&devices, Some("Gamma")).expect_err("missing");
        let desc = error.describe();
        assert!(desc.contains("Gamma"), "{desc}");
        assert!(desc.contains("Alpha GPU"), "{desc}");
        assert!(desc.contains("Beta GPU"), "{desc}");
    }

    #[test]
    fn capabilities_summary_includes_limits_and_heaps() {
        let caps = VulkanCapabilities {
            device_name: "Test GPU".to_owned(),
            device_type: vk::PhysicalDeviceType::DISCRETE_GPU,
            api_version: (1, 4, 312),
            vendor_id: 0x10de,
            device_id: 0x2204,
            device_local_heap_bytes: 24 << 30,
            host_visible_heap_bytes: 48 << 30,
            min_storage_buffer_offset_alignment: 64,
            max_storage_buffer_range: 1 << 30,
            max_compute_shared_memory_size: 49_152,
            max_compute_workgroup_invocations: 1024,
            max_compute_workgroup_count: [65535, 65535, 65535],
            max_push_constants_size: 256,
            subgroup_size: 32,
            min_subgroup_size: 32,
            max_subgroup_size: 32,
            subgroup_arithmetic: true,
            subgroup_size_32_control: true,
            max_memory_allocation_count: 4294,
            queue_family: 2,
        };
        let summary = caps.summary();
        assert!(summary.contains("Test GPU"), "{summary}");
        assert!(summary.contains("api=1.4.312"), "{summary}");
        assert!(summary.contains("vendor=0x10de"), "{summary}");
        assert!(
            summary.contains("device_local_bytes=25769803776"),
            "{summary}"
        );
        assert!(
            summary.contains("host_visible_bytes=51539607552"),
            "{summary}"
        );
        assert!(summary.contains("subgroup=32/32/32"), "{summary}");
        assert!(summary.contains("subgroup_arith=true"), "{summary}");
        assert!(summary.contains("sub32_ctrl=true"), "{summary}");
    }

    #[test]
    fn parse_device_selector_handles_unset_auto_substring_and_invalid_utf8() {
        assert_eq!(
            parse_device_selector(Err(std::env::VarError::NotPresent)).expect("unset"),
            VulkanDeviceSelector::Unset
        );
        assert_eq!(
            parse_device_selector(Ok("   ".to_owned())).expect("blank"),
            VulkanDeviceSelector::Unset
        );
        assert_eq!(
            parse_device_selector(Ok("auto".to_owned())).expect("auto"),
            VulkanDeviceSelector::Auto
        );
        assert_eq!(
            parse_device_selector(Ok(" AUTO ".to_owned())).expect("AUTO"),
            VulkanDeviceSelector::Auto
        );
        assert_eq!(
            parse_device_selector(Ok(" RTX 3090 ".to_owned())).expect("substring"),
            VulkanDeviceSelector::Substring("RTX 3090".to_owned())
        );
        let invalid = parse_device_selector(Err(std::env::VarError::NotUnicode(
            std::ffi::OsString::from("bad"),
        )))
        .expect_err("invalid utf8");
        assert!(matches!(invalid, EngError::BadRequest(_)), "{invalid:?}");
    }

    #[test]
    #[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
    fn lavapipe_context_reports_its_capabilities() {
        let context = VulkanContext::new(Some(LAVAPIPE)).expect("lavapipe context");
        let capabilities = context.capabilities();
        assert!(capabilities.device_name.contains(LAVAPIPE));
        assert_eq!(capabilities.device_type, vk::PhysicalDeviceType::CPU);
        assert_common_capabilities(&context);
    }

    #[test]
    #[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
    fn selected_device_reports_its_capabilities() {
        let context = super::super::test_context();
        eprintln!("[vulkan] {}", context.capabilities().summary());
        assert_common_capabilities(&context);
    }

    #[test]
    #[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
    fn the_first_compute_device_opens_without_a_selector() {
        let context = VulkanContext::new(None).expect("first compute device");
        assert!(!context.capabilities().device_name.is_empty());
    }

    #[test]
    #[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
    fn a_selector_without_a_device_names_the_selector() {
        let error = match VulkanContext::new(Some("no-such-vulkan-device")) {
            Ok(_) => panic!("a selector without a device must fail"),
            Err(error) => error,
        };
        assert_eq!(error.code(), "backend_error");
        let description = error.describe();
        assert!(
            description.contains("no-such-vulkan-device"),
            "{description}"
        );
    }
}
