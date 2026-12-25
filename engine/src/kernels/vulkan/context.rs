//! One Vulkan device with its compute queue.
//!
//! [`VulkanContext::new`] opens the loader, creates an instance, and selects a physical device.
//! The selector is a substring of the device name. Without a selector, the context takes the
//! first device that has a compute queue. The context owns the loader, the instance, and the
//! logical device, and it reports the device limits in a [`VulkanCapabilities`] record.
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
const PIPELINE_SLOTS: usize = 2;
const _: () = assert!(PipelineId::ALL.len() == PIPELINE_SLOTS);

/// Builds the `Backend` failure of this module.
fn fail(message: impl Into<String>) -> EngError {
    EngError::Backend {
        operation: OPERATION,
        message: message.into(),
    }
}

/// What the planner may assume about one Vulkan device.
///
/// The record holds the limits that the backend derives its own bounds from: buffer offsets,
/// storage ranges, workgroup sizes, and the subgroup size. A kernel reads the subgroup size from
/// here, because a software rasterizer can report a subgroup of four.
// TODO(vulkan-limits-dump): no code prints or serializes the limits of one device.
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
    /// The required alignment of a storage buffer offset.
    pub min_storage_buffer_offset_alignment: u64,
    /// The largest range that one storage buffer descriptor can cover.
    pub max_storage_buffer_range: u64,
    /// The shared memory that one workgroup can use, in bytes.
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
    /// The largest number of memory allocations that the device supports at once.
    pub max_memory_allocation_count: u32,
    /// The queue family of the compute queue.
    pub queue_family: u32,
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
    /// first device that has a compute queue.
    ///
    /// # Errors
    ///
    /// Returns [`EngError::Backend`] for a missing loader, for a selector without a device, and
    /// for a failed Vulkan call. The message of a missing device lists the device names.
    pub fn new(selector: Option<&str>) -> Result<Self, EngError> {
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
        let (physical_device, name, queue_family, device) = match open_device(&instance, selector) {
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
        let capabilities = read_capabilities(&instance, physical_device, name, queue_family);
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
        let count = self.memory_properties.memory_type_count as usize;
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

/// Selects the compute device of `instance` that `selector` names and opens it with one queue.
// TODO(vulkan-version-refusal-test): the refusal of a device below 1.3 has no test.
fn open_device(
    instance: &ash::Instance,
    selector: Option<&str>,
) -> Result<(vk::PhysicalDevice, String, u32, ash::Device), EngError> {
    let (physical_device, name) = select_device(instance, selector)?;
    // SAFETY: the physical device comes from the enumeration of `instance`, and the call only
    // reads its properties.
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
    // SAFETY: the device comes from the instance, and the queue create info outlives the call.
    let device = unsafe {
        instance.create_device(
            physical_device,
            &vk::DeviceCreateInfo::default().queue_create_infos(&[
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(queue_family)
                    .queue_priorities(&[1.0]),
            ]),
            None,
        )
    }
    .map_err(|error| fail(format!("create the device {name}: {error}")))?;
    Ok((physical_device, name, queue_family, device))
}

/// Selects the first compute device whose name contains `selector`. It takes the first compute
/// device for `None`.
// TODO(vulkan-version-selection): a first compute device below 1.3 hides a later qualifying one.
fn select_device(
    instance: &ash::Instance,
    selector: Option<&str>,
) -> Result<(vk::PhysicalDevice, String), EngError> {
    // SAFETY: `instance` is a valid instance, and the call only reads the device list.
    let devices = unsafe { instance.enumerate_physical_devices() }
        .map_err(|error| fail(format!("enumerate the physical devices: {error}")))?;
    let mut names = Vec::new();
    let mut chosen = None;
    let compute_devices = devices
        .into_iter()
        .filter(|device| compute_queue_family(instance, *device).is_some());
    for physical_device in compute_devices {
        // SAFETY: the physical device comes from the enumeration above.
        let properties = unsafe { instance.get_physical_device_properties(physical_device) };
        let name = device_name(&properties);
        let matches = selector.is_none_or(|wanted| name.contains(wanted));
        chosen = chosen.or_else(|| matches.then(|| (physical_device, name.clone())));
        names.push(name);
    }
    let available = names.join(", ");
    chosen.ok_or_else(|| match selector {
        Some(wanted) => fail(format!(
            "no device is named like {wanted:?}; the compute devices are [{available}]"
        )),
        None => fail(format!(
            "no device has a compute queue; the compute devices are [{available}]"
        )),
    })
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

/// Reads the limits of `physical_device` into a capability record.
fn read_capabilities(
    instance: &ash::Instance,
    physical_device: vk::PhysicalDevice,
    name: String,
    queue_family: u32,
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
        min_storage_buffer_offset_alignment: limits.min_storage_buffer_offset_alignment,
        max_storage_buffer_range: u64::from(limits.max_storage_buffer_range),
        max_compute_shared_memory_size: limits.max_compute_shared_memory_size,
        max_compute_workgroup_invocations: limits.max_compute_work_group_invocations,
        max_compute_workgroup_count: limits.max_compute_work_group_count,
        max_push_constants_size: limits.max_push_constants_size,
        subgroup_size: subgroup.subgroup_size,
        min_subgroup_size: size_control.min_subgroup_size,
        max_subgroup_size: size_control.max_subgroup_size,
        max_memory_allocation_count: limits.max_memory_allocation_count,
        queue_family,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The name that the Mesa software rasterizer reports.
    const LAVAPIPE: &str = "llvmpipe";

    #[test]
    #[ignore = "requires a Vulkan device (lavapipe or a GPU)"]
    fn lavapipe_context_reports_its_capabilities() {
        let context = VulkanContext::new(Some(LAVAPIPE)).expect("lavapipe context");
        let capabilities = context.capabilities();
        assert!(capabilities.device_name.contains(LAVAPIPE));
        assert_eq!(capabilities.device_type, vk::PhysicalDeviceType::CPU);
        assert!(capabilities.min_storage_buffer_offset_alignment <= 256);
        assert!(capabilities.max_storage_buffer_range >= 1 << 27);
        assert!(capabilities.max_compute_workgroup_invocations >= 128);
        assert!(capabilities.min_subgroup_size <= capabilities.subgroup_size);
        assert!(capabilities.subgroup_size <= capabilities.max_subgroup_size);
        assert!(capabilities.max_memory_allocation_count >= 4096);
        assert_eq!(capabilities.queue_family, context.queue_family());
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
