//! Minimal PJRT C API declarations used by the dynamic plugin loader and
//! single-device execution path.

#![allow(dead_code)]

use std::ffi::{c_char, c_void};

/// Opaque PJRT C API table.
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Api {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) pjrt_api_version: PJRT_Api_Version,
    pub(crate) pjrt_error_destroy: PjrtErrorDestroy,
    pub(crate) pjrt_error_message: PjrtErrorMessage,
    pub(crate) pjrt_error_get_code: *const c_void,
    pub(crate) pjrt_plugin_initialize: *const c_void,
    pub(crate) pjrt_plugin_attributes: *const c_void,
    pub(crate) pjrt_event_destroy: PjrtEventDestroy,
    pub(crate) pjrt_event_is_ready: *const c_void,
    pub(crate) pjrt_event_error: PjrtEventError,
    pub(crate) pjrt_event_await: PjrtEventAwait,
    pub(crate) pjrt_event_on_ready: *const c_void,
    pub(crate) pjrt_client_create: PjrtClientCreate,
    pub(crate) pjrt_client_destroy: PjrtClientDestroy,
    pub(crate) pjrt_client_platform_name: *const c_void,
    pub(crate) pjrt_client_process_index: *const c_void,
    pub(crate) pjrt_client_platform_version: *const c_void,
    pub(crate) pjrt_client_devices: *const c_void,
    pub(crate) pjrt_client_addressable_devices: PjrtClientAddressableDevices,
    pub(crate) pjrt_client_lookup_device: *const c_void,
    pub(crate) pjrt_client_lookup_addressable_device: *const c_void,
    pub(crate) pjrt_client_addressable_memories: *const c_void,
    pub(crate) pjrt_client_compile: PjrtClientCompile,
    pub(crate) pjrt_client_default_device_assignment: *const c_void,
    pub(crate) pjrt_client_buffer_from_host_buffer: PjrtClientBufferFromHostBuffer,
    pub(crate) pjrt_device_description_id: *const c_void,
    pub(crate) pjrt_device_description_process_index: *const c_void,
    pub(crate) pjrt_device_description_attributes: *const c_void,
    pub(crate) pjrt_device_description_kind: PjrtDeviceDescriptionKind,
    pub(crate) pjrt_device_description_debug_string: *const c_void,
    pub(crate) pjrt_device_description_to_string: *const c_void,
    pub(crate) pjrt_device_get_description: PjrtDeviceGetDescription,
    pub(crate) pjrt_device_is_addressable: *const c_void,
    pub(crate) pjrt_device_local_hardware_id: *const c_void,
    pub(crate) pjrt_device_addressable_memories: *const c_void,
    pub(crate) pjrt_device_default_memory: *const c_void,
    pub(crate) pjrt_device_memory_stats: PjrtDeviceMemoryStats,
    pub(crate) pjrt_memory_id: *const c_void,
    pub(crate) pjrt_memory_kind: *const c_void,
    pub(crate) pjrt_memory_debug_string: *const c_void,
    pub(crate) pjrt_memory_to_string: *const c_void,
    pub(crate) pjrt_memory_addressable_by_devices: *const c_void,
    pub(crate) pjrt_executable_destroy: PjrtExecutableDestroy,
    pub(crate) pjrt_executable_name: *const c_void,
    pub(crate) pjrt_executable_num_replicas: *const c_void,
    pub(crate) pjrt_executable_num_partitions: *const c_void,
    pub(crate) pjrt_executable_num_outputs: PjrtExecutableNumOutputs,
    pub(crate) pjrt_executable_size_of_generated_code_in_bytes: *const c_void,
    pub(crate) pjrt_executable_get_cost_analysis: *const c_void,
    pub(crate) pjrt_executable_output_memory_kinds: *const c_void,
    pub(crate) pjrt_executable_optimized_program: *const c_void,
    pub(crate) pjrt_executable_serialize: PjrtExecutableSerialize,
    pub(crate) pjrt_loaded_executable_destroy: PjrtLoadedExecutableDestroy,
    pub(crate) pjrt_loaded_executable_get_executable: PjrtLoadedExecutableGetExecutable,
    pub(crate) pjrt_loaded_executable_addressable_devices: *const c_void,
    pub(crate) pjrt_loaded_executable_delete: *const c_void,
    pub(crate) pjrt_loaded_executable_is_deleted: *const c_void,
    pub(crate) pjrt_loaded_executable_execute: PjrtLoadedExecutableExecute,
    pub(crate) pjrt_executable_deserialize_and_load: PjrtExecutableDeserializeAndLoad,
    pub(crate) pjrt_loaded_executable_fingerprint: *const c_void,
    pub(crate) pjrt_buffer_destroy: PjrtBufferDestroy,
    pub(crate) pjrt_buffer_element_type: *const c_void,
    pub(crate) pjrt_buffer_dimensions: *const c_void,
    pub(crate) pjrt_buffer_unpadded_dimensions: *const c_void,
    pub(crate) pjrt_buffer_dynamic_dimension_indices: *const c_void,
    pub(crate) pjrt_buffer_get_memory_layout: *const c_void,
    pub(crate) pjrt_buffer_on_device_size_in_bytes: *const c_void,
    pub(crate) pjrt_buffer_device: *const c_void,
    pub(crate) pjrt_buffer_memory: *const c_void,
    pub(crate) pjrt_buffer_delete: *const c_void,
    pub(crate) pjrt_buffer_is_deleted: *const c_void,
    pub(crate) pjrt_buffer_copy_to_device: *const c_void,
    pub(crate) pjrt_buffer_to_host_buffer: PjrtBufferToHostBuffer,
}

/// Entries of the plugin's `PJRT_Api` table after the ones declared in
/// [`PJRT_Api`] (`PJRT_Buffer_IsOnCpu` ... `PJRT_Client_TopologyDescription`)
/// up to `PJRT_Executable_GetCompiledMemoryStats`. Every entry of the table
/// is one function pointer.
const ENTRIES_BEFORE_COMPILED_MEMORY_STATS: usize = 25;

/// `PJRT_Executable_GetCompiledMemoryStats` of the plugin's table `api`, if
/// the table is long enough to hold it (older plugins end earlier) and the
/// entry is set.
///
/// The entry lies beyond the part of the table [`PJRT_Api`] declares, so it
/// is read through the raw pointer, never through a `&PJRT_Api` that would
/// claim more memory than an older plugin provides.
///
/// # Safety
///
/// `api` must point to the live table of a loaded plugin.
pub(crate) unsafe fn executable_get_compiled_memory_stats(
    api: *const PJRT_Api,
) -> Option<PjrtExecutableGetCompiledMemoryStats> {
    let entry = std::mem::size_of::<*const c_void>();
    let offset = std::mem::size_of::<PJRT_Api>() + ENTRIES_BEFORE_COMPILED_MEMORY_STATS * entry;
    // SAFETY: `struct_size` is the first field of every PJRT table.
    let size = unsafe { std::ptr::addr_of!((*api).struct_size).read() };
    if size < offset + entry {
        return None;
    }
    // SAFETY: the plugin's table holds `size` bytes, which cover the entry;
    // a null entry reads as `None`.
    unsafe {
        api.cast::<u8>()
            .add(offset)
            .cast::<Option<PjrtExecutableGetCompiledMemoryStats>>()
            .read()
    }
}

/// Plugin entry point exported by OpenXLA PJRT plugins.
#[allow(non_camel_case_types)]
pub(crate) type GetPjrtApiFn = unsafe extern "C" fn() -> *const PJRT_Api;

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Extension_Base {
    pub(crate) struct_size: usize,
    /// `PJRT_Extension_Type`
    pub(crate) extension_type: u32,
    pub(crate) next: *mut PJRT_Extension_Base,
}

/// `PJRT_Extension_Type_FFI`
pub(crate) const PJRT_EXTENSION_TYPE_FFI: u32 = 5;

/// `PJRT_FFI_Register_Handler_Args` (FFI extension version 3).
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_FFI_Register_Handler_Args {
    pub(crate) struct_size: usize,
    pub(crate) target_name: *const c_char,
    pub(crate) target_name_size: usize,
    pub(crate) handler: *mut c_void,
    pub(crate) platform_name: *const c_char,
    pub(crate) platform_name_size: usize,
    /// `PJRT_FFI_Handler_TraitsBits`
    pub(crate) traits: u32,
}

/// `PJRT_FFI_Extension`: registration of foreign functions for
/// `stablehlo.custom_call`.
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_FFI_Extension {
    pub(crate) base: PJRT_Extension_Base,
    pub(crate) type_register: *const c_void,
    pub(crate) user_data_add: *const c_void,
    pub(crate) register_handler:
        Option<unsafe extern "C" fn(*mut PJRT_FFI_Register_Handler_Args) -> *mut PJRT_Error>,
}

#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Clone, Copy)]
pub(crate) struct PJRT_Api_Version {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) major_version: i32,
    pub(crate) minor_version: i32,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Error {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Event {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Client {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Device {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Memory {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_LoadedExecutable {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Executable {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Buffer {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Clone, Copy)]
pub(crate) enum PJRT_Buffer_MemoryLayout_Type {
    Tiled = 0,
    Strides = 1,
}

#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Clone, Copy)]
pub(crate) struct PJRT_Buffer_MemoryLayout_Tiled {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) minor_to_major: *const i64,
    pub(crate) minor_to_major_size: usize,
    pub(crate) tile_dims: *const i64,
    pub(crate) tile_dim_sizes: *const usize,
    pub(crate) num_tiles: usize,
}

#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Clone, Copy)]
pub(crate) struct PJRT_Buffer_MemoryLayout_Strides {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) byte_strides: *const i64,
    pub(crate) num_byte_strides: usize,
}

#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Clone, Copy)]
pub(crate) union PJRT_Buffer_MemoryLayout_Union {
    pub(crate) tiled: PJRT_Buffer_MemoryLayout_Tiled,
    pub(crate) strides: PJRT_Buffer_MemoryLayout_Strides,
}

#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Clone, Copy)]
pub(crate) struct PJRT_Buffer_MemoryLayout {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) layout: PJRT_Buffer_MemoryLayout_Union,
    pub(crate) type_: PJRT_Buffer_MemoryLayout_Type,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_ExecuteContext {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_MultiSlice_Config {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Error_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) error: *mut PJRT_Error,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Error_Message_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) error: *const PJRT_Error,
    pub(crate) message: *const c_char,
    pub(crate) message_size: usize,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Event_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) event: *mut PJRT_Event,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Event_Error_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) event: *mut PJRT_Event,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Event_Await_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) event: *mut PJRT_Event,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Client_Create_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) create_options: *const c_void,
    pub(crate) num_options: usize,
    pub(crate) kv_get_callback: *const c_void,
    pub(crate) kv_get_user_arg: *mut c_void,
    pub(crate) kv_put_callback: *const c_void,
    pub(crate) kv_put_user_arg: *mut c_void,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) kv_try_get_callback: *const c_void,
    pub(crate) kv_try_get_user_arg: *mut c_void,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Client_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Client_AddressableDevices_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) addressable_devices: *const *mut PJRT_Device,
    pub(crate) num_addressable_devices: usize,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Program {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) code: *mut c_char,
    pub(crate) code_size: usize,
    pub(crate) format: *const c_char,
    pub(crate) format_size: usize,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Client_Compile_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) program: *const PJRT_Program,
    pub(crate) compile_options: *const c_char,
    pub(crate) compile_options_size: usize,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Clone, Copy)]
pub(crate) enum PJRT_Buffer_Type {
    Invalid = 0,
    Pred = 1,
    S8 = 2,
    S16 = 3,
    S32 = 4,
    S64 = 5,
    U8 = 6,
    U16 = 7,
    U32 = 8,
    U64 = 9,
    F16 = 10,
    F32 = 11,
    F64 = 12,
}

#[repr(C)]
#[allow(non_camel_case_types)]
#[derive(Clone, Copy)]
pub(crate) enum PJRT_HostBufferSemantics {
    ImmutableOnlyDuringCall = 0,
    ImmutableUntilTransferCompletes = 1,
    ImmutableZeroCopy = 2,
    MutableZeroCopy = 3,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Client_BufferFromHostBuffer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) data: *const c_void,
    pub(crate) type_: PJRT_Buffer_Type,
    pub(crate) dims: *const i64,
    pub(crate) num_dims: usize,
    pub(crate) byte_strides: *const i64,
    pub(crate) num_byte_strides: usize,
    pub(crate) host_buffer_semantics: PJRT_HostBufferSemantics,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) memory: *mut PJRT_Memory,
    pub(crate) device_layout: *mut PJRT_Buffer_MemoryLayout,
    pub(crate) done_with_host_buffer: *mut PJRT_Event,
    pub(crate) buffer: *mut PJRT_Buffer,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_LoadedExecutable_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Executable_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_LoadedExecutable_GetExecutable_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) loaded_executable: *mut PJRT_LoadedExecutable,
    pub(crate) executable: *mut PJRT_Executable,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Executable_NumOutputs_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) num_outputs: usize,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_ExecuteOptions {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) send_callbacks: *mut *mut c_void,
    pub(crate) recv_callbacks: *mut *mut c_void,
    pub(crate) num_send_ops: usize,
    pub(crate) num_recv_ops: usize,
    pub(crate) launch_id: i32,
    pub(crate) non_donatable_input_indices: *const i64,
    pub(crate) num_non_donatable_input_indices: usize,
    pub(crate) context: *mut PJRT_ExecuteContext,
    pub(crate) call_location: *const c_char,
    pub(crate) num_tasks: usize,
    pub(crate) task_ids: *mut i32,
    pub(crate) incarnation_ids: *mut i64,
    pub(crate) multi_slice_config: *mut PJRT_MultiSlice_Config,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_LoadedExecutable_Execute_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_LoadedExecutable,
    pub(crate) options: *mut PJRT_ExecuteOptions,
    pub(crate) argument_lists: *const *const *mut PJRT_Buffer,
    pub(crate) num_devices: usize,
    pub(crate) num_args: usize,
    pub(crate) output_lists: *const *mut *mut PJRT_Buffer,
    pub(crate) device_complete_events: *mut *mut PJRT_Event,
    pub(crate) execute_device: *mut PJRT_Device,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Buffer_Destroy_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) buffer: *mut PJRT_Buffer,
}

#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Buffer_ToHostBuffer_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) src: *mut PJRT_Buffer,
    pub(crate) host_layout: *mut PJRT_Buffer_MemoryLayout,
    pub(crate) dst: *mut c_void,
    pub(crate) dst_size: usize,
    pub(crate) event: *mut PJRT_Event,
}

pub(crate) type PjrtErrorDestroy = unsafe extern "C" fn(*mut PJRT_Error_Destroy_Args);
pub(crate) type PjrtErrorMessage = unsafe extern "C" fn(*mut PJRT_Error_Message_Args);
pub(crate) type PjrtEventDestroy =
    unsafe extern "C" fn(*mut PJRT_Event_Destroy_Args) -> *mut PJRT_Error;
pub(crate) type PjrtEventError =
    unsafe extern "C" fn(*mut PJRT_Event_Error_Args) -> *mut PJRT_Error;
pub(crate) type PjrtEventAwait =
    unsafe extern "C" fn(*mut PJRT_Event_Await_Args) -> *mut PJRT_Error;
pub(crate) type PjrtClientCreate =
    unsafe extern "C" fn(*mut PJRT_Client_Create_Args) -> *mut PJRT_Error;
pub(crate) type PjrtClientDestroy =
    unsafe extern "C" fn(*mut PJRT_Client_Destroy_Args) -> *mut PJRT_Error;
pub(crate) type PjrtClientAddressableDevices =
    unsafe extern "C" fn(*mut PJRT_Client_AddressableDevices_Args) -> *mut PJRT_Error;
pub(crate) type PjrtClientCompile =
    unsafe extern "C" fn(*mut PJRT_Client_Compile_Args) -> *mut PJRT_Error;
pub(crate) type PjrtClientBufferFromHostBuffer =
    unsafe extern "C" fn(*mut PJRT_Client_BufferFromHostBuffer_Args) -> *mut PJRT_Error;
pub(crate) type PjrtLoadedExecutableDestroy =
    unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Destroy_Args) -> *mut PJRT_Error;
pub(crate) type PjrtExecutableDestroy =
    unsafe extern "C" fn(*mut PJRT_Executable_Destroy_Args) -> *mut PJRT_Error;
pub(crate) type PjrtLoadedExecutableGetExecutable =
    unsafe extern "C" fn(*mut PJRT_LoadedExecutable_GetExecutable_Args) -> *mut PJRT_Error;
pub(crate) type PjrtLoadedExecutableExecute =
    unsafe extern "C" fn(*mut PJRT_LoadedExecutable_Execute_Args) -> *mut PJRT_Error;
pub(crate) type PjrtExecutableNumOutputs =
    unsafe extern "C" fn(*mut PJRT_Executable_NumOutputs_Args) -> *mut PJRT_Error;
pub(crate) type PjrtBufferDestroy =
    unsafe extern "C" fn(*mut PJRT_Buffer_Destroy_Args) -> *mut PJRT_Error;
pub(crate) type PjrtBufferToHostBuffer =
    unsafe extern "C" fn(*mut PJRT_Buffer_ToHostBuffer_Args) -> *mut PJRT_Error;

/// `PJRT_Device_MemoryStats_Args` of `pjrt_c_api.h`: allocator statistics of
/// one device. Only `bytes_in_use` is mandatory for a plugin; the others are
/// valid when their `*_is_set` flag is true.
#[repr(C)]
pub(crate) struct PJRT_Device_MemoryStats_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) bytes_in_use: i64,
    pub(crate) peak_bytes_in_use: i64,
    pub(crate) peak_bytes_in_use_is_set: bool,
    pub(crate) num_allocs: i64,
    pub(crate) num_allocs_is_set: bool,
    pub(crate) largest_alloc_size: i64,
    pub(crate) largest_alloc_size_is_set: bool,
    pub(crate) bytes_limit: i64,
    pub(crate) bytes_limit_is_set: bool,
    pub(crate) bytes_reserved: i64,
    pub(crate) bytes_reserved_is_set: bool,
    pub(crate) peak_bytes_reserved: i64,
    pub(crate) peak_bytes_reserved_is_set: bool,
    pub(crate) bytes_reservable_limit: i64,
    pub(crate) bytes_reservable_limit_is_set: bool,
    pub(crate) largest_free_block_bytes: i64,
    pub(crate) largest_free_block_bytes_is_set: bool,
    pub(crate) pool_bytes: i64,
    pub(crate) pool_bytes_is_set: bool,
    pub(crate) peak_pool_bytes: i64,
    pub(crate) peak_pool_bytes_is_set: bool,
}

pub(crate) type PjrtDeviceMemoryStats =
    unsafe extern "C" fn(*mut PJRT_Device_MemoryStats_Args) -> *mut PJRT_Error;

/// `PJRT_Executable_GetCompiledMemoryStats_Args` of `pjrt_c_api.h`: the
/// memory a compiled executable needs (mirrors `xla::CompiledMemoryStats`).
/// Fields after `host_temp_size_in_bytes` are filled by newer plugins only;
/// they stay zero otherwise.
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Executable_GetCompiledMemoryStats_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *mut PJRT_Executable,
    pub(crate) generated_code_size_in_bytes: i64,
    pub(crate) argument_size_in_bytes: i64,
    pub(crate) output_size_in_bytes: i64,
    pub(crate) alias_size_in_bytes: i64,
    pub(crate) temp_size_in_bytes: i64,
    pub(crate) host_generated_code_size_in_bytes: i64,
    pub(crate) host_argument_size_in_bytes: i64,
    pub(crate) host_output_size_in_bytes: i64,
    pub(crate) host_alias_size_in_bytes: i64,
    pub(crate) host_temp_size_in_bytes: i64,
    pub(crate) peak_memory_in_bytes: i64,
    pub(crate) total_size_in_bytes: i64,
    pub(crate) total_allocation_bytes: i64,
    pub(crate) indefinite_allocations: i64,
    pub(crate) peak_unpadded_heap_bytes: i64,
}

pub(crate) type PjrtExecutableGetCompiledMemoryStats =
    unsafe extern "C" fn(*mut PJRT_Executable_GetCompiledMemoryStats_Args) -> *mut PJRT_Error;

/// `PJRT_NamedValue` of `pjrt_c_api.h`: one client create option.
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_NamedValue {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) name: *const std::ffi::c_char,
    pub(crate) name_size: usize,
    /// 0 string, 1 int64, 2 int64 list, 3 float, 4 bool
    pub(crate) kind: i32,
    /// union of `const char*`, `int64_t`, `const int64_t*`, `float`, `bool`
    pub(crate) value: u64,
    pub(crate) value_size: usize,
}

/// Opaque `PJRT_SerializedExecutable`.
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_SerializedExecutable {
    _private: [u8; 0],
}

/// Opaque `PJRT_DeviceDescription`.
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_DeviceDescription {
    _private: [u8; 0],
}

/// `PJRT_Executable_Serialize_Args` of `pjrt_c_api.h`. `serialized_bytes`
/// lives as long as `serialized_executable`, which the caller frees with
/// `serialized_executable_deleter`.
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Executable_Serialize_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) executable: *const PJRT_Executable,
    pub(crate) serialized_bytes: *const c_char,
    pub(crate) serialized_bytes_size: usize,
    pub(crate) serialized_executable: *mut PJRT_SerializedExecutable,
    pub(crate) serialized_executable_deleter:
        Option<unsafe extern "C" fn(*mut PJRT_SerializedExecutable)>,
}

/// `PJRT_Executable_DeserializeAndLoad_Args` of `pjrt_c_api.h`; null
/// overrides keep the compile options stored in the executable.
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Executable_DeserializeAndLoad_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) client: *mut PJRT_Client,
    pub(crate) serialized_executable: *const c_char,
    pub(crate) serialized_executable_size: usize,
    pub(crate) loaded_executable: *mut PJRT_LoadedExecutable,
    pub(crate) overridden_serialized_compile_options: *const c_char,
    pub(crate) overridden_serialized_compile_options_size: usize,
    /// `PJRT_LoadOptions*`
    pub(crate) load_options: *mut c_void,
}

/// `PJRT_Device_GetDescription_Args` of `pjrt_c_api.h`.
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_Device_GetDescription_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device: *mut PJRT_Device,
    pub(crate) device_description: *mut PJRT_DeviceDescription,
}

/// `PJRT_DeviceDescription_Kind_Args` of `pjrt_c_api.h`: the device model,
/// e.g. "NVIDIA GeForce RTX 4090".
#[repr(C)]
#[allow(non_camel_case_types)]
pub(crate) struct PJRT_DeviceDescription_Kind_Args {
    pub(crate) struct_size: usize,
    pub(crate) extension_start: *mut PJRT_Extension_Base,
    pub(crate) device_description: *mut PJRT_DeviceDescription,
    pub(crate) device_kind: *const c_char,
    pub(crate) device_kind_size: usize,
}

pub(crate) type PjrtExecutableSerialize =
    unsafe extern "C" fn(*mut PJRT_Executable_Serialize_Args) -> *mut PJRT_Error;
pub(crate) type PjrtExecutableDeserializeAndLoad =
    unsafe extern "C" fn(*mut PJRT_Executable_DeserializeAndLoad_Args) -> *mut PJRT_Error;
pub(crate) type PjrtDeviceGetDescription =
    unsafe extern "C" fn(*mut PJRT_Device_GetDescription_Args) -> *mut PJRT_Error;
pub(crate) type PjrtDeviceDescriptionKind =
    unsafe extern "C" fn(*mut PJRT_DeviceDescription_Kind_Args) -> *mut PJRT_Error;

#[cfg(test)]
mod tests {
    use super::*;

    /// The declared table ends after `PJRT_Buffer_ToHostBuffer`, entry 71 of
    /// `pjrt_c_api.h` after the version block; the offset of
    /// `PJRT_Executable_GetCompiledMemoryStats` (entry 97) builds on that.
    #[test]
    fn declared_api_table_has_71_entries() {
        let header = 2 * size_of::<usize>() + size_of::<PJRT_Api_Version>();
        assert_eq!(
            size_of::<PJRT_Api>(),
            header + 71 * size_of::<*const c_void>()
        );
    }
}
