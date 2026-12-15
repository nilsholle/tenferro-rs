//! Persistent PJRT session (fastatomstruct patch on top of tenferro-xla 0.7.1).
//!
//! `run_many_with_inputs` creates a client and recompiles on every call, which
//! is fine for a smoke test and unusable for a hot loop. This module keeps the
//! client alive, compiles a module once into a [`PjrtProgram`], and lets
//! callers keep operands on the device as [`DeviceBuffer`]s between calls.
//!
//! Host data crosses this boundary as dense **row-major** slices: that is the
//! only host layout every PJRT client (CUDA included) accepts.

use std::ffi::{c_char, c_void};
use std::mem;
use std::ptr;
use std::slice;
use std::sync::Arc;

use crate::{Error, Result};

use super::plugin::PjrtPlugin;
use super::sys::*;

#[repr(C)]
struct PluginInitializeArgs {
    struct_size: usize,
    extension_start: *mut PJRT_Extension_Base,
}

type PluginInitializeFn = unsafe extern "C" fn(*mut PluginInitializeArgs) -> *mut PJRT_Error;

/// Element types that can cross the host/device boundary.
pub trait HostScalar: Copy + Default + 'static {
    #[doc(hidden)]
    const PJRT_TYPE: u32;
}

impl HostScalar for f32 {
    const PJRT_TYPE: u32 = PJRT_Buffer_Type::F32 as u32;
}
impl HostScalar for f64 {
    const PJRT_TYPE: u32 = PJRT_Buffer_Type::F64 as u32;
}
impl HostScalar for i32 {
    const PJRT_TYPE: u32 = PJRT_Buffer_Type::S32 as u32;
}
impl HostScalar for i64 {
    const PJRT_TYPE: u32 = PJRT_Buffer_Type::S64 as u32;
}

fn buffer_type(code: u32) -> PJRT_Buffer_Type {
    match code {
        4 => PJRT_Buffer_Type::S32,
        5 => PJRT_Buffer_Type::S64,
        11 => PJRT_Buffer_Type::F32,
        _ => PJRT_Buffer_Type::F64,
    }
}

struct Inner {
    client: *mut PJRT_Client,
    /// The addressable devices of the client.
    devices: Vec<*mut PJRT_Device>,
    // Declared last: the client must be destroyed before the library unloads.
    plugin: PjrtPlugin,
}

// SAFETY: PJRT clients, executables and buffers are documented as
// thread-compatible handles guarded by the plugin; we only ever hand out
// shared references and the plugin outlives every handle via `Arc<Inner>`.
unsafe impl Send for Inner {}
unsafe impl Sync for Inner {}

impl Inner {
    fn api(&self) -> &PJRT_Api {
        // SAFETY: the table is owned by the loaded plugin, which `self` keeps alive.
        unsafe { &*self.plugin.api() }
    }

    fn error_message(&self, error: *mut PJRT_Error) -> String {
        let api = self.api();
        let mut args = PJRT_Error_Message_Args {
            struct_size: mem::size_of::<PJRT_Error_Message_Args>(),
            extension_start: ptr::null_mut(),
            error,
            message: ptr::null(),
            message_size: 0,
        };
        unsafe { (api.pjrt_error_message)(&mut args) };
        let message = if args.message.is_null() {
            "unknown PJRT error".to_string()
        } else {
            let bytes =
                unsafe { slice::from_raw_parts(args.message.cast::<u8>(), args.message_size) };
            String::from_utf8_lossy(bytes).into_owned()
        };
        let mut destroy = PJRT_Error_Destroy_Args {
            struct_size: mem::size_of::<PJRT_Error_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            error,
        };
        unsafe { (api.pjrt_error_destroy)(&mut destroy) };
        message
    }

    fn check(&self, call: &'static str, error: *mut PJRT_Error) -> Result<()> {
        if error.is_null() {
            Ok(())
        } else {
            Err(Error::PjrtCall {
                call,
                message: self.error_message(error),
            })
        }
    }

    fn await_event(&self, call: &'static str, event: *mut PJRT_Event) -> Result<()> {
        if event.is_null() {
            return Ok(());
        }
        let api = self.api();
        let mut args = PJRT_Event_Await_Args {
            struct_size: mem::size_of::<PJRT_Event_Await_Args>(),
            extension_start: ptr::null_mut(),
            event,
        };
        let error = unsafe { (api.pjrt_event_await)(&mut args) };
        let mut destroy = PJRT_Event_Destroy_Args {
            struct_size: mem::size_of::<PJRT_Event_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            event,
        };
        let _ = unsafe { (api.pjrt_event_destroy)(&mut destroy) };
        self.check(call, error)
    }
}

impl Drop for Inner {
    fn drop(&mut self) {
        if self.client.is_null() {
            return;
        }
        let mut args = PJRT_Client_Destroy_Args {
            struct_size: mem::size_of::<PJRT_Client_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            client: self.client,
        };
        let _ = unsafe { (self.api().pjrt_client_destroy)(&mut args) };
    }
}

/// A PJRT client and one of its addressable devices (the first unless
/// chosen with [`PjrtSession::on_device`]). Sessions of one client on
/// different devices share the client, so several GPUs work side by side in
/// one process.
#[derive(Clone)]
pub struct PjrtSession {
    inner: Arc<Inner>,
    /// Index into the client's addressable devices.
    device: usize,
}

impl std::fmt::Debug for PjrtSession {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PjrtSession")
            .field("plugin", &self.inner.plugin.path())
            .finish_non_exhaustive()
    }
}

impl PjrtSession {
    /// Initialise the plugin and create a client on its first device.
    ///
    /// # Errors
    ///
    /// Returns `Error::PjrtCall` when the plugin rejects initialisation,
    /// client creation, or reports no addressable device.
    pub fn new(plugin: PjrtPlugin) -> Result<Self> {
        Self::new_on(plugin, None)
    }

    /// [`Self::new`] with a client restricted to the device ordinals
    /// `devices` (client option `visible_devices` of the GPU plugin); the
    /// session runs on the first of them. Clients of the same plugin on
    /// disjoint devices can coexist in one process, so several GPUs can work
    /// side by side, one session each.
    ///
    /// # Errors
    ///
    /// As [`Self::new`]; a plugin without the option (the CPU plugin)
    /// rejects it.
    pub fn new_on(plugin: PjrtPlugin, devices: Option<&[i64]>) -> Result<Self> {
        let api_ptr = plugin.api();
        if api_ptr.is_null() {
            return Err(Error::PjrtCall {
                call: "GetPjrtApi",
                message: "plugin returned null API table".to_string(),
            });
        }
        let mut inner = Inner {
            client: ptr::null_mut(),
            devices: Vec::new(),
            plugin,
        };
        let init = inner.api().pjrt_plugin_initialize;
        if !init.is_null() {
            // SAFETY: slot 6 of the PJRT API table is `PJRT_Plugin_Initialize`.
            let init: PluginInitializeFn = unsafe { mem::transmute(init) };
            let mut args = PluginInitializeArgs {
                struct_size: mem::size_of::<PluginInitializeArgs>(),
                extension_start: ptr::null_mut(),
            };
            let error = unsafe { init(&mut args) };
            inner.check("PJRT_Plugin_Initialize", error)?;
        }

        let options = super::ClientOptions::with_devices(devices)?;
        let mut args = PJRT_Client_Create_Args {
            struct_size: mem::size_of::<PJRT_Client_Create_Args>(),
            extension_start: ptr::null_mut(),
            create_options: options.as_ptr(),
            num_options: options.len(),
            kv_get_callback: ptr::null(),
            kv_get_user_arg: ptr::null_mut(),
            kv_put_callback: ptr::null(),
            kv_put_user_arg: ptr::null_mut(),
            client: ptr::null_mut(),
            kv_try_get_callback: ptr::null(),
            kv_try_get_user_arg: ptr::null_mut(),
        };
        let error = unsafe { (inner.api().pjrt_client_create)(&mut args) };
        inner.check("PJRT_Client_Create", error)?;
        if args.client.is_null() {
            return Err(Error::PjrtCall {
                call: "PJRT_Client_Create",
                message: "returned null client".to_string(),
            });
        }
        inner.client = args.client;

        let mut devices = PJRT_Client_AddressableDevices_Args {
            struct_size: mem::size_of::<PJRT_Client_AddressableDevices_Args>(),
            extension_start: ptr::null_mut(),
            client: inner.client,
            addressable_devices: ptr::null(),
            num_addressable_devices: 0,
        };
        let error = unsafe { (inner.api().pjrt_client_addressable_devices)(&mut devices) };
        inner.check("PJRT_Client_AddressableDevices", error)?;
        if devices.num_addressable_devices == 0 || devices.addressable_devices.is_null() {
            return Err(Error::PjrtCall {
                call: "PJRT_Client_AddressableDevices",
                message: "client has no addressable devices".to_string(),
            });
        }
        inner.devices = unsafe {
            slice::from_raw_parts(devices.addressable_devices, devices.num_addressable_devices)
        }
        .to_vec();
        Ok(Self {
            inner: Arc::new(inner),
            device: 0,
        })
    }

    /// Load a plugin from `path` and open a session on it.
    ///
    /// # Errors
    ///
    /// Propagates plugin-load and [`PjrtSession::new`] errors.
    pub fn open(path: impl Into<std::path::PathBuf>) -> Result<Self> {
        Self::new(PjrtPlugin::load_path(path)?)
    }

    /// Load a plugin from `path` and open a session on the device with
    /// ordinal `device` only (see [`Self::new_on`]).
    ///
    /// # Errors
    ///
    /// Propagates plugin-load and [`PjrtSession::new_on`] errors.
    pub fn open_on(path: impl Into<std::path::PathBuf>, device: usize) -> Result<Self> {
        Self::new_on(PjrtPlugin::load_path(path)?, Some(&[device as i64]))
    }

    /// Number of addressable devices of the client (GPUs of the CUDA plugin).
    pub fn device_count(&self) -> usize {
        self.inner.devices.len()
    }

    /// Index of this session's device among the client's addressable ones.
    pub fn device_index(&self) -> usize {
        self.device
    }

    /// The same client on its addressable device `index`: buffers are
    /// uploaded to it and programs compiled by the returned session run
    /// there. With more than one device, programs are compiled portable
    /// (`compile_portable_executable`), as an executable is otherwise bound to
    /// the first device.
    ///
    /// # Errors
    ///
    /// `Error::PjrtCall` if the client has no device `index`.
    pub fn on_device(&self, index: usize) -> Result<Self> {
        if index >= self.inner.devices.len() {
            return Err(Error::PjrtCall {
                call: "PJRT_Client_AddressableDevices",
                message: format!(
                    "device {index} requested, the client has {}",
                    self.inner.devices.len()
                ),
            });
        }
        Ok(Self {
            inner: Arc::clone(&self.inner),
            device: index,
        })
    }

    /// Register a foreign function (XLA FFI handler) under `name`, so that
    /// programs compiled afterwards can call it with
    /// `stablehlo.custom_call @name(...) {api_version = 4 : i32, ...}`.
    /// `platform`: the XLA platform the handler is for (`"CUDA"`, `"Host"`).
    /// `command_buffer_compatible`: the handler may run inside a command
    /// buffer (CUDA graph).
    ///
    /// # Safety
    ///
    /// `handler` has to be an `XLA_FFI_Handler` (`XLA_FFI_Error*
    /// (*)(XLA_FFI_CallFrame*)`) of a library that stays loaded as long as
    /// the plugin, built for the FFI ABI of this plugin.
    ///
    /// # Errors
    ///
    /// `Error::PjrtCall` if the plugin has no FFI extension or rejects the
    /// registration.
    pub unsafe fn register_ffi_handler(
        &self,
        name: &str,
        handler: *mut std::ffi::c_void,
        platform: &str,
        command_buffer_compatible: bool,
    ) -> Result<()> {
        let api = self.inner.api();
        let mut extension = api.extension_start;
        // SAFETY: the extension list is owned by the plugin; every entry
        // starts with a `PJRT_Extension_Base`.
        while !extension.is_null()
            && unsafe { (*extension).extension_type } != PJRT_EXTENSION_TYPE_FFI
        {
            extension = unsafe { (*extension).next };
        }
        let missing = || Error::PjrtCall {
            call: "PJRT_FFI_Register_Handler",
            message: "the plugin has no FFI extension".to_string(),
        };
        if extension.is_null() {
            return Err(missing());
        }
        // SAFETY: an extension of type FFI is a `PJRT_FFI_Extension`.
        let register = unsafe { (*extension.cast::<PJRT_FFI_Extension>()).register_handler }
            .ok_or_else(missing)?;
        let mut args = PJRT_FFI_Register_Handler_Args {
            struct_size: mem::size_of::<PJRT_FFI_Register_Handler_Args>(),
            target_name: name.as_ptr().cast(),
            target_name_size: name.len(),
            handler,
            platform_name: platform.as_ptr().cast(),
            platform_name_size: platform.len(),
            traits: u32::from(command_buffer_compatible),
        };
        // SAFETY: `args` matches the plugin's argument struct; the strings
        // are passed with their lengths.
        let error = unsafe { register(&mut args) };
        self.inner.check("PJRT_FFI_Register_Handler", error)
    }

    /// Peak number of bytes the device allocator has had in use since the
    /// client was created, if the plugin reports it (the CPU plugin does not).
    pub fn peak_device_bytes(&self) -> Option<u64> {
        let inner = &self.inner;
        // SAFETY: an all-zero bit pattern is valid for this plain C struct.
        let mut args: PJRT_Device_MemoryStats_Args = unsafe { std::mem::zeroed() };
        args.struct_size = std::mem::size_of::<PJRT_Device_MemoryStats_Args>();
        args.device = inner.devices[self.device];
        // SAFETY: `args` is a correctly sized argument block and the device
        // handle is owned by the live client.
        let error = unsafe { (inner.api().pjrt_device_memory_stats)(&mut args) };
        if inner.check("PJRT_Device_MemoryStats", error).is_err() {
            return None;
        }
        let bytes = if args.peak_bytes_in_use_is_set {
            args.peak_bytes_in_use
        } else {
            args.bytes_in_use
        };
        u64::try_from(bytes).ok()
    }

    /// Allocator statistics of the session's device, if the plugin reports
    /// them: what is in use now, the peak since the client was created, and
    /// the most the allocator may hold (the CUDA plugin reports the limit;
    /// the CPU plugin reports nothing).
    pub fn device_memory(&self) -> Option<DeviceMemory> {
        let inner = &self.inner;
        // SAFETY: an all-zero bit pattern is valid for this plain C struct.
        let mut args: PJRT_Device_MemoryStats_Args = unsafe { std::mem::zeroed() };
        args.struct_size = std::mem::size_of::<PJRT_Device_MemoryStats_Args>();
        args.device = inner.devices[self.device];
        // SAFETY: `args` is a correctly sized argument block and the device
        // handle is owned by the live client.
        let error = unsafe { (inner.api().pjrt_device_memory_stats)(&mut args) };
        if inner.check("PJRT_Device_MemoryStats", error).is_err() {
            return None;
        }
        let set = |value: i64, is_set: bool| is_set.then(|| u64::try_from(value).ok()).flatten();
        Some(DeviceMemory {
            bytes_in_use: u64::try_from(args.bytes_in_use).ok()?,
            peak_bytes_in_use: set(args.peak_bytes_in_use, args.peak_bytes_in_use_is_set),
            bytes_limit: set(args.bytes_limit, args.bytes_limit_is_set),
        })
    }

    /// Compile StableHLO MLIR text into a reusable program.
    ///
    /// # Errors
    ///
    /// Returns `Error::PjrtCall` with the compiler diagnostic on failure.
    pub fn compile(&self, mlir: &str) -> Result<PjrtProgram> {
        let inner = &self.inner;
        let mut code = mlir.as_bytes().to_vec();
        let format = b"mlir";
        let mut program = PJRT_Program {
            struct_size: mem::size_of::<PJRT_Program>(),
            extension_start: ptr::null_mut(),
            code: code.as_mut_ptr().cast::<c_char>(),
            code_size: code.len(),
            format: format.as_ptr().cast::<c_char>(),
            format_size: format.len(),
        };
        // xla.CompileOptionsProto { executable_build_options(3) {
        //   num_replicas(4) = 1, num_partitions(5) = 1 } }, and with several
        // devices compile_portable_executable(4) = true, so that `execute`
        // may pick the device
        let mut compile_options: Vec<u8> = vec![0x1a, 0x04, 0x20, 0x01, 0x28, 0x01];
        if inner.devices.len() > 1 {
            compile_options.extend_from_slice(&[0x20, 0x01]);
        }
        let mut args = PJRT_Client_Compile_Args {
            struct_size: mem::size_of::<PJRT_Client_Compile_Args>(),
            extension_start: ptr::null_mut(),
            client: inner.client,
            program: &mut program,
            compile_options: compile_options.as_ptr().cast::<c_char>(),
            compile_options_size: compile_options.len(),
            executable: ptr::null_mut(),
        };
        let error = unsafe { (inner.api().pjrt_client_compile)(&mut args) };
        inner.check("PJRT_Client_Compile", error)?;
        if args.executable.is_null() {
            return Err(Error::PjrtCall {
                call: "PJRT_Client_Compile",
                message: "returned null executable".to_string(),
            });
        }
        self.loaded(args.executable)
    }

    /// Load a program written by [`PjrtProgram::serialize`] without
    /// compiling it. The bytes must come from the same plugin build and the
    /// same device model; the plugin rejects or misbehaves on others, so
    /// key a cache by both (see [`Self::device_kind`]).
    ///
    /// # Errors
    ///
    /// Returns `Error::PjrtCall` when the plugin rejects the bytes.
    pub fn deserialize(&self, bytes: &[u8]) -> Result<PjrtProgram> {
        let inner = &self.inner;
        let mut args = PJRT_Executable_DeserializeAndLoad_Args {
            struct_size: mem::size_of::<PJRT_Executable_DeserializeAndLoad_Args>(),
            extension_start: ptr::null_mut(),
            client: inner.client,
            serialized_executable: bytes.as_ptr().cast::<c_char>(),
            serialized_executable_size: bytes.len(),
            loaded_executable: ptr::null_mut(),
            overridden_serialized_compile_options: ptr::null(),
            overridden_serialized_compile_options_size: 0,
            load_options: ptr::null_mut(),
        };
        // SAFETY: `args` is a correctly sized argument block; `bytes`
        // outlives the call.
        let error = unsafe { (inner.api().pjrt_executable_deserialize_and_load)(&mut args) };
        inner.check("PJRT_Executable_DeserializeAndLoad", error)?;
        if args.loaded_executable.is_null() {
            return Err(Error::PjrtCall {
                call: "PJRT_Executable_DeserializeAndLoad",
                message: "returned null executable".to_string(),
            });
        }
        self.loaded(args.loaded_executable)
    }

    /// The plugin library the session was opened from.
    pub fn plugin_path(&self) -> &std::path::Path {
        self.inner.plugin.path()
    }

    /// Number of devices of the client; with more than one, programs are
    /// compiled portable (any device may run them).
    pub fn num_devices(&self) -> usize {
        self.inner.devices.len()
    }

    /// The model of the session's device as the plugin names it (e.g.
    /// "NVIDIA GeForce RTX 4090"), or `None` if the plugin does not say.
    pub fn device_kind(&self) -> Option<String> {
        let inner = &self.inner;
        let mut desc = PJRT_Device_GetDescription_Args {
            struct_size: mem::size_of::<PJRT_Device_GetDescription_Args>(),
            extension_start: ptr::null_mut(),
            device: inner.devices[self.device],
            device_description: ptr::null_mut(),
        };
        // SAFETY: correctly sized argument block, device owned by the client.
        let error = unsafe { (inner.api().pjrt_device_get_description)(&mut desc) };
        if inner.check("PJRT_Device_GetDescription", error).is_err()
            || desc.device_description.is_null()
        {
            return None;
        }
        let mut kind = PJRT_DeviceDescription_Kind_Args {
            struct_size: mem::size_of::<PJRT_DeviceDescription_Kind_Args>(),
            extension_start: ptr::null_mut(),
            device_description: desc.device_description,
            device_kind: ptr::null(),
            device_kind_size: 0,
        };
        // SAFETY: as above; the description belongs to the device.
        let error = unsafe { (inner.api().pjrt_device_description_kind)(&mut kind) };
        if inner.check("PJRT_DeviceDescription_Kind", error).is_err() || kind.device_kind.is_null()
        {
            return None;
        }
        // SAFETY: the plugin returns `device_kind_size` valid bytes owned by
        // the description.
        let bytes =
            unsafe { slice::from_raw_parts(kind.device_kind.cast::<u8>(), kind.device_kind_size) };
        Some(String::from_utf8_lossy(bytes).into_owned())
    }

    /// Wrap a loaded executable of this session's client and read its
    /// output count.
    fn loaded(&self, ptr: *mut PJRT_LoadedExecutable) -> Result<PjrtProgram> {
        let inner = &self.inner;
        let mut program = PjrtProgram {
            inner: Arc::clone(inner),
            device: self.device,
            ptr,
            num_outputs: 0,
        };

        let mut get = PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: mem::size_of::<PJRT_LoadedExecutable_GetExecutable_Args>(),
            extension_start: ptr::null_mut(),
            loaded_executable: program.ptr,
            executable: ptr::null_mut(),
        };
        let error = unsafe { (inner.api().pjrt_loaded_executable_get_executable)(&mut get) };
        inner.check("PJRT_LoadedExecutable_GetExecutable", error)?;
        let mut count = PJRT_Executable_NumOutputs_Args {
            struct_size: mem::size_of::<PJRT_Executable_NumOutputs_Args>(),
            extension_start: ptr::null_mut(),
            executable: get.executable,
            num_outputs: 0,
        };
        let error = unsafe { (inner.api().pjrt_executable_num_outputs)(&mut count) };
        let mut destroy = PJRT_Executable_Destroy_Args {
            struct_size: mem::size_of::<PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: get.executable,
        };
        let _ = unsafe { (inner.api().pjrt_executable_destroy)(&mut destroy) };
        inner.check("PJRT_Executable_NumOutputs", error)?;
        program.num_outputs = count.num_outputs;
        Ok(program)
    }

    /// Copy a dense row-major host slice to the device.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidProgram` when `data.len()` does not match
    /// `shape`, or `Error::PjrtCall` for a plugin failure.
    pub fn upload<T: HostScalar>(&self, shape: &[usize], data: &[T]) -> Result<DeviceBuffer> {
        let count: usize = shape.iter().product();
        if count != data.len() {
            return Err(Error::InvalidProgram {
                message: format!(
                    "upload: shape {shape:?} needs {count} elements, got {}",
                    data.len()
                ),
            });
        }
        let inner = &self.inner;
        let dims: Vec<i64> = shape.iter().map(|&d| d as i64).collect();
        let mut args = PJRT_Client_BufferFromHostBuffer_Args {
            struct_size: mem::size_of::<PJRT_Client_BufferFromHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            client: inner.client,
            data: data.as_ptr().cast::<c_void>(),
            type_: buffer_type(T::PJRT_TYPE),
            dims: dims.as_ptr(),
            num_dims: dims.len(),
            byte_strides: ptr::null(),
            num_byte_strides: 0,
            host_buffer_semantics: PJRT_HostBufferSemantics::ImmutableOnlyDuringCall,
            device: inner.devices[self.device],
            memory: ptr::null_mut(),
            device_layout: ptr::null_mut(),
            done_with_host_buffer: ptr::null_mut(),
            buffer: ptr::null_mut(),
        };
        let error = unsafe { (inner.api().pjrt_client_buffer_from_host_buffer)(&mut args) };
        inner.check("PJRT_Client_BufferFromHostBuffer", error)?;
        inner.await_event(
            "PJRT_Client_BufferFromHostBuffer.done_with_host_buffer",
            args.done_with_host_buffer,
        )?;
        if args.buffer.is_null() {
            return Err(Error::PjrtCall {
                call: "PJRT_Client_BufferFromHostBuffer",
                message: "returned null buffer".to_string(),
            });
        }
        Ok(DeviceBuffer {
            inner: Arc::clone(inner),
            ptr: args.buffer,
        })
    }
}

/// Allocator statistics of one device ([`PjrtSession::device_memory`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceMemory {
    /// bytes allocated now
    pub bytes_in_use: u64,
    /// most bytes allocated at once since the client was created
    pub peak_bytes_in_use: Option<u64>,
    /// the most the allocator may hold
    pub bytes_limit: Option<u64>,
}

/// Device memory of one compiled program ([`PjrtProgram::compiled_memory`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompiledMemory {
    /// the arguments
    pub argument_bytes: u64,
    /// the outputs
    pub output_bytes: u64,
    /// the part of the outputs that reuses argument buffers
    pub alias_bytes: u64,
    /// temporaries live during the run
    pub temp_bytes: u64,
    /// the generated code
    pub generated_code_bytes: u64,
    /// XLA's peak of the run, if the plugin reports it
    pub peak_bytes: Option<u64>,
}

impl CompiledMemory {
    /// Bytes the program occupies while it runs, arguments included:
    /// XLA's peak if reported, else arguments, outputs not aliasing them,
    /// temporaries and code.
    pub fn total_bytes(&self) -> u64 {
        self.peak_bytes.unwrap_or(
            self.argument_bytes
                + self.output_bytes.saturating_sub(self.alias_bytes)
                + self.temp_bytes
                + self.generated_code_bytes,
        )
    }
}

/// A compiled, loaded executable.
pub struct PjrtProgram {
    inner: Arc<Inner>,
    /// The device of the session that compiled it, where it runs.
    device: usize,
    ptr: *mut PJRT_LoadedExecutable,
    num_outputs: usize,
}

// SAFETY: see `Inner`; execution takes `&self` and PJRT serialises internally.
unsafe impl Send for PjrtProgram {}
unsafe impl Sync for PjrtProgram {}

impl PjrtProgram {
    /// Number of results `execute` returns.
    pub fn num_outputs(&self) -> usize {
        self.num_outputs
    }

    /// Device memory the compiled program needs, as XLA's buffer assignment
    /// computed it: arguments, outputs, the part of the outputs aliasing
    /// arguments, temporaries and the generated code. `None` when the plugin
    /// does not offer `PJRT_Executable_GetCompiledMemoryStats`.
    ///
    /// # Errors
    ///
    /// Returns `Error::PjrtCall` when the plugin fails to report them.
    pub fn compiled_memory(&self) -> Result<Option<CompiledMemory>> {
        let inner = &self.inner;
        // SAFETY: the table belongs to the plugin `inner` keeps loaded.
        let Some(stats) = (unsafe { executable_get_compiled_memory_stats(inner.plugin.api()) })
        else {
            return Ok(None);
        };
        let mut get = PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: mem::size_of::<PJRT_LoadedExecutable_GetExecutable_Args>(),
            extension_start: ptr::null_mut(),
            loaded_executable: self.ptr,
            executable: ptr::null_mut(),
        };
        // SAFETY: correctly sized argument block, live loaded executable.
        let error = unsafe { (inner.api().pjrt_loaded_executable_get_executable)(&mut get) };
        inner.check("PJRT_LoadedExecutable_GetExecutable", error)?;
        // SAFETY: an all-zero bit pattern is valid for this plain C struct.
        let mut args: PJRT_Executable_GetCompiledMemoryStats_Args = unsafe { mem::zeroed() };
        args.struct_size = mem::size_of::<PJRT_Executable_GetCompiledMemoryStats_Args>();
        args.executable = get.executable;
        // SAFETY: as above; the executable handle is live until destroyed below.
        let error = unsafe { stats(&mut args) };
        let mut destroy = PJRT_Executable_Destroy_Args {
            struct_size: mem::size_of::<PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: get.executable,
        };
        // SAFETY: the executable from GetExecutable is owned by the caller.
        let _ = unsafe { (inner.api().pjrt_executable_destroy)(&mut destroy) };
        inner.check("PJRT_Executable_GetCompiledMemoryStats", error)?;
        let bytes = |v: i64| u64::try_from(v).unwrap_or(0);
        Ok(Some(CompiledMemory {
            argument_bytes: bytes(args.argument_size_in_bytes),
            output_bytes: bytes(args.output_size_in_bytes),
            alias_bytes: bytes(args.alias_size_in_bytes),
            temp_bytes: bytes(args.temp_size_in_bytes),
            generated_code_bytes: bytes(args.generated_code_size_in_bytes),
            peak_bytes: (args.peak_memory_in_bytes > 0).then(|| bytes(args.peak_memory_in_bytes)),
        }))
    }

    /// The compiled executable as bytes for [`PjrtSession::deserialize`],
    /// which loads it without compiling again.
    ///
    /// # Errors
    ///
    /// Returns `Error::PjrtCall` when the plugin cannot serialize it.
    pub fn serialize(&self) -> Result<Vec<u8>> {
        let inner = &self.inner;
        let mut get = PJRT_LoadedExecutable_GetExecutable_Args {
            struct_size: mem::size_of::<PJRT_LoadedExecutable_GetExecutable_Args>(),
            extension_start: ptr::null_mut(),
            loaded_executable: self.ptr,
            executable: ptr::null_mut(),
        };
        // SAFETY: correctly sized argument block, live loaded executable.
        let error = unsafe { (inner.api().pjrt_loaded_executable_get_executable)(&mut get) };
        inner.check("PJRT_LoadedExecutable_GetExecutable", error)?;
        let mut args = PJRT_Executable_Serialize_Args {
            struct_size: mem::size_of::<PJRT_Executable_Serialize_Args>(),
            extension_start: ptr::null_mut(),
            executable: get.executable,
            serialized_bytes: ptr::null(),
            serialized_bytes_size: 0,
            serialized_executable: ptr::null_mut(),
            serialized_executable_deleter: None,
        };
        // SAFETY: as above; the executable handle is live until destroyed below.
        let error = unsafe { (inner.api().pjrt_executable_serialize)(&mut args) };
        let bytes = if args.serialized_bytes.is_null() {
            Vec::new()
        } else {
            // SAFETY: the plugin returns `serialized_bytes_size` valid bytes,
            // alive until the deleter runs.
            unsafe {
                slice::from_raw_parts(
                    args.serialized_bytes.cast::<u8>(),
                    args.serialized_bytes_size,
                )
            }
            .to_vec()
        };
        if let (Some(deleter), false) = (
            args.serialized_executable_deleter,
            args.serialized_executable.is_null(),
        ) {
            // SAFETY: called once on the backing object, as the API requires.
            unsafe { deleter(args.serialized_executable) };
        }
        let mut destroy = PJRT_Executable_Destroy_Args {
            struct_size: mem::size_of::<PJRT_Executable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: get.executable,
        };
        // SAFETY: the executable from GetExecutable is owned by the caller.
        let _ = unsafe { (inner.api().pjrt_executable_destroy)(&mut destroy) };
        inner.check("PJRT_Executable_Serialize", error)?;
        if bytes.is_empty() {
            return Err(Error::PjrtCall {
                call: "PJRT_Executable_Serialize",
                message: "returned no bytes".to_string(),
            });
        }
        Ok(bytes)
    }

    /// Run the program on device buffers; results stay on the device.
    /// Returns when the device has finished.
    ///
    /// # Errors
    ///
    /// Returns `Error::PjrtCall` for arity/shape mismatches reported by the
    /// plugin or a failed execution.
    pub fn execute(&self, inputs: &[&DeviceBuffer]) -> Result<Vec<DeviceBuffer>> {
        self.execute_with(inputs, true)
    }

    /// [`Self::execute`] without waiting for the device: returns once the
    /// program is queued. The results become ready later; a download
    /// ([`DeviceBuffer::copy_into`], [`DeviceBuffer::to_vec`]) or a later
    /// program waits for them, and an error of the execution surfaces
    /// there. The device can then start the next program without a gap.
    /// The inputs may be dropped at once: the plugin keeps their memory
    /// until the program has used it.
    ///
    /// # Errors
    ///
    /// Returns `Error::PjrtCall` for arity/shape mismatches reported by the
    /// plugin when the program is queued.
    pub fn execute_async(&self, inputs: &[&DeviceBuffer]) -> Result<Vec<DeviceBuffer>> {
        self.execute_with(inputs, false)
    }

    fn execute_with(&self, inputs: &[&DeviceBuffer], wait: bool) -> Result<Vec<DeviceBuffer>> {
        let inner = &self.inner;
        let input_ptrs: Vec<*mut PJRT_Buffer> = inputs.iter().map(|b| b.ptr).collect();
        let argument_lists = [input_ptrs.as_ptr()];
        let mut output_ptrs = vec![ptr::null_mut(); self.num_outputs];
        let output_lists = [output_ptrs.as_mut_ptr()];
        let mut complete_events = [ptr::null_mut()];
        // Inputs are reused across calls (weights, topology): never donate.
        let non_donatable: Vec<i64> = (0..inputs.len() as i64).collect();
        let mut options = PJRT_ExecuteOptions {
            struct_size: mem::size_of::<PJRT_ExecuteOptions>(),
            extension_start: ptr::null_mut(),
            send_callbacks: ptr::null_mut(),
            recv_callbacks: ptr::null_mut(),
            num_send_ops: 0,
            num_recv_ops: 0,
            launch_id: 0,
            non_donatable_input_indices: non_donatable.as_ptr(),
            num_non_donatable_input_indices: non_donatable.len(),
            context: ptr::null_mut(),
            call_location: ptr::null(),
            num_tasks: 0,
            task_ids: ptr::null_mut(),
            incarnation_ids: ptr::null_mut(),
            multi_slice_config: ptr::null_mut(),
        };
        let mut args = PJRT_LoadedExecutable_Execute_Args {
            struct_size: mem::size_of::<PJRT_LoadedExecutable_Execute_Args>(),
            extension_start: ptr::null_mut(),
            executable: self.ptr,
            options: &mut options,
            argument_lists: argument_lists.as_ptr(),
            num_devices: 1,
            num_args: input_ptrs.len(),
            output_lists: output_lists.as_ptr(),
            device_complete_events: if wait {
                complete_events.as_mut_ptr()
            } else {
                ptr::null_mut()
            },
            execute_device: inner.devices[self.device],
        };
        let error = unsafe { (inner.api().pjrt_loaded_executable_execute)(&mut args) };
        inner.check("PJRT_LoadedExecutable_Execute", error)?;
        if wait {
            inner.await_event(
                "PJRT_LoadedExecutable_Execute.device_complete",
                complete_events[0],
            )?;
        }
        output_ptrs
            .into_iter()
            .enumerate()
            .map(|(index, ptr)| {
                if ptr.is_null() {
                    Err(Error::PjrtCall {
                        call: "PJRT_LoadedExecutable_Execute",
                        message: format!("output buffer {index} is null"),
                    })
                } else {
                    Ok(DeviceBuffer {
                        inner: Arc::clone(inner),
                        ptr,
                    })
                }
            })
            .collect()
    }
}

impl Drop for PjrtProgram {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let mut args = PJRT_LoadedExecutable_Destroy_Args {
            struct_size: mem::size_of::<PJRT_LoadedExecutable_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            executable: self.ptr,
        };
        let _ = unsafe { (self.inner.api().pjrt_loaded_executable_destroy)(&mut args) };
    }
}

/// A tensor living on the session's device.
pub struct DeviceBuffer {
    inner: Arc<Inner>,
    ptr: *mut PJRT_Buffer,
}

// SAFETY: see `Inner`.
unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    /// Copy the buffer back as a dense row-major vector.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidProgram` when the buffer's byte size is not a
    /// multiple of `size_of::<T>()`, or `Error::PjrtCall` for a plugin failure.
    pub fn to_vec<T: HostScalar>(&self) -> Result<Vec<T>> {
        let bytes = self.byte_len()?;
        if !bytes.is_multiple_of(mem::size_of::<T>()) {
            return Err(Error::InvalidProgram {
                message: format!(
                    "device buffer of {bytes} bytes is not a whole number of {}-byte elements",
                    mem::size_of::<T>()
                ),
            });
        }
        let mut output = vec![T::default(); bytes / mem::size_of::<T>()];
        self.copy_into(&mut output)?;
        Ok(output)
    }

    /// Size of the buffer on the host in bytes (dense, row-major).
    ///
    /// # Errors
    ///
    /// Returns `Error::PjrtCall` for a plugin failure.
    pub fn byte_len(&self) -> Result<usize> {
        let inner = &self.inner;
        let api = inner.api();
        // A call with a null destination only reports the required size.
        let mut query = PJRT_Buffer_ToHostBuffer_Args {
            struct_size: mem::size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            src: self.ptr,
            host_layout: ptr::null_mut(),
            dst: ptr::null_mut(),
            dst_size: 0,
            event: ptr::null_mut(),
        };
        let error = unsafe { (api.pjrt_buffer_to_host_buffer)(&mut query) };
        inner.check("PJRT_Buffer_ToHostBuffer(size)", error)?;
        inner.await_event("PJRT_Buffer_ToHostBuffer(size).event", query.event)?;
        Ok(query.dst_size)
    }

    /// Copy the buffer back (dense, row-major) into `output`, which must
    /// have exactly its size. Unlike [`Self::to_vec`] the caller keeps the
    /// destination: a buffer that is reused (its pages already mapped), or
    /// page-locked by the caller, is filled much faster than a new vector.
    ///
    /// # Errors
    ///
    /// Returns `Error::InvalidProgram` when `output` does not have the
    /// buffer's size, or `Error::PjrtCall` for a plugin failure.
    pub fn copy_into<T: HostScalar>(&self, output: &mut [T]) -> Result<()> {
        let bytes = self.byte_len()?;
        if bytes != mem::size_of_val(output) {
            return Err(Error::InvalidProgram {
                message: format!(
                    "device buffer of {bytes} bytes copied into {} bytes",
                    mem::size_of_val(output)
                ),
            });
        }
        let inner = &self.inner;
        let api = inner.api();
        let mut args = PJRT_Buffer_ToHostBuffer_Args {
            struct_size: mem::size_of::<PJRT_Buffer_ToHostBuffer_Args>(),
            extension_start: ptr::null_mut(),
            src: self.ptr,
            host_layout: ptr::null_mut(),
            dst: output.as_mut_ptr().cast::<c_void>(),
            dst_size: bytes,
            event: ptr::null_mut(),
        };
        let error = unsafe { (api.pjrt_buffer_to_host_buffer)(&mut args) };
        inner.check("PJRT_Buffer_ToHostBuffer", error)?;
        inner.await_event("PJRT_Buffer_ToHostBuffer.event", args.event)?;
        Ok(())
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if self.ptr.is_null() {
            return;
        }
        let mut args = PJRT_Buffer_Destroy_Args {
            struct_size: mem::size_of::<PJRT_Buffer_Destroy_Args>(),
            extension_start: ptr::null_mut(),
            buffer: self.ptr,
        };
        let _ = unsafe { (self.inner.api().pjrt_buffer_destroy)(&mut args) };
    }
}
