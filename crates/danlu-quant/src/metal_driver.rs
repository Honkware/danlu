use crate::checkpoint::QuantError;
use bytemuck::Pod;
use core::ffi::{CStr, c_char, c_void};
use memmap2::Mmap;
use std::collections::HashSet;
use std::ffi::CString;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

const MTL_RESOURCE_STORAGE_MODE_SHARED: usize = 0;
const MTL_COMMAND_BUFFER_STATUS_COMPLETED: usize = 4;
const MTL_DATA_TYPE_BOOL: usize = 53;
const MTL_DISPATCH_TYPE_CONCURRENT: usize = 1;
const MTL_BARRIER_SCOPE_BUFFERS: usize = 1;
const MTL_LANGUAGE_VERSION_4_0: usize = 4usize << 16;
const MTL_GPU_FAMILY_METAL4: isize = 5002;
const MTL_PIPELINE_OPTION_NONE: usize = 0;
const MTL_PIPELINE_OPTION_FAIL_ON_BINARY_ARCHIVE_MISS: usize = 1usize << 2;

type Id = *mut c_void;
type Sel = *mut c_void;

#[cfg(target_os = "macos")]
type FnObjcGetClass = unsafe extern "C" fn(*const c_char) -> Id;
#[cfg(target_os = "macos")]
type FnSelRegisterName = unsafe extern "C" fn(*const c_char) -> Sel;
type FnObjcAutoreleasePoolPush = unsafe extern "C" fn() -> Id;
type FnObjcAutoreleasePoolPop = unsafe extern "C" fn(Id);
type FnMtlCreateSystemDefaultDevice = unsafe extern "C" fn() -> Id;
type FnMtlCopyAllDevices = unsafe extern "C" fn() -> Id;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtlSize {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
}

impl MtlSize {
    pub const fn new(width: usize, height: usize, depth: usize) -> Self {
        Self {
            width,
            height,
            depth,
        }
    }

    pub const fn grid_1d(width: usize) -> Self {
        Self::new(width, 1, 1)
    }

    pub const fn grid_2d(width: usize, height: usize) -> Self {
        Self::new(width, height, 1)
    }

    pub const fn grid_3d(width: usize, height: usize, depth: usize) -> Self {
        Self::new(width, height, depth)
    }
}

struct RawMetalApi {
    _objc_lib: *mut c_void,
    _foundation_lib: *mut c_void,
    _metal_lib: *mut c_void,
    objc_msg_send: *const c_void,
    objc_autorelease_pool_push: FnObjcAutoreleasePoolPush,
    objc_autorelease_pool_pop: FnObjcAutoreleasePoolPop,
    mtl_create_system_default_device: Option<FnMtlCreateSystemDefaultDevice>,
    mtl_copy_all_devices: Option<FnMtlCopyAllDevices>,
    cls_ns_string: Id,
    cls_ns_url: Id,
    cls_ns_array: Id,
    cls_residency_set_desc: Id,
    cls_mtl_compile_options: Id,
    cls_mtl_function_constant_values: Id,
    cls_mtl_binary_archive_desc: Id,
    cls_mtl_compute_pipeline_desc: Id,
    sel_retain: Sel,
    sel_release: Sel,
    sel_alloc: Sel,
    sel_init: Sel,
    sel_responds_to_selector: Sel,
    sel_string_with_utf8: Sel,
    sel_utf8_string: Sel,
    sel_file_url_with_path: Sel,
    sel_array_with_object: Sel,
    sel_count: Sel,
    sel_object_at_index: Sel,
    sel_name: Sel,
    sel_registry_id: Sel,
    sel_has_unified_memory: Sel,
    sel_recommended_max_working_set_size: Sel,
    sel_max_buffer_length: Sel,
    sel_max_threadgroup_memory_length: Sel,
    sel_supports_family: Sel,
    sel_new_command_queue: Sel,
    sel_new_buffer_with_length_options: Sel,
    #[cfg(target_os = "macos")]
    sel_new_buffer_with_bytes_no_copy_length_options_deallocator: Sel,
    sel_contents: Sel,
    sel_new_library_with_source_options_error: Sel,
    sel_set_language_version: Sel,
    sel_set_constant_value_type_at_index: Sel,
    sel_new_function_with_name: Sel,
    sel_new_function_with_name_constant_values_error: Sel,
    sel_new_compute_pipeline_with_function_error: Sel,
    sel_new_compute_pipeline_with_descriptor_options_reflection_error: Sel,
    sel_set_compute_function: Sel,
    sel_set_binary_archives: Sel,
    sel_set_url: Sel,
    sel_new_binary_archive_with_descriptor_error: Sel,
    sel_add_compute_pipeline_functions_with_descriptor_error: Sel,
    sel_serialize_to_url_error: Sel,
    sel_max_total_threads_per_threadgroup: Sel,
    sel_thread_execution_width: Sel,
    sel_command_buffer: Sel,
    sel_command_buffer_with_unretained_references: Sel,
    sel_compute_command_encoder: Sel,
    sel_compute_command_encoder_with_dispatch_type: Sel,
    sel_blit_command_encoder: Sel,
    sel_fill_buffer_range_value: Sel,
    sel_set_initial_capacity: Sel,
    sel_new_residency_set_with_descriptor_error: Sel,
    sel_add_allocation: Sel,
    sel_request_residency: Sel,
    sel_end_residency: Sel,
    sel_commit: Sel,
    sel_wait_until_completed: Sel,
    sel_status: Sel,
    sel_error: Sel,
    sel_set_compute_pipeline_state: Sel,
    sel_set_buffer_offset_at_index: Sel,
    sel_set_bytes_length_at_index: Sel,
    sel_set_threadgroup_memory_length_at_index: Sel,
    sel_memory_barrier_with_scope: Sel,
    sel_dispatch_threadgroups_threads_per_threadgroup: Sel,
    sel_end_encoding: Sel,
    sel_localized_description: Sel,
}

// SAFETY: Metal Objective-C runtime symbols, class pointers, and selectors are
// process-global immutable entries resolved once in `OnceLock`.
unsafe impl Send for RawMetalApi {}
// SAFETY: Methods are stateless dynamic dispatch stubs to Apple system frameworks.
unsafe impl Sync for RawMetalApi {}

static METAL_API: OnceLock<Result<RawMetalApi, String>> = OnceLock::new();

#[cfg(target_os = "macos")]
unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Result<T, String> {
    // SAFETY: Caller guarantees `handle` is valid from `dlopen` and `name` is NUL-terminated.
    let ptr = unsafe { libc::dlsym(handle, name.as_ptr().cast()) };
    if ptr.is_null() {
        let label = CStr::from_bytes_with_nul(name)
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| String::from("unknown"));
        return Err(format!("missing symbol {label}"));
    }
    // SAFETY: `T` is a C function pointer matching the resolved ABI symbol.
    Ok(unsafe { std::mem::transmute_copy(&ptr) })
}

#[cfg(target_os = "macos")]
unsafe fn load_opt_sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    // SAFETY: Caller guarantees `handle` is valid and `name` is NUL-terminated.
    let ptr = unsafe { libc::dlsym(handle, name.as_ptr().cast()) };
    if ptr.is_null() {
        None
    } else {
        // SAFETY: `T` matches the optional symbol ABI when present.
        Some(unsafe { std::mem::transmute_copy(&ptr) })
    }
}

#[cfg(target_os = "macos")]
fn open_dylib(path: &[u8]) -> Option<*mut c_void> {
    // SAFETY: `path` is static NUL-terminated ASCII; flags match POSIX `dlopen`.
    let h = unsafe { libc::dlopen(path.as_ptr().cast(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
    if h.is_null() { None } else { Some(h) }
}

#[cfg(not(target_os = "macos"))]
fn init_raw_api() -> Result<RawMetalApi, String> {
    Err(String::from("Metal is only supported on macOS"))
}

#[cfg(target_os = "macos")]
fn init_raw_api() -> Result<RawMetalApi, String> {
    let objc_lib = open_dylib(b"/usr/lib/libobjc.A.dylib\0")
        .ok_or_else(|| String::from("libobjc.A.dylib not found"))?;
    let foundation_lib =
        open_dylib(b"/System/Library/Frameworks/Foundation.framework/Foundation\0")
            .ok_or_else(|| String::from("Foundation.framework not found"))?;
    let metal_lib = open_dylib(b"/System/Library/Frameworks/Metal.framework/Metal\0")
        .ok_or_else(|| String::from("Metal.framework not found"))?;

    // SAFETY: Symbols verified against Apple libobjc.A.dylib and Metal.framework ABIs.
    unsafe {
        let objc_get_class: FnObjcGetClass = load_sym(objc_lib, b"objc_getClass\0")?;
        let sel_reg: FnSelRegisterName = load_sym(objc_lib, b"sel_registerName\0")?;
        let objc_msg_send = libc::dlsym(objc_lib, c"objc_msgSend".as_ptr());
        if objc_msg_send.is_null() {
            return Err("missing symbol objc_msgSend".into());
        }
        let objc_autorelease_pool_push: FnObjcAutoreleasePoolPush =
            load_sym(objc_lib, b"objc_autoreleasePoolPush\0")?;
        let objc_autorelease_pool_pop: FnObjcAutoreleasePoolPop =
            load_sym(objc_lib, b"objc_autoreleasePoolPop\0")?;

        let mtl_create_system_default_device: Option<FnMtlCreateSystemDefaultDevice> =
            load_opt_sym(metal_lib, b"MTLCreateSystemDefaultDevice\0");
        let mtl_copy_all_devices: Option<FnMtlCopyAllDevices> =
            load_opt_sym(metal_lib, b"MTLCopyAllDevices\0");
        if mtl_create_system_default_device.is_none() && mtl_copy_all_devices.is_none() {
            return Err("Metal device enumeration functions unavailable".into());
        }

        let cls_ns_string = objc_get_class(c"NSString".as_ptr());
        if cls_ns_string.is_null() {
            return Err("Foundation NSString class unavailable".into());
        }
        let cls_ns_url = objc_get_class(c"NSURL".as_ptr());
        let cls_ns_array = objc_get_class(c"NSArray".as_ptr());
        let cls_residency_set_desc = objc_get_class(c"MTLResidencySetDescriptor".as_ptr());
        let cls_mtl_compile_options = objc_get_class(c"MTLCompileOptions".as_ptr());
        let cls_mtl_function_constant_values =
            objc_get_class(c"MTLFunctionConstantValues".as_ptr());
        let cls_mtl_binary_archive_desc = objc_get_class(c"MTLBinaryArchiveDescriptor".as_ptr());
        let cls_mtl_compute_pipeline_desc =
            objc_get_class(c"MTLComputePipelineDescriptor".as_ptr());

        let sel = |name: &[u8]| sel_reg(name.as_ptr().cast());

        Ok(RawMetalApi {
            _objc_lib: objc_lib,
            _foundation_lib: foundation_lib,
            _metal_lib: metal_lib,
            objc_msg_send: objc_msg_send.cast_const(),
            objc_autorelease_pool_push,
            objc_autorelease_pool_pop,
            mtl_create_system_default_device,
            mtl_copy_all_devices,
            cls_ns_string,
            cls_ns_url,
            cls_ns_array,
            cls_residency_set_desc,
            cls_mtl_compile_options,
            cls_mtl_function_constant_values,
            cls_mtl_binary_archive_desc,
            cls_mtl_compute_pipeline_desc,
            sel_retain: sel(b"retain\0"),
            sel_release: sel(b"release\0"),
            sel_alloc: sel(b"alloc\0"),
            sel_init: sel(b"init\0"),
            sel_responds_to_selector: sel(b"respondsToSelector:\0"),
            sel_string_with_utf8: sel(b"stringWithUTF8String:\0"),
            sel_utf8_string: sel(b"UTF8String\0"),
            sel_file_url_with_path: sel(b"fileURLWithPath:\0"),
            sel_array_with_object: sel(b"arrayWithObject:\0"),
            sel_count: sel(b"count\0"),
            sel_object_at_index: sel(b"objectAtIndex:\0"),
            sel_name: sel(b"name\0"),
            sel_registry_id: sel(b"registryID\0"),
            sel_has_unified_memory: sel(b"hasUnifiedMemory\0"),
            sel_recommended_max_working_set_size: sel(b"recommendedMaxWorkingSetSize\0"),
            sel_max_buffer_length: sel(b"maxBufferLength\0"),
            sel_max_threadgroup_memory_length: sel(b"maxThreadgroupMemoryLength\0"),
            sel_supports_family: sel(b"supportsFamily:\0"),
            sel_new_command_queue: sel(b"newCommandQueue\0"),
            sel_new_buffer_with_length_options: sel(b"newBufferWithLength:options:\0"),
            sel_new_buffer_with_bytes_no_copy_length_options_deallocator: sel(
                b"newBufferWithBytesNoCopy:length:options:deallocator:\0",
            ),
            sel_contents: sel(b"contents\0"),
            sel_new_library_with_source_options_error: sel(
                b"newLibraryWithSource:options:error:\0",
            ),
            sel_set_language_version: sel(b"setLanguageVersion:\0"),
            sel_set_constant_value_type_at_index: sel(b"setConstantValue:type:atIndex:\0"),
            sel_new_function_with_name: sel(b"newFunctionWithName:\0"),
            sel_new_function_with_name_constant_values_error: sel(
                b"newFunctionWithName:constantValues:error:\0",
            ),
            sel_new_compute_pipeline_with_function_error: sel(
                b"newComputePipelineStateWithFunction:error:\0",
            ),
            sel_new_compute_pipeline_with_descriptor_options_reflection_error: sel(
                b"newComputePipelineStateWithDescriptor:options:reflection:error:\0",
            ),
            sel_set_compute_function: sel(b"setComputeFunction:\0"),
            sel_set_binary_archives: sel(b"setBinaryArchives:\0"),
            sel_set_url: sel(b"setUrl:\0"),
            sel_new_binary_archive_with_descriptor_error: sel(
                b"newBinaryArchiveWithDescriptor:error:\0",
            ),
            sel_add_compute_pipeline_functions_with_descriptor_error: sel(
                b"addComputePipelineFunctionsWithDescriptor:error:\0",
            ),
            sel_serialize_to_url_error: sel(b"serializeToURL:error:\0"),
            sel_max_total_threads_per_threadgroup: sel(b"maxTotalThreadsPerThreadgroup\0"),
            sel_thread_execution_width: sel(b"threadExecutionWidth\0"),
            sel_command_buffer: sel(b"commandBuffer\0"),
            sel_command_buffer_with_unretained_references: sel(
                b"commandBufferWithUnretainedReferences\0",
            ),
            sel_compute_command_encoder: sel(b"computeCommandEncoder\0"),
            sel_compute_command_encoder_with_dispatch_type: sel(
                b"computeCommandEncoderWithDispatchType:\0",
            ),
            sel_blit_command_encoder: sel(b"blitCommandEncoder\0"),
            sel_fill_buffer_range_value: sel(b"fillBuffer:range:value:\0"),
            sel_set_initial_capacity: sel(b"setInitialCapacity:\0"),
            sel_new_residency_set_with_descriptor_error: sel(
                b"newResidencySetWithDescriptor:error:\0",
            ),
            sel_add_allocation: sel(b"addAllocation:\0"),
            sel_request_residency: sel(b"requestResidency\0"),
            sel_end_residency: sel(b"endResidency\0"),
            sel_commit: sel(b"commit\0"),
            sel_wait_until_completed: sel(b"waitUntilCompleted\0"),
            sel_status: sel(b"status\0"),
            sel_error: sel(b"error\0"),
            sel_set_compute_pipeline_state: sel(b"setComputePipelineState:\0"),
            sel_set_buffer_offset_at_index: sel(b"setBuffer:offset:atIndex:\0"),
            sel_set_bytes_length_at_index: sel(b"setBytes:length:atIndex:\0"),
            sel_set_threadgroup_memory_length_at_index: sel(
                b"setThreadgroupMemoryLength:atIndex:\0",
            ),
            sel_memory_barrier_with_scope: sel(b"memoryBarrierWithScope:\0"),
            sel_dispatch_threadgroups_threads_per_threadgroup: sel(
                b"dispatchThreadgroups:threadsPerThreadgroup:\0",
            ),
            sel_end_encoding: sel(b"endEncoding\0"),
            sel_localized_description: sel(b"localizedDescription\0"),
        })
    }
}

fn api() -> Result<&'static RawMetalApi, QuantError> {
    match METAL_API.get_or_init(init_raw_api) {
        Ok(a) => Ok(a),
        Err(msg) => Err(QuantError::CodecError(msg.clone())),
    }
}

struct AutoreleasePool {
    api: &'static RawMetalApi,
    token: Id,
}

impl AutoreleasePool {
    fn new(api: &'static RawMetalApi) -> Self {
        // SAFETY: `objc_autoreleasePoolPush` returns an opaque pool frame token.
        let token = unsafe { (api.objc_autorelease_pool_push)() };
        Self { api, token }
    }
}

impl Drop for AutoreleasePool {
    fn drop(&mut self) {
        // SAFETY: `token` matches the paired push frame on the current thread.
        unsafe { (self.api.objc_autorelease_pool_pop)(self.token) };
    }
}

#[inline]
unsafe fn msg_id(api: &RawMetalApi, obj: Id, sel: Sel) -> Id {
    let f: unsafe extern "C" fn(Id, Sel) -> Id =
        // SAFETY: `objc_msgSend` cast to exact fixed-arity ObjC ABI signature.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller guarantees valid receiver `obj` and selector `sel`.
    unsafe { f(obj, sel) }
}

#[inline]
unsafe fn msg_void(api: &RawMetalApi, obj: Id, sel: Sel) {
    let f: unsafe extern "C" fn(Id, Sel) =
        // SAFETY: `objc_msgSend` cast to exact fixed-arity ObjC ABI signature.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller guarantees valid receiver `obj` and selector `sel`.
    unsafe { f(obj, sel) }
}

#[inline]
unsafe fn msg_usize(api: &RawMetalApi, obj: Id, sel: Sel) -> usize {
    let f: unsafe extern "C" fn(Id, Sel) -> usize =
        // SAFETY: `objc_msgSend` cast to exact fixed-arity ObjC ABI signature.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller guarantees valid receiver `obj` and selector `sel`.
    unsafe { f(obj, sel) }
}

#[inline]
unsafe fn msg_u64(api: &RawMetalApi, obj: Id, sel: Sel) -> u64 {
    let f: unsafe extern "C" fn(Id, Sel) -> u64 =
        // SAFETY: `objc_msgSend` cast to exact fixed-arity ObjC ABI signature.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller guarantees valid receiver `obj` and selector `sel`.
    unsafe { f(obj, sel) }
}

#[inline]
unsafe fn responds_to_selector(api: &RawMetalApi, obj: Id, sel: Sel) -> bool {
    if obj.is_null() || sel.is_null() {
        return false;
    }
    let f: unsafe extern "C" fn(Id, Sel, Sel) -> u8 =
        // SAFETY: `objc_msgSend` cast to `-[NSObject respondsToSelector:]` ABI.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller guarantees valid receiver `obj` and registered `sel`.
    unsafe { f(obj, api.sel_responds_to_selector, sel) != 0 }
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NsRange {
    location: usize,
    length: usize,
}

unsafe fn nsstring_from_str(api: &RawMetalApi, s: &str) -> Result<Id, QuantError> {
    let cstr = CString::new(s).map_err(|_| {
        QuantError::CodecError("Metal source or symbol contains interior NUL byte".into())
    })?;
    let mk_ns_fn: unsafe extern "C" fn(Id, Sel, *const c_char) -> Id =
        // SAFETY: `objc_msgSend` cast to `+[NSString stringWithUTF8String:]` ABI.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: `AutoreleasePool` is active in caller; `cstr` is NUL-terminated UTF-8.
    let ns = unsafe { mk_ns_fn(api.cls_ns_string, api.sel_string_with_utf8, cstr.as_ptr()) };
    if ns.is_null() {
        return Err(QuantError::CodecError("failed to allocate NSString".into()));
    }
    Ok(ns)
}

unsafe fn str_from_nsstring(api: &RawMetalApi, ns: Id) -> String {
    if ns.is_null() {
        return String::new();
    }
    let utf8_fn: unsafe extern "C" fn(Id, Sel) -> *const c_char =
        // SAFETY: `objc_msgSend` cast to `-[NSString UTF8String]` ABI.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: `ns` is a valid NSString* within an active autorelease pool.
    let cptr = unsafe { utf8_fn(ns, api.sel_utf8_string) };
    if cptr.is_null() {
        return String::new();
    }
    // SAFETY: `UTF8String` returns a NUL-terminated C string valid for the autorelease pool scope.
    unsafe { CStr::from_ptr(cptr) }
        .to_string_lossy()
        .into_owned()
}

unsafe fn nserror_description(api: &RawMetalApi, err: Id) -> String {
    if err.is_null() {
        return String::from("unknown Metal error");
    }
    // SAFETY: `err` is an autoreleased NSError* pointer.
    let desc = unsafe { msg_id(api, err, api.sel_localized_description) };
    // SAFETY: `desc` is an autoreleased NSString* from `[NSError localizedDescription]`.
    let txt = unsafe { str_from_nsstring(api, desc) };
    if txt.is_empty() {
        String::from("unknown Metal error")
    } else {
        txt
    }
}

unsafe fn acquire_retained_device(api: &RawMetalApi, ordinal: usize) -> Result<Id, QuantError> {
    if let Some(copy_all) = api.mtl_copy_all_devices {
        // SAFETY: `MTLCopyAllDevices` returns a +1 retained `NSArray<MTLDevice>*`.
        let arr = unsafe { copy_all() };
        if !arr.is_null() {
            // SAFETY: `arr` is a valid NSArray*.
            let count = unsafe { msg_usize(api, arr, api.sel_count) };
            if ordinal < count {
                // SAFETY: `ordinal < count`, so objectAtIndex is in bounds.
                let obj_at_fn: unsafe extern "C" fn(Id, Sel, usize) -> Id =
                    // SAFETY: `objc_msgSend` cast to `-[NSArray objectAtIndex:]` ABI.
                    unsafe { std::mem::transmute(api.objc_msg_send) };
                // SAFETY: Bounds `ordinal < count` checked immediately above.
                let dev = unsafe { obj_at_fn(arr, api.sel_object_at_index, ordinal) };
                if !dev.is_null() {
                    // SAFETY: Retain selected device before releasing `arr`.
                    unsafe { msg_id(api, dev, api.sel_retain) };
                    // SAFETY: Release owned NSArray from `MTLCopyAllDevices`.
                    unsafe { msg_void(api, arr, api.sel_release) };
                    return Ok(dev);
                }
            }
            // SAFETY: Release owned NSArray before returning error.
            unsafe { msg_void(api, arr, api.sel_release) };
            return Err(QuantError::CodecError(format!(
                "Metal device ordinal {ordinal} out of range (count={count})"
            )));
        }
    }

    if ordinal == 0
        && let Some(create_def) = api.mtl_create_system_default_device
    {
        // SAFETY: `MTLCreateSystemDefaultDevice` returns a +1 retained MTLDevice*.
        let dev = unsafe { create_def() };
        if !dev.is_null() {
            return Ok(dev);
        }
    }

    Err(QuantError::CodecError(format!(
        "no Metal device available at ordinal {ordinal}"
    )))
}

#[derive(Clone, Debug)]
pub struct MetalDeviceInfo {
    pub ordinal: usize,
    pub registry_id: u64,
    pub name: String,
    pub has_unified_memory: bool,
    pub recommended_max_working_set_bytes: u64,
    pub max_buffer_length: u64,
    pub max_threadgroup_memory_bytes: u64,
    pub apple_gpu_family: u32,
    pub supports_simdgroup_matrix: bool,
    pub supports_nax_tensor_ops: bool,
}

unsafe fn supports_gpu_family(api: &RawMetalApi, dev: Id, family: isize) -> bool {
    let f: unsafe extern "C" fn(Id, Sel, isize) -> u8 =
        // SAFETY: `objc_msgSend` cast to `-[MTLDevice supportsFamily:]` (NSInteger -> BOOL).
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller holds an active `AutoreleasePool` and retained `dev`.
    unsafe { f(dev, api.sel_supports_family, family) != 0 }
}

unsafe fn query_device_info(
    api: &RawMetalApi,
    ordinal: usize,
    dev: Id,
) -> MetalDeviceInfo {
    // SAFETY: Caller holds an active `AutoreleasePool` and retained `dev`.
    let name_ns = unsafe { msg_id(api, dev, api.sel_name) };
    // SAFETY: `name_ns` is autoreleased `NSString*`.
    let name = unsafe { str_from_nsstring(api, name_ns) };
    // SAFETY: Scalar property getters on `id<MTLDevice>`.
    let registry_id = unsafe { msg_u64(api, dev, api.sel_registry_id) };
    // SAFETY: BOOL getter on `id<MTLDevice>`.
    let bool_fn: unsafe extern "C" fn(Id, Sel) -> u8 =
        // SAFETY: Apple ObjC BOOL is 1-byte unsigned/signed integer.
        unsafe { std::mem::transmute(api.objc_msg_send) };
    // SAFETY: Caller passes valid `MTLDevice` and `hasUnifiedMemory` selector.
    let has_unified_memory = unsafe { bool_fn(dev, api.sel_has_unified_memory) != 0 };
    // SAFETY: Scalar uint64 getters on `id<MTLDevice>`.
    let recommended_max_working_set_bytes =
        unsafe { msg_u64(api, dev, api.sel_recommended_max_working_set_size) };
    // SAFETY: Scalar uint64 getter on `id<MTLDevice>`.
    let max_buffer_length = unsafe { msg_u64(api, dev, api.sel_max_buffer_length) };
    // SAFETY: Scalar uint64 getter on `id<MTLDevice>`.
    let max_threadgroup_memory_bytes =
        unsafe { msg_u64(api, dev, api.sel_max_threadgroup_memory_length) };
    // MTLGPUFamilyApple7..10 = 1007..1010
    let mut apple_gpu_family = 0u32;
    for (enum_val, fam) in [(1010isize, 10u32), (1009, 9), (1008, 8), (1007, 7)] {
        // SAFETY: Valid retained `MTLDevice` and `NSInteger` GPU family enum.
        if unsafe { supports_gpu_family(api, dev, enum_val) } {
            apple_gpu_family = fam;
            break;
        }
    }
    let supports_simdgroup_matrix = apple_gpu_family >= 7;
    // SAFETY: `MTL_GPU_FAMILY_METAL4` (`5002`) + `1010` (`Apple10`) gates Metal 4 NAX TensorOps.
    let supports_metal4 = unsafe { supports_gpu_family(api, dev, MTL_GPU_FAMILY_METAL4) };
    let supports_nax_tensor_ops = apple_gpu_family >= 10 && supports_metal4;
    MetalDeviceInfo {
        ordinal,
        registry_id,
        name,
        has_unified_memory,
        recommended_max_working_set_bytes,
        max_buffer_length,
        max_threadgroup_memory_bytes,
        apple_gpu_family,
        supports_simdgroup_matrix,
        supports_nax_tensor_ops,
    }
}

const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;

struct RawQosApi {
    _lib: *mut c_void,
    pthread_self_fn: unsafe extern "C" fn() -> *mut c_void,
    pthread_get_qos: unsafe extern "C" fn(*mut c_void, *mut u32, *mut i32) -> i32,
    pthread_set_qos: unsafe extern "C" fn(u32, i32) -> i32,
}

// SAFETY: Resolved immutable dylib function pointers from `libSystem.B.dylib`.
unsafe impl Send for RawQosApi {}
// SAFETY: Stateless POSIX thread QoS queries and updates on current thread.
unsafe impl Sync for RawQosApi {}

#[cfg(target_os = "macos")]
static QOS_API: OnceLock<Option<RawQosApi>> = OnceLock::new();

#[cfg(target_os = "macos")]
fn qos_api() -> Option<&'static RawQosApi> {
    QOS_API
        .get_or_init(|| {
            let lib = open_dylib(b"/usr/lib/libSystem.B.dylib\0")?;
            // SAFETY: macOS `libSystem.B.dylib` exports POSIX pthread QoS symbols.
            unsafe {
                let pthread_self_fn = load_opt_sym(lib, b"pthread_self\0")?;
                let pthread_get_qos = load_opt_sym(lib, b"pthread_get_qos_class_np\0")?;
                let pthread_set_qos = load_opt_sym(lib, b"pthread_set_qos_class_self_np\0")?;
                Some(RawQosApi {
                    _lib: lib,
                    pthread_self_fn,
                    pthread_get_qos,
                    pthread_set_qos,
                })
            }
        })
        .as_ref()
}

#[cfg(not(target_os = "macos"))]
fn qos_api() -> Option<&'static RawQosApi> {
    None
}

pub fn current_thread_qos_class() -> Option<u32> {
    let api = qos_api()?;
    let mut cls = 0u32;
    let mut rel = 0i32;
    // SAFETY: `pthread_self()` returns valid handle for current thread; out ptrs are aligned.
    let rc = unsafe { (api.pthread_get_qos)((api.pthread_self_fn)(), &mut cls, &mut rel) };
    (rc == 0).then_some(cls)
}

/// Temporarily raises the calling thread's Darwin QoS class to `QOS_CLASS_USER_INTERACTIVE`
/// while encoding Metal work so macOS schedules encode loops onto performance cores.
/// Clean no-op on non-macOS systems.
pub struct MetalEncodeQosGuard {
    prev: Option<(u32, i32)>,
}

impl MetalEncodeQosGuard {
    pub fn enter_user_interactive() -> Self {
        let Some(api) = qos_api() else {
            return Self { prev: None };
        };
        let mut cls = 0u32;
        let mut rel = 0i32;
        // SAFETY: Query current thread QoS before overriding.
        let rc = unsafe { (api.pthread_get_qos)((api.pthread_self_fn)(), &mut cls, &mut rel) };
        if rc != 0 || cls == QOS_CLASS_USER_INTERACTIVE {
            return Self { prev: None };
        }
        // SAFETY: Valid Darwin QoS class constant with relative priority 0.
        let set_rc = unsafe { (api.pthread_set_qos)(QOS_CLASS_USER_INTERACTIVE, 0) };
        if set_rc == 0 {
            Self {
                prev: Some((cls, rel)),
            }
        } else {
            Self { prev: None }
        }
    }
}

impl Drop for MetalEncodeQosGuard {
    fn drop(&mut self) {
        if let (Some((cls, rel)), Some(api)) = (self.prev.take(), qos_api()) {
            // SAFETY: Restores previous valid `(cls, rel)` captured in `enter_user_interactive`.
            let _ = unsafe { (api.pthread_set_qos)(cls, rel) };
        }
    }
}

pub fn metal_device_count() -> usize {
    let Ok(a) = api() else {
        return 0;
    };
    let _pool = AutoreleasePool::new(a);
    if let Some(copy_all) = a.mtl_copy_all_devices {
        // SAFETY: Returns +1 retained NSArray of MTLDevice objects.
        let arr = unsafe { copy_all() };
        if !arr.is_null() {
            // SAFETY: Valid NSArray receiver.
            let count = unsafe { msg_usize(a, arr, a.sel_count) };
            // SAFETY: Release owned NSArray.
            unsafe { msg_void(a, arr, a.sel_release) };
            return count;
        }
    }
    if let Some(create_def) = a.mtl_create_system_default_device {
        // SAFETY: Returns +1 retained MTLDevice or null.
        let dev = unsafe { create_def() };
        if !dev.is_null() {
            // SAFETY: Release owned MTLDevice.
            unsafe { msg_void(a, dev, a.sel_release) };
            return 1;
        }
    }
    0
}

pub fn probe_metal_device(ordinal: usize) -> Option<MetalDeviceInfo> {
    let a = api().ok()?;
    let _pool = AutoreleasePool::new(a);
    // SAFETY: `_pool` is active and `a` holds initialized Metal runtime symbols.
    let dev = unsafe { acquire_retained_device(a, ordinal) }.ok()?;
    // SAFETY: `dev` is retained and `_pool` is active.
    let info = unsafe { query_device_info(a, ordinal, dev) };
    // SAFETY: Balance retain from `acquire_retained_device`.
    unsafe { msg_void(a, dev, a.sel_release) };
    Some(info)
}

pub struct MetalContext {
    api: &'static RawMetalApi,
    device: Id,
    queue: Id,
    pub info: MetalDeviceInfo,
}

// SAFETY: Apple `MTLDevice` and `MTLCommandQueue` are thread-safe per Metal specification.
unsafe impl Send for MetalContext {}
// SAFETY: Apple `MTLDevice` and `MTLCommandQueue` support concurrent buffer/command creation.
unsafe impl Sync for MetalContext {}

impl Drop for MetalContext {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.api);
        if !self.queue.is_null() {
            // SAFETY: `self.queue` is +1 owned from `newCommandQueue`.
            unsafe { msg_void(self.api, self.queue, self.api.sel_release) };
        }
        if !self.device.is_null() {
            // SAFETY: `self.device` is +1 owned from `acquire_retained_device`.
            unsafe { msg_void(self.api, self.device, self.api.sel_release) };
        }
    }
}

impl MetalContext {
    pub fn open(ordinal: usize) -> Result<Arc<Self>, QuantError> {
        let a = api()?;
        let _pool = AutoreleasePool::new(a);
        // SAFETY: `_pool` is active and returned device is +1 retained.
        let device = unsafe { acquire_retained_device(a, ordinal)? };
        // SAFETY: `newCommandQueue` returns +1 retained `id<MTLCommandQueue>`.
        let queue = unsafe { msg_id(a, device, a.sel_new_command_queue) };
        if queue.is_null() {
            // SAFETY: Balance retained `device` on error.
            unsafe { msg_void(a, device, a.sel_release) };
            return Err(QuantError::CodecError(
                "MTLDevice::newCommandQueue returned nil".into(),
            ));
        }
        // SAFETY: `device` is valid and `_pool` is active.
        let info = unsafe { query_device_info(a, ordinal, device) };
        Ok(Arc::new(Self {
            api: a,
            device,
            queue,
            info,
        }))
    }

    pub fn device_info(&self) -> &MetalDeviceInfo {
        &self.info
    }

    pub fn alloc(&self, bytes: usize) -> Result<MetalBuffer, QuantError> {
        if self.info.max_buffer_length > 0 && bytes as u64 > self.info.max_buffer_length {
            return Err(QuantError::CodecError(format!(
                "requested Metal buffer ({bytes} bytes) exceeds device maxBufferLength ({})",
                self.info.max_buffer_length
            )));
        }
        let alloc_bytes = bytes.max(16);
        let _pool = AutoreleasePool::new(self.api);
        let f: unsafe extern "C" fn(Id, Sel, usize, usize) -> Id =
            // SAFETY: `objc_msgSend` cast to `newBufferWithLength:options:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `self.device` is valid; `alloc_bytes >= 16` avoids Metal nil zero-size buffers.
        let handle = unsafe {
            f(
                self.device,
                self.api.sel_new_buffer_with_length_options,
                alloc_bytes,
                MTL_RESOURCE_STORAGE_MODE_SHARED,
            )
        };
        if handle.is_null() {
            return Err(QuantError::CodecError(format!(
                "Metal buffer allocation failed for {bytes} bytes"
            )));
        }
        // SAFETY: Shared MTLBuffer returns a persistent CPU-accessible base pointer.
        let contents_fn: unsafe extern "C" fn(Id, Sel) -> *mut c_void =
            // SAFETY: `objc_msgSend` cast to `-[MTLBuffer contents]` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `handle` is a valid shared MTLBuffer allocation.
        let contents = unsafe { contents_fn(handle, self.api.sel_contents) }.cast::<u8>();
        if contents.is_null() {
            // SAFETY: Release owned buffer before returning error.
            unsafe { msg_void(self.api, handle, self.api.sel_release) };
            return Err(QuantError::CodecError(
                "Metal shared buffer contents() returned null".into(),
            ));
        }
        Ok(MetalBuffer {
            backing: Arc::new(MetalBufferBacking {
                api: self.api,
                handle,
                alloc_bytes,
                contents,
                read_only: false,
                _host_pin: None,
            }),
            byte_offset: 0,
            bytes,
        })
    }

    /// Wraps a whole read-only memory-mapped checkpoint shard as a zero-copy `MTLBuffer`.
    /// Keeps the `Arc<Mmap>` alive until the `MTLBuffer` is released and issues an async
    /// `MADV_WILLNEED` hint so OS page-cache hits are immediate and cold reads stream smoothly.
    pub fn wrap_mmap_no_copy(&self, mmap: Arc<Mmap>) -> Result<MetalBuffer, QuantError> {
        #[cfg(not(target_os = "macos"))]
        {
            let _ = mmap;
            Err(QuantError::CodecError(
                "NoCopy mmap MetalBuffer is only supported on macOS".into(),
            ))
        }
        #[cfg(target_os = "macos")]
        {
            let bytes = mmap.len();
            if bytes == 0 {
                return Err(QuantError::CodecError(
                    "cannot wrap empty mmap as NoCopy MetalBuffer".into(),
                ));
            }
            // SAFETY: `sysconf(_SC_PAGESIZE)` returns the OS VM page size (16 KiB on Apple Silicon).
            let page_raw = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
            let page_size = usize::try_from(page_raw).unwrap_or(16_384).max(4096);
            let ptr_const = mmap.as_ptr();
            if !(ptr_const as usize).is_multiple_of(page_size) {
                return Err(QuantError::CodecError(format!(
                    "mmap pointer {:p} is not aligned to VM page size {page_size}",
                    ptr_const
                )));
            }
            let padded_len = bytes.checked_next_multiple_of(page_size).ok_or_else(|| {
                QuantError::OutOfBounds("NoCopy mmap length overflow".into())
            })?;
            if self.info.max_buffer_length > 0 && padded_len as u64 > self.info.max_buffer_length {
                return Err(QuantError::CodecError(format!(
                    "NoCopy mmap shard ({padded_len} bytes) exceeds device maxBufferLength ({})",
                    self.info.max_buffer_length
                )));
            }
            // SAFETY: Advisory hint on valid mapped region; kernel ignores if unsupported.
            unsafe {
                libc::madvise(ptr_const.cast_mut().cast(), bytes, libc::MADV_WILLNEED);
            }
            let _pool = AutoreleasePool::new(self.api);
            let f: unsafe extern "C" fn(Id, Sel, *mut c_void, usize, usize, Id) -> Id =
                // SAFETY: `objc_msgSend` cast to `newBufferWithBytesNoCopy:length:options:deallocator:`.
                unsafe { std::mem::transmute(self.api.objc_msg_send) };
            // SAFETY: `ptr_const` is page-aligned, `mmap` maps whole OS pages up to `padded_len`,
            // and `MetalBufferBacking::drop` releases `handle` before dropping `_host_pin: Arc<Mmap>`.
            let handle = unsafe {
                f(
                    self.device,
                    self.api
                        .sel_new_buffer_with_bytes_no_copy_length_options_deallocator,
                    ptr_const.cast_mut().cast(),
                    padded_len,
                    MTL_RESOURCE_STORAGE_MODE_SHARED,
                    ptr::null_mut(),
                )
            };
            if handle.is_null() {
                return Err(QuantError::CodecError(format!(
                    "Metal newBufferWithBytesNoCopy failed for {padded_len} bytes"
                )));
            }
            Ok(MetalBuffer {
                backing: Arc::new(MetalBufferBacking {
                    api: self.api,
                    handle,
                    alloc_bytes: padded_len,
                    contents: ptr_const.cast_mut(),
                    read_only: true,
                    _host_pin: Some(mmap),
                }),
                byte_offset: 0,
                bytes,
            })
        }
    }

    pub fn open_binary_archive(
        self: &Arc<Self>,
        cache_path: impl AsRef<Path>,
    ) -> Option<Arc<MetalBinaryArchive>> {
        MetalBinaryArchive::open_or_create(self, cache_path.as_ref())
    }

    pub fn alloc_zeroed(&self, bytes: usize) -> Result<MetalBuffer, QuantError> {
        let buf = self.alloc(bytes)?;
        buf.zero_fill();
        Ok(buf)
    }

    pub fn upload_bytes(&self, src: &[u8]) -> Result<MetalBuffer, QuantError> {
        let buf = self.alloc(src.len())?;
        if !src.is_empty() {
            buf.write_bytes(0, src)?;
        }
        Ok(buf)
    }

    pub fn upload_pod<T: Pod>(&self, src: &[T]) -> Result<MetalBuffer, QuantError> {
        self.upload_bytes(bytemuck::cast_slice(src))
    }

    pub fn compile_library(self: &Arc<Self>, source: &str) -> Result<Arc<MetalLibrary>, QuantError> {
        self.compile_library_with_options(source, false)
    }

    /// Compiles a Metal 4 (`languageVersion = 4.0`) library strictly on Apple10/M5+ NAX devices.
    /// Returns `Ok(None)` cleanly on M1-M4 (`apple_gpu_family < 10`) without compiling.
    pub fn compile_library_nax(
        self: &Arc<Self>,
        source: &str,
    ) -> Result<Option<Arc<MetalLibrary>>, QuantError> {
        if !self.info.supports_nax_tensor_ops || self.api.cls_mtl_compile_options.is_null() {
            return Ok(None);
        }
        Ok(Some(self.compile_library_with_options(source, true)?))
    }

    fn compile_library_with_options(
        self: &Arc<Self>,
        source: &str,
        metal4: bool,
    ) -> Result<Arc<MetalLibrary>, QuantError> {
        let _pool = AutoreleasePool::new(self.api);
        // SAFETY: `_pool` is active.
        let ns_src = unsafe { nsstring_from_str(self.api, source)? };
        let mut compile_opts: Id = ptr::null_mut();
        if metal4 && !self.api.cls_mtl_compile_options.is_null() {
            // SAFETY: `MTLCompileOptions alloc` + `init` yields +1 owned options object.
            let alloc = unsafe { msg_id(self.api, self.api.cls_mtl_compile_options, self.api.sel_alloc) };
            if !alloc.is_null() {
                // SAFETY: `alloc` is freshly allocated and uninitialized.
                let opts = unsafe { msg_id(self.api, alloc, self.api.sel_init) };
                if !opts.is_null() {
                    // SAFETY: `opts` is a valid `MTLCompileOptions`.
                    let supports_lv = unsafe {
                        responds_to_selector(self.api, opts, self.api.sel_set_language_version)
                    };
                    if supports_lv {
                        let set_lv: unsafe extern "C" fn(Id, Sel, usize) =
                            // SAFETY: `objc_msgSend` cast to `-[MTLCompileOptions setLanguageVersion:]`.
                            unsafe { std::mem::transmute(self.api.objc_msg_send) };
                        // SAFETY: Sets Metal 4.0 (`4 << 16`) for NAX `mpp::tensor_ops::matmul2d`.
                        unsafe { set_lv(opts, self.api.sel_set_language_version, MTL_LANGUAGE_VERSION_4_0) };
                    }
                    compile_opts = opts;
                }
            }
        }
        let mut err: Id = ptr::null_mut();
        let f: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
            // SAFETY: `objc_msgSend` cast to `newLibraryWithSource:options:error:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `self.device` is retained; `ns_src` is valid NSString*; `&mut err` is stack local.
        let lib = unsafe {
            f(
                self.device,
                self.api.sel_new_library_with_source_options_error,
                ns_src,
                compile_opts,
                &mut err,
            )
        };
        if !compile_opts.is_null() {
            // SAFETY: Balance +1 ownership from `MTLCompileOptions init`.
            unsafe { msg_void(self.api, compile_opts, self.api.sel_release) };
        }
        if lib.is_null() {
            // SAFETY: `err` is an autoreleased NSError* within `_pool`.
            let msg = unsafe { nserror_description(self.api, err) };
            return Err(QuantError::CodecError(format!(
                "Metal shader compile failed: {msg}"
            )));
        }
        Ok(Arc::new(MetalLibrary {
            ctx: Arc::clone(self),
            handle: lib,
        }))
    }

    pub fn command_buffer(&self) -> Result<MetalCommandBuffer, QuantError> {
        let _pool = AutoreleasePool::new(self.api);
        // SAFETY: `[queue commandBuffer]` returns an autoreleased `MTLCommandBuffer*`.
        let cmd = unsafe { msg_id(self.api, self.queue, self.api.sel_command_buffer) };
        if cmd.is_null() {
            return Err(QuantError::CodecError(
                "MTLCommandQueue::commandBuffer returned nil".into(),
            ));
        }
        // SAFETY: Retain command buffer so ownership outlives `_pool`.
        unsafe { msg_id(self.api, cmd, self.api.sel_retain) };
        Ok(MetalCommandBuffer {
            api: self.api,
            handle: cmd,
            committed: false,
        })
    }

    pub fn command_buffer_unretained(&self) -> Result<MetalCommandBuffer, QuantError> {
        let _pool = AutoreleasePool::new(self.api);
        // SAFETY: `self.queue` is a valid retained `id<MTLCommandQueue>`.
        let supported = unsafe {
            responds_to_selector(
                self.api,
                self.queue,
                self.api.sel_command_buffer_with_unretained_references,
            )
        };
        if !supported {
            return self.command_buffer();
        }
        // SAFETY: `[queue commandBufferWithUnretainedReferences]` returns an autoreleased `MTLCommandBuffer*`.
        let cmd = unsafe {
            msg_id(
                self.api,
                self.queue,
                self.api.sel_command_buffer_with_unretained_references,
            )
        };
        if cmd.is_null() {
            return Err(QuantError::CodecError(
                "MTLCommandQueue::commandBufferWithUnretainedReferences returned nil".into(),
            ));
        }
        // SAFETY: Retain command buffer so ownership outlives `_pool`.
        unsafe { msg_id(self.api, cmd, self.api.sel_retain) };
        Ok(MetalCommandBuffer {
            api: self.api,
            handle: cmd,
            committed: false,
        })
    }

    pub fn synchronize(&self) -> Result<(), QuantError> {
        let cmd = self.command_buffer()?;
        cmd.commit_and_wait()
    }
}

struct ResidencySetHandle {
    api: &'static RawMetalApi,
    handle: Id,
}

// SAFETY: Apple `MTLResidencySet` residency requests and release are thread-safe when
// `endResidency` and final `release` are serialized after the heartbeat thread joins.
unsafe impl Send for ResidencySetHandle {}
// SAFETY: Concurrent `requestResidency` calls on a committed `MTLResidencySet` are safe.
unsafe impl Sync for ResidencySetHandle {}

impl Drop for ResidencySetHandle {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.api);
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is +1 owned from `newResidencySetWithDescriptor:error:`.
            unsafe { msg_void(self.api, self.handle, self.api.sel_release) };
        }
    }
}

/// Pins a set of `MetalBuffer` allocations into an `MTLResidencySet` (macOS 15+) and
/// refreshes `requestResidency` every 20 seconds on a background heartbeat thread.
pub struct MetalResidencyGuard {
    set: Arc<ResidencySetHandle>,
    stop: Arc<AtomicBool>,
    wake: Arc<(Mutex<bool>, Condvar)>,
    worker: Option<std::thread::JoinHandle<()>>,
    _ctx: Arc<MetalContext>,
}

impl MetalResidencyGuard {
    pub fn acquire(ctx: &Arc<MetalContext>, buffers: &[&MetalBuffer]) -> Result<Option<Self>, QuantError> {
        let a = ctx.api;
        if buffers.is_empty() || a.cls_residency_set_desc.is_null() {
            return Ok(None);
        }
        let _pool = AutoreleasePool::new(a);
        // SAFETY: `ctx.device` is a valid retained `id<MTLDevice>`.
        let supported = unsafe {
            responds_to_selector(a, ctx.device, a.sel_new_residency_set_with_descriptor_error)
        };
        if !supported {
            return Ok(None);
        }

        // SAFETY: `MTLResidencySetDescriptor alloc` + `init` yields a +1 owned descriptor.
        let desc_alloc = unsafe { msg_id(a, a.cls_residency_set_desc, a.sel_alloc) };
        if desc_alloc.is_null() {
            return Err(QuantError::CodecError(
                "MTLResidencySetDescriptor::alloc returned nil".into(),
            ));
        }
        // SAFETY: `desc_alloc` is freshly allocated and uninitialized.
        let desc = unsafe { msg_id(a, desc_alloc, a.sel_init) };
        if desc.is_null() {
            return Err(QuantError::CodecError(
                "MTLResidencySetDescriptor::init returned nil".into(),
            ));
        }

        let set_cap_fn: unsafe extern "C" fn(Id, Sel, usize) =
            // SAFETY: `objc_msgSend` cast to `-[MTLResidencySetDescriptor setInitialCapacity:]` ABI.
            unsafe { std::mem::transmute(a.objc_msg_send) };
        // SAFETY: `desc` is a valid initialized `MTLResidencySetDescriptor`.
        unsafe { set_cap_fn(desc, a.sel_set_initial_capacity, buffers.len()) };

        let mut err: Id = ptr::null_mut();
        let new_set_fn: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
            // SAFETY: `objc_msgSend` cast to `-[MTLDevice newResidencySetWithDescriptor:error:]` ABI.
            unsafe { std::mem::transmute(a.objc_msg_send) };
        // SAFETY: `ctx.device` and `desc` are valid; `&mut err` is stack local.
        let set_raw = unsafe {
            new_set_fn(
                ctx.device,
                a.sel_new_residency_set_with_descriptor_error,
                desc,
                &mut err,
            )
        };
        // SAFETY: Balance +1 ownership of `desc` regardless of creation outcome.
        unsafe { msg_void(a, desc, a.sel_release) };
        if set_raw.is_null() {
            if err.is_null() || ctx.info.name.contains("Paravirtual") {
                return Ok(None);
            }
            // SAFETY: `err` is an autoreleased `NSError*` within `_pool`.
            let msg = unsafe { nserror_description(a, err) };
            return Err(QuantError::CodecError(format!(
                "MTLDevice::newResidencySetWithDescriptor:error: failed: {msg}"
            )));
        }

        let set = Arc::new(ResidencySetHandle {
            api: a,
            handle: set_raw,
        });

        let add_alloc_fn: unsafe extern "C" fn(Id, Sel, Id) =
            // SAFETY: `objc_msgSend` cast to `-[MTLResidencySet addAllocation:]` ABI.
            unsafe { std::mem::transmute(a.objc_msg_send) };
        let mut seen_handles: HashSet<usize> = HashSet::with_capacity(buffers.len());
        for buf in buffers {
            let h = buf.backing.handle;
            if seen_handles.insert(h as usize) {
                // SAFETY: `set.handle` is a valid `MTLResidencySet` and `h` is a valid `MTLBuffer`.
                unsafe { add_alloc_fn(set.handle, a.sel_add_allocation, h) };
            }
        }
        // SAFETY: Commit added allocations before requesting residency.
        unsafe { msg_void(a, set.handle, a.sel_commit) };

        // Submit a 1-byte non-mutating blit fill on a writable buffer to avoid Apple Forum #839089 residency leaks.
        if let Some(writable_buf) = buffers.iter().copied().find(|b| !b.is_read_only()) {
            let cmd = ctx.command_buffer()?;
            {
                let _blit_pool = AutoreleasePool::new(a);
                // SAFETY: `cmd.handle` is a valid uncommitted `MTLCommandBuffer*`.
                let enc = unsafe { msg_id(a, cmd.handle, a.sel_blit_command_encoder) };
                if enc.is_null() {
                    return Err(QuantError::CodecError(
                        "MTLCommandBuffer::blitCommandEncoder returned nil".into(),
                    ));
                }
                // SAFETY: `writable_buf` is writable `StorageModeShared` with `alloc_bytes >= 16`.
                let orig_b0 = unsafe { ptr::read(writable_buf.backing.contents) };
                let fill_fn: unsafe extern "C" fn(Id, Sel, Id, NsRange, u8) =
                    // SAFETY: `objc_msgSend` cast to `-[MTLBlitCommandEncoder fillBuffer:range:value:]` ABI.
                    unsafe { std::mem::transmute(a.objc_msg_send) };
                // SAFETY: `[0, 1)` is within `writable_buf.backing.alloc_bytes >= 16` and preserves byte 0.
                unsafe {
                    fill_fn(
                        enc,
                        a.sel_fill_buffer_range_value,
                        writable_buf.backing.handle,
                        NsRange {
                            location: 0,
                            length: 1,
                        },
                        orig_b0,
                    );
                    msg_void(a, enc, a.sel_end_encoding);
                }
            }
            cmd.commit_and_wait()?;
        }

        // SAFETY: `set.handle` is a committed `MTLResidencySet`.
        unsafe { msg_void(a, set.handle, a.sel_request_residency) };

        let stop = Arc::new(AtomicBool::new(false));
        let wake = Arc::new((Mutex::new(false), Condvar::new()));
        let set_bg = Arc::clone(&set);
        let stop_bg = Arc::clone(&stop);
        let wake_bg = Arc::clone(&wake);

        let worker = match std::thread::Builder::new()
            .name(String::from("danlu-metal-residency"))
            .spawn(move || {
                let interval = Duration::from_secs(20);
                loop {
                    let (lock, cvar) = &*wake_bg;
                    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if stop_bg.load(Ordering::Acquire) || *guard {
                        break;
                    }
                    let (guard, _) = cvar
                        .wait_timeout_while(guard, interval, |stopped| {
                            !*stopped && !stop_bg.load(Ordering::Acquire)
                        })
                        .unwrap_or_else(|e| e.into_inner());
                    if stop_bg.load(Ordering::Acquire) || *guard {
                        break;
                    }
                    drop(guard);
                    let _hb_pool = AutoreleasePool::new(set_bg.api);
                    // SAFETY: `set_bg.handle` remains valid until `Drop` joins this thread.
                    unsafe {
                        msg_void(
                            set_bg.api,
                            set_bg.handle,
                            set_bg.api.sel_request_residency,
                        )
                    };
                }
            }) {
            Ok(handle) => handle,
            Err(err) => {
                // SAFETY: Balance `requestResidency` before dropping `set` on spawn failure.
                unsafe { msg_void(a, set.handle, a.sel_end_residency) };
                return Err(QuantError::CodecError(format!(
                    "failed to spawn Metal residency heartbeat thread: {err}"
                )));
            }
        };

        Ok(Some(Self {
            set,
            stop,
            wake,
            worker: Some(worker),
            _ctx: Arc::clone(ctx),
        }))
    }
}

impl Drop for MetalResidencyGuard {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        {
            let mut stopped = self.wake.0.lock().unwrap_or_else(|e| e.into_inner());
            *stopped = true;
            self.wake.1.notify_all();
        }
        if let Some(handle) = self.worker.take()
            && handle.join().is_err()
        {
            // Thread panicked; proceed to end residency and release handle cleanly.
        }
        let _pool = AutoreleasePool::new(self.set.api);
        // SAFETY: Heartbeat thread has joined; `self.set.handle` is still +1 owned.
        unsafe { msg_void(self.set.api, self.set.handle, self.set.api.sel_end_residency) };
    }
}

struct MetalBufferBacking {
    api: &'static RawMetalApi,
    handle: Id,
    alloc_bytes: usize,
    contents: *mut u8,
    read_only: bool,
    // Dropped strictly after `handle` is released in `Drop::drop`.
    _host_pin: Option<Arc<Mmap>>,
}

// SAFETY: Apple `MTLBuffer` with StorageModeShared has stable GPU/CPU mapping when callers
// serialize CPU writes/reads against active GPU command buffers.
unsafe impl Send for MetalBufferBacking {}
// SAFETY: Shared references only read metadata or coordinate synchronized slice access.
unsafe impl Sync for MetalBufferBacking {}

impl Drop for MetalBufferBacking {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.api);
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is +1 owned; release before `_host_pin` drops.
            unsafe { msg_void(self.api, self.handle, self.api.sel_release) };
            self.handle = ptr::null_mut();
        }
    }
}

pub struct MetalBuffer {
    backing: Arc<MetalBufferBacking>,
    pub byte_offset: usize,
    pub bytes: usize,
}

impl MetalBuffer {
    pub fn raw_handle(&self) -> *mut c_void {
        self.backing.handle
    }

    pub fn is_read_only(&self) -> bool {
        self.backing.read_only
    }

    /// Returns a zero-copy sub-buffer view sharing the underlying `MTLBuffer` allocation.
    pub fn slice(&self, offset: usize, len: usize) -> Result<Self, QuantError> {
        let end = offset.checked_add(len).ok_or_else(|| {
            QuantError::OutOfBounds(format!(
                "MetalBuffer slice overflow: offset={offset}, len={len}"
            ))
        })?;
        if end > self.bytes {
            return Err(QuantError::OutOfBounds(format!(
                "MetalBuffer slice out of bounds: end={end} > bytes={}",
                self.bytes
            )));
        }
        let abs_offset = self.byte_offset.checked_add(offset).ok_or_else(|| {
            QuantError::OutOfBounds("MetalBuffer slice absolute offset overflow".into())
        })?;
        Ok(Self {
            backing: Arc::clone(&self.backing),
            byte_offset: abs_offset,
            bytes: len,
        })
    }

    pub fn zero_fill(&self) {
        if self.backing.read_only {
            return;
        }
        if self.byte_offset == 0 && self.bytes <= self.backing.alloc_bytes {
            // SAFETY: `self.backing.contents` spans `self.backing.alloc_bytes >= 16` writable bytes.
            unsafe { ptr::write_bytes(self.backing.contents, 0, self.backing.alloc_bytes) };
        } else if self.bytes > 0 {
            // SAFETY: `self.byte_offset + self.bytes <= self.backing.alloc_bytes` and writable.
            unsafe { ptr::write_bytes(self.backing.contents.add(self.byte_offset), 0, self.bytes) };
        }
    }

    pub fn fill_bytes(&self, offset: usize, len: usize, val: u8) -> Result<(), QuantError> {
        if self.backing.read_only {
            return Err(QuantError::CodecError(
                "cannot fill read-only NoCopy MetalBuffer".into(),
            ));
        }
        let end = offset.checked_add(len).ok_or_else(|| {
            QuantError::OutOfBounds(format!(
                "MetalBuffer fill overflow: offset={offset}, len={len}"
            ))
        })?;
        if end > self.bytes {
            return Err(QuantError::OutOfBounds(format!(
                "MetalBuffer fill out of bounds: end={end} > bytes={}",
                self.bytes
            )));
        }
        if len > 0 {
            // SAFETY: `self.byte_offset + end <= self.backing.alloc_bytes` and writable.
            unsafe {
                ptr::write_bytes(
                    self.backing.contents.add(self.byte_offset + offset),
                    val,
                    len,
                )
            };
        }
        Ok(())
    }

    pub fn write_bytes(&self, offset: usize, src: &[u8]) -> Result<(), QuantError> {
        if self.backing.read_only {
            return Err(QuantError::CodecError(
                "cannot write to read-only NoCopy MetalBuffer".into(),
            ));
        }
        let end = offset.checked_add(src.len()).ok_or_else(|| {
            QuantError::OutOfBounds(format!(
                "MetalBuffer write overflow: offset={offset}, len={}",
                src.len()
            ))
        })?;
        if end > self.bytes {
            return Err(QuantError::OutOfBounds(format!(
                "MetalBuffer write out of bounds: end={end} > bytes={}",
                self.bytes
            )));
        }
        if !src.is_empty() {
            // SAFETY: `self.byte_offset + end <= self.backing.alloc_bytes` and `src` does not alias.
            unsafe {
                ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    self.backing.contents.add(self.byte_offset + offset),
                    src.len(),
                )
            };
        }
        Ok(())
    }

    pub fn read_bytes(&self, offset: usize, dst: &mut [u8]) -> Result<(), QuantError> {
        let end = offset.checked_add(dst.len()).ok_or_else(|| {
            QuantError::OutOfBounds(format!(
                "MetalBuffer read overflow: offset={offset}, len={}",
                dst.len()
            ))
        })?;
        if end > self.bytes {
            return Err(QuantError::OutOfBounds(format!(
                "MetalBuffer read out of bounds: end={end} > bytes={}",
                self.bytes
            )));
        }
        if !dst.is_empty() {
            // SAFETY: `self.byte_offset + end <= self.backing.alloc_bytes` and `dst` does not alias.
            unsafe {
                ptr::copy_nonoverlapping(
                    self.backing.contents.add(self.byte_offset + offset),
                    dst.as_mut_ptr(),
                    dst.len(),
                )
            };
        }
        Ok(())
    }

    pub fn write_pod<T: Pod>(&self, offset_bytes: usize, src: &[T]) -> Result<(), QuantError> {
        self.write_bytes(offset_bytes, bytemuck::cast_slice(src))
    }

    pub fn read_pod<T: Pod>(&self, offset_bytes: usize, dst: &mut [T]) -> Result<(), QuantError> {
        self.read_bytes(offset_bytes, bytemuck::cast_slice_mut(dst))
    }

    pub fn copy_from(&self, src: &MetalBuffer) -> Result<(), QuantError> {
        if self.backing.read_only {
            return Err(QuantError::CodecError(
                "cannot copy_from into read-only NoCopy MetalBuffer".into(),
            ));
        }
        if self.bytes != src.bytes {
            return Err(QuantError::OutOfBounds(format!(
                "MetalBuffer copy_from size mismatch: dst={} != src={}",
                self.bytes, src.bytes
            )));
        }
        if self.bytes > 0 {
            // SAFETY: Both slices are within their respective `alloc_bytes`.
            let dst_ptr = unsafe { self.backing.contents.add(self.byte_offset) };
            // SAFETY: `src.byte_offset + src.bytes <= src.backing.alloc_bytes`.
            let src_ptr = unsafe { src.backing.contents.add(src.byte_offset) };
            if dst_ptr != src_ptr {
                // SAFETY: `ptr::copy` handles overlapping slices cleanly if they share a backing.
                unsafe { ptr::copy(src_ptr, dst_ptr, self.bytes) };
            }
        }
        Ok(())
    }
}

/// Persistent on-disk `MTLBinaryArchive` caching compiled AGX pipeline binaries.
pub struct MetalBinaryArchive {
    ctx: Arc<MetalContext>,
    handle: Id,
    cache_path: PathBuf,
    loaded_from_disk: bool,
    write_lock: Mutex<()>,
    dirty: AtomicBool,
    hits: AtomicUsize,
    misses: AtomicUsize,
}

// SAFETY: `MTLBinaryArchive` lookup is thread-safe and mutations/serialization are guarded by `write_lock`.
unsafe impl Send for MetalBinaryArchive {}
// SAFETY: `MTLBinaryArchive` lookup is thread-safe and mutations/serialization are guarded by `write_lock`.
unsafe impl Sync for MetalBinaryArchive {}

impl Drop for MetalBinaryArchive {
    fn drop(&mut self) {
        if let Err(err) = self.flush() {
            eprintln!(
                "danlu: warning: failed to flush Metal binary archive {}: {err}",
                self.cache_path.display()
            );
        }
        let _pool = AutoreleasePool::new(self.ctx.api);
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is +1 owned from `newBinaryArchiveWithDescriptor:error:`.
            unsafe { msg_void(self.ctx.api, self.handle, self.ctx.api.sel_release) };
            self.handle = ptr::null_mut();
        }
    }
}

impl MetalBinaryArchive {
    pub fn open_or_create(ctx: &Arc<MetalContext>, cache_path: &Path) -> Option<Arc<Self>> {
        let a = ctx.api;
        if a.cls_mtl_binary_archive_desc.is_null()
            || a.cls_mtl_compute_pipeline_desc.is_null()
            || a.cls_ns_url.is_null()
            || a.cls_ns_array.is_null()
        {
            return None;
        }
        // SAFETY: Check runtime selector support on `MTLDevice`.
        let supported = unsafe {
            responds_to_selector(
                a,
                ctx.device,
                a.sel_new_binary_archive_with_descriptor_error,
            ) && responds_to_selector(
                a,
                ctx.device,
                a.sel_new_compute_pipeline_with_descriptor_options_reflection_error,
            )
        };
        if !supported {
            return None;
        }

        let _pool = AutoreleasePool::new(a);
        let try_open = |existing: Option<&Path>| -> Option<Id> {
            // SAFETY: `MTLBinaryArchiveDescriptor alloc` + `init` returns +1 owned descriptor.
            let alloc = unsafe { msg_id(a, a.cls_mtl_binary_archive_desc, a.sel_alloc) };
            if alloc.is_null() {
                return None;
            }
            // SAFETY: `alloc` is freshly allocated.
            let desc = unsafe { msg_id(a, alloc, a.sel_init) };
            if desc.is_null() {
                return None;
            }
            if let Some(p) = existing
                && let Some(p_str) = p.to_str()
                && let Ok(ns_path) = unsafe { nsstring_from_str(a, p_str) }
            {
                let url_fn: unsafe extern "C" fn(Id, Sel, Id) -> Id =
                    // SAFETY: `objc_msgSend` cast to `+[NSURL fileURLWithPath:]`.
                    unsafe { std::mem::transmute(a.objc_msg_send) };
                // SAFETY: `cls_ns_url` and `ns_path` are valid within `_pool`.
                let ns_url = unsafe { url_fn(a.cls_ns_url, a.sel_file_url_with_path, ns_path) };
                if !ns_url.is_null() {
                    let set_url_fn: unsafe extern "C" fn(Id, Sel, Id) =
                        // SAFETY: `objc_msgSend` cast to `-[MTLBinaryArchiveDescriptor setUrl:]`.
                        unsafe { std::mem::transmute(a.objc_msg_send) };
                    // SAFETY: `desc` and `ns_url` are valid.
                    unsafe { set_url_fn(desc, a.sel_set_url, ns_url) };
                }
            }
            let mut err: Id = ptr::null_mut();
            let new_arch: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
                // SAFETY: `objc_msgSend` cast to `newBinaryArchiveWithDescriptor:error:`.
                unsafe { std::mem::transmute(a.objc_msg_send) };
            // SAFETY: `ctx.device` and `desc` are valid; `&mut err` is stack local.
            let arch = unsafe {
                new_arch(
                    ctx.device,
                    a.sel_new_binary_archive_with_descriptor_error,
                    desc,
                    &mut err,
                )
            };
            // SAFETY: Balance +1 ownership of `desc`.
            unsafe { msg_void(a, desc, a.sel_release) };
            if arch.is_null() { None } else { Some(arch) }
        };

        let (handle, loaded_from_disk) = if cache_path.is_file() {
            if let Some(h) = try_open(Some(cache_path)) {
                (h, true)
            } else {
                // Corrupted or OS-incompatible archive: recreate cleanly.
                if let Err(err) = std::fs::remove_file(cache_path) {
                    eprintln!(
                        "danlu: warning: failed to remove stale Metal binary archive {}: {err}",
                        cache_path.display()
                    );
                }
                (try_open(None)?, false)
            }
        } else {
            (try_open(None)?, false)
        };

        Some(Arc::new(Self {
            ctx: Arc::clone(ctx),
            handle,
            cache_path: cache_path.to_path_buf(),
            loaded_from_disk,
            write_lock: Mutex::new(()),
            dirty: AtomicBool::new(false),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
        }))
    }

    pub fn cache_hits(&self) -> usize {
        self.hits.load(Ordering::Relaxed)
    }

    pub fn cache_misses(&self) -> usize {
        self.misses.load(Ordering::Relaxed)
    }

    /// Atomically persists any newly cached pipelines to disk.
    pub fn flush(&self) -> Result<(), QuantError> {
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = self.write_lock.lock().map_err(|_| {
            QuantError::CodecError("MetalBinaryArchive lock poisoned".into())
        })?;
        if !self.dirty.load(Ordering::Acquire) {
            return Ok(());
        }
        if let Some(parent) = self.cache_path.parent()
            && std::fs::create_dir_all(parent).is_err()
        {
            return Ok(());
        }
        let pid = std::process::id();
        let tmp_path = self.cache_path.with_extension(format!("tmp.{pid}"));
        let Some(tmp_str) = tmp_path.to_str() else {
            return Ok(());
        };
        let a = self.ctx.api;
        let _pool = AutoreleasePool::new(a);
        // SAFETY: `_pool` is active.
        let Ok(ns_path) = (unsafe { nsstring_from_str(a, tmp_str) }) else {
            return Ok(());
        };
        let url_fn: unsafe extern "C" fn(Id, Sel, Id) -> Id =
            // SAFETY: `objc_msgSend` cast to `+[NSURL fileURLWithPath:]`.
            unsafe { std::mem::transmute(a.objc_msg_send) };
        // SAFETY: `cls_ns_url` and `ns_path` are valid within `_pool`.
        let ns_url = unsafe { url_fn(a.cls_ns_url, a.sel_file_url_with_path, ns_path) };
        if ns_url.is_null() {
            return Ok(());
        }
        let mut err: Id = ptr::null_mut();
        let ser_fn: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> u8 =
            // SAFETY: `objc_msgSend` cast to `-[MTLBinaryArchive serializeToURL:error:]`.
            unsafe { std::mem::transmute(a.objc_msg_send) };
        // SAFETY: `self.handle` and `ns_url` are valid; `&mut err` is stack local.
        let ok = unsafe { ser_fn(self.handle, a.sel_serialize_to_url_error, ns_url, &mut err) };
        if ok != 0 {
            if std::fs::rename(&tmp_path, &self.cache_path).is_ok() {
                self.dirty.store(false, Ordering::Release);
            } else if let Err(err) = std::fs::remove_file(&tmp_path) {
                eprintln!(
                    "danlu: warning: failed to remove temporary Metal archive {}: {err}",
                    tmp_path.display()
                );
            }
        } else if let Err(err) = std::fs::remove_file(&tmp_path) {
            eprintln!(
                "danlu: warning: failed to remove temporary Metal archive {}: {err}",
                tmp_path.display()
            );
        }
        Ok(())
    }
}

pub struct MetalLibrary {
    ctx: Arc<MetalContext>,
    handle: Id,
}

// SAFETY: `MTLLibrary` is immutable once compiled.
unsafe impl Send for MetalLibrary {}
// SAFETY: Concurrent pipeline lookup from compiled `MTLLibrary` is thread-safe.
unsafe impl Sync for MetalLibrary {}

impl Drop for MetalLibrary {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.ctx.api);
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is +1 owned from `newLibraryWithSource:options:error:`.
            unsafe { msg_void(self.ctx.api, self.handle, self.ctx.api.sel_release) };
        }
    }
}

impl MetalLibrary {
    pub fn pipeline(&self, kernel_name: &str) -> Result<MetalPipeline, QuantError> {
        self.pipeline_with_constants_cached(kernel_name, &[], None)
    }

    pub fn pipeline_cached(
        &self,
        kernel_name: &str,
        archive: Option<&MetalBinaryArchive>,
    ) -> Result<MetalPipeline, QuantError> {
        self.pipeline_with_constants_cached(kernel_name, &[], archive)
    }

    pub fn pipeline_with_constants(
        &self,
        kernel_name: &str,
        bool_constants: &[(usize, bool)],
    ) -> Result<MetalPipeline, QuantError> {
        self.pipeline_with_constants_cached(kernel_name, bool_constants, None)
    }

    pub fn pipeline_with_constants_cached(
        &self,
        kernel_name: &str,
        bool_constants: &[(usize, bool)],
        archive: Option<&MetalBinaryArchive>,
    ) -> Result<MetalPipeline, QuantError> {
        let a = self.ctx.api;
        let _pool = AutoreleasePool::new(a);
        // SAFETY: `_pool` is active.
        let ns_name = unsafe { nsstring_from_str(a, kernel_name)? };
        // SAFETY: `self.handle` is a valid MTLLibrary.
        let use_consts = !bool_constants.is_empty()
            && !a.cls_mtl_function_constant_values.is_null()
            && unsafe {
                responds_to_selector(
                    a,
                    self.handle,
                    a.sel_new_function_with_name_constant_values_error,
                )
            };

        let mut func_err: Id = ptr::null_mut();
        let func = if use_consts {
            // SAFETY: `MTLFunctionConstantValues alloc` + `init` returns +1 owned object.
            let c_alloc = unsafe { msg_id(a, a.cls_mtl_function_constant_values, a.sel_alloc) };
            if c_alloc.is_null() {
                return Err(QuantError::CodecError(
                    "MTLFunctionConstantValues::alloc returned nil".into(),
                ));
            }
            // SAFETY: `c_alloc` is freshly allocated and uninitialized.
            let c_vals = unsafe { msg_id(a, c_alloc, a.sel_init) };
            if c_vals.is_null() {
                return Err(QuantError::CodecError(
                    "MTLFunctionConstantValues::init returned nil".into(),
                ));
            }
            let set_const_fn: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
                // SAFETY: `objc_msgSend` cast to `-[MTLFunctionConstantValues setConstantValue:type:atIndex:]`.
                unsafe { std::mem::transmute(a.objc_msg_send) };
            for &(idx, val) in bool_constants {
                let b_val: u8 = u8::from(val);
                // SAFETY: `&b_val` points to valid `bool`/`u8` for `MTL_DATA_TYPE_BOOL` (`53`).
                unsafe {
                    set_const_fn(
                        c_vals,
                        a.sel_set_constant_value_type_at_index,
                        (&raw const b_val).cast(),
                        MTL_DATA_TYPE_BOOL,
                        idx,
                    );
                }
            }
            let new_fn_const: unsafe extern "C" fn(Id, Sel, Id, Id, *mut Id) -> Id =
                // SAFETY: `objc_msgSend` cast to `newFunctionWithName:constantValues:error:` ABI.
                unsafe { std::mem::transmute(a.objc_msg_send) };
            // SAFETY: `self.handle`, `ns_name`, `c_vals` are valid; `&mut func_err` is stack local.
            let f = unsafe {
                new_fn_const(
                    self.handle,
                    a.sel_new_function_with_name_constant_values_error,
                    ns_name,
                    c_vals,
                    &mut func_err,
                )
            };
            // SAFETY: Balance +1 ownership of `c_vals`.
            unsafe { msg_void(a, c_vals, a.sel_release) };
            f
        } else {
            // SAFETY: `[library newFunctionWithName:]` returns +1 retained `id<MTLFunction>`.
            let new_fn: unsafe extern "C" fn(Id, Sel, Id) -> Id =
                // SAFETY: `objc_msgSend` cast to `newFunctionWithName:` ABI.
                unsafe { std::mem::transmute(a.objc_msg_send) };
            // SAFETY: `self.handle` is a valid MTLLibrary and `ns_name` is an autoreleased NSString.
            unsafe { new_fn(self.handle, a.sel_new_function_with_name, ns_name) }
        };
        if func.is_null() {
            if !func_err.is_null() {
                // SAFETY: `func_err` is autoreleased within `_pool`.
                let msg = unsafe { nserror_description(a, func_err) };
                return Err(QuantError::CodecError(format!(
                    "Metal kernel '{kernel_name}' specialization failed: {msg}"
                )));
            }
            return Err(QuantError::CodecError(format!(
                "Metal kernel '{kernel_name}' not found in compiled library"
            )));
        }

        let mut err: Id = ptr::null_mut();
        let mut pso: Id = ptr::null_mut();
        if let Some(arch) = archive
            && !a.cls_mtl_compute_pipeline_desc.is_null()
            && !a.cls_ns_array.is_null()
        {
            // SAFETY: `MTLComputePipelineDescriptor alloc` + `init` returns +1 owned descriptor.
            let d_alloc = unsafe { msg_id(a, a.cls_mtl_compute_pipeline_desc, a.sel_alloc) };
            let desc = if d_alloc.is_null() {
                ptr::null_mut()
            } else {
                // SAFETY: `d_alloc` is freshly allocated.
                unsafe { msg_id(a, d_alloc, a.sel_init) }
            };
            if !desc.is_null() {
                let set_fn: unsafe extern "C" fn(Id, Sel, Id) =
                    // SAFETY: `objc_msgSend` cast to `-[MTLComputePipelineDescriptor setComputeFunction:]`.
                    unsafe { std::mem::transmute(a.objc_msg_send) };
                // SAFETY: `desc` and `func` are valid.
                unsafe { set_fn(desc, a.sel_set_compute_function, func) };

                let arr_fn: unsafe extern "C" fn(Id, Sel, Id) -> Id =
                    // SAFETY: `objc_msgSend` cast to `+[NSArray arrayWithObject:]`.
                    unsafe { std::mem::transmute(a.objc_msg_send) };
                // SAFETY: `cls_ns_array` and `arch.handle` are valid within `_pool`.
                let arch_arr = unsafe { arr_fn(a.cls_ns_array, a.sel_array_with_object, arch.handle) };
                if !arch_arr.is_null() {
                    let set_arch: unsafe extern "C" fn(Id, Sel, Id) =
                        // SAFETY: `objc_msgSend` cast to `-[MTLComputePipelineDescriptor setBinaryArchives:]`.
                        unsafe { std::mem::transmute(a.objc_msg_send) };
                    // SAFETY: `desc` and `arch_arr` are valid.
                    unsafe { set_arch(desc, a.sel_set_binary_archives, arch_arr) };
                }

                let new_pso_desc: unsafe extern "C" fn(Id, Sel, Id, usize, *mut Id, *mut Id) -> Id =
                    // SAFETY: `objc_msgSend` cast to `newComputePipelineStateWithDescriptor:options:reflection:error:`.
                    unsafe { std::mem::transmute(a.objc_msg_send) };

                let mut hit = false;
                if arch.loaded_from_disk {
                    let mut miss_err: Id = ptr::null_mut();
                    // SAFETY: Probes archive without compiling; returns nil on miss.
                    let cached = unsafe {
                        new_pso_desc(
                            self.ctx.device,
                            a.sel_new_compute_pipeline_with_descriptor_options_reflection_error,
                            desc,
                            MTL_PIPELINE_OPTION_FAIL_ON_BINARY_ARCHIVE_MISS,
                            ptr::null_mut(),
                            &mut miss_err,
                        )
                    };
                    if !cached.is_null() {
                        pso = cached;
                        hit = true;
                        arch.hits.fetch_add(1, Ordering::Relaxed);
                    }
                }
                if !hit {
                    arch.misses.fetch_add(1, Ordering::Relaxed);
                    // SAFETY: Compiles pipeline cleanly on archive miss.
                    pso = unsafe {
                        new_pso_desc(
                            self.ctx.device,
                            a.sel_new_compute_pipeline_with_descriptor_options_reflection_error,
                            desc,
                            MTL_PIPELINE_OPTION_NONE,
                            ptr::null_mut(),
                            &mut err,
                        )
                    };
                    if !pso.is_null() && let Ok(_guard) = arch.write_lock.lock() {
                        let mut add_err: Id = ptr::null_mut();
                        let add_fn: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> u8 =
                            // SAFETY: `objc_msgSend` cast to `addComputePipelineFunctionsWithDescriptor:error:`.
                            unsafe { std::mem::transmute(a.objc_msg_send) };
                        // SAFETY: `arch.handle` and `desc` are valid while holding `write_lock`.
                        let added = unsafe {
                            add_fn(
                                arch.handle,
                                a.sel_add_compute_pipeline_functions_with_descriptor_error,
                                desc,
                                &mut add_err,
                            )
                        };
                        if added != 0 {
                            arch.dirty.store(true, Ordering::Release);
                        }
                    }
                }
                // SAFETY: Balance +1 ownership of `desc`.
                unsafe { msg_void(a, desc, a.sel_release) };
            }
        }
        if pso.is_null() {
            let f: unsafe extern "C" fn(Id, Sel, Id, *mut Id) -> Id =
                // SAFETY: `objc_msgSend` cast to `newComputePipelineStateWithFunction:error:` ABI.
                unsafe { std::mem::transmute(a.objc_msg_send) };
            // SAFETY: `self.ctx.device` and `func` are valid; `&mut err` is stack local.
            pso = unsafe {
                f(
                    self.ctx.device,
                    a.sel_new_compute_pipeline_with_function_error,
                    func,
                    &mut err,
                )
            };
        }
        // SAFETY: Release temporary +1 `MTLFunction` reference regardless of PSO outcome.
        unsafe { msg_void(a, func, a.sel_release) };

        if pso.is_null() {
            // SAFETY: `err` is an autoreleased NSError* within `_pool`.
            let msg = unsafe { nserror_description(a, err) };
            return Err(QuantError::CodecError(format!(
                "Metal compute pipeline creation failed for '{kernel_name}': {msg}"
            )));
        }

        // SAFETY: Scalar property getters on valid +1 `MTLComputePipelineState`.
        let max_total_threads_per_threadgroup =
            unsafe { msg_usize(a, pso, a.sel_max_total_threads_per_threadgroup) };
        // SAFETY: Scalar property getter on valid +1 `MTLComputePipelineState`.
        let thread_execution_width = unsafe { msg_usize(a, pso, a.sel_thread_execution_width) };

        Ok(MetalPipeline {
            ctx: Arc::clone(&self.ctx),
            handle: pso,
            max_total_threads_per_threadgroup,
            thread_execution_width,
        })
    }
}

pub struct MetalPipeline {
    ctx: Arc<MetalContext>,
    handle: Id,
    pub max_total_threads_per_threadgroup: usize,
    pub thread_execution_width: usize,
}

// SAFETY: `MTLComputePipelineState` is immutable compiled ISA state.
unsafe impl Send for MetalPipeline {}
// SAFETY: Concurrent encoding using shared `MTLComputePipelineState` is thread-safe.
unsafe impl Sync for MetalPipeline {}

impl Drop for MetalPipeline {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.ctx.api);
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is +1 owned from `newComputePipelineStateWithFunction:error:`.
            unsafe { msg_void(self.ctx.api, self.handle, self.ctx.api.sel_release) };
        }
    }
}

pub struct MetalCommandBuffer {
    api: &'static RawMetalApi,
    handle: Id,
    committed: bool,
}

// SAFETY: Exclusive `&mut self` encoding and consuming `commit*` prevent concurrent mutation.
unsafe impl Send for MetalCommandBuffer {}

impl Drop for MetalCommandBuffer {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.api);
        if !self.handle.is_null() {
            // SAFETY: `self.handle` is +1 retained from `MetalContext::command_buffer`.
            unsafe { msg_void(self.api, self.handle, self.api.sel_release) };
        }
    }
}

pub struct MetalPendingCommandBuffer {
    api: &'static RawMetalApi,
    handle: Id,
    waited: bool,
}

// SAFETY: Exclusive ownership wait/drop on committed `MTLCommandBuffer*`.
unsafe impl Send for MetalPendingCommandBuffer {}

impl MetalPendingCommandBuffer {
    pub fn wait(mut self) -> Result<(), QuantError> {
        let _pool = AutoreleasePool::new(self.api);
        // SAFETY: `self.handle` is a committed `MTLCommandBuffer*`.
        unsafe { msg_void(self.api, self.handle, self.api.sel_wait_until_completed) };
        self.waited = true;
        // SAFETY: Scalar enum getter on completed command buffer.
        let status = unsafe { msg_usize(self.api, self.handle, self.api.sel_status) };
        if status != MTL_COMMAND_BUFFER_STATUS_COMPLETED {
            // SAFETY: Autoreleased `NSError*` valid inside `_pool`.
            let err = unsafe { msg_id(self.api, self.handle, self.api.sel_error) };
            // SAFETY: Reads error text within `_pool`.
            let msg = unsafe { nserror_description(self.api, err) };
            return Err(QuantError::CodecError(format!(
                "Metal command buffer failed (status={status}): {msg}"
            )));
        }
        Ok(())
    }
}

impl Drop for MetalPendingCommandBuffer {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.api);
        if !self.handle.is_null() {
            if !self.waited {
                // SAFETY: Ensure GPU work completes before releasing unretained command buffers.
                unsafe { msg_void(self.api, self.handle, self.api.sel_wait_until_completed) };
                self.waited = true;
            }
            // SAFETY: `self.handle` is +1 retained from `MetalContext::command_buffer*`.
            unsafe { msg_void(self.api, self.handle, self.api.sel_release) };
        }
    }
}

impl MetalCommandBuffer {
    pub fn compute_encoder(&mut self) -> Result<MetalComputeEncoder<'_>, QuantError> {
        if self.committed {
            return Err(QuantError::CodecError(
                "cannot encode after Metal command buffer commit".into(),
            ));
        }
        let api = self.api;
        let _pool = AutoreleasePool::new(api);
        // SAFETY: `[cmd computeCommandEncoder]` returns an autoreleased encoder.
        let enc = unsafe { msg_id(api, self.handle, api.sel_compute_command_encoder) };
        if enc.is_null() {
            return Err(QuantError::CodecError(
                "MTLCommandBuffer::computeCommandEncoder returned nil".into(),
            ));
        }
        // SAFETY: Retain encoder so lifetime outlives `_pool`.
        unsafe { msg_id(api, enc, api.sel_retain) };
        Ok(MetalComputeEncoder {
            _parent: self,
            api,
            handle: enc,
            ended: false,
        })
    }

    pub fn compute_encoder_concurrent(&mut self) -> Result<MetalComputeEncoder<'_>, QuantError> {
        if self.committed {
            return Err(QuantError::CodecError(
                "cannot encode after Metal command buffer commit".into(),
            ));
        }
        let api = self.api;
        // SAFETY: `self.handle` is a valid uncommitted `MTLCommandBuffer*`.
        let supported = unsafe {
            responds_to_selector(
                api,
                self.handle,
                api.sel_compute_command_encoder_with_dispatch_type,
            )
        };
        if !supported {
            return self.compute_encoder();
        }
        let _pool = AutoreleasePool::new(api);
        let enc_fn: unsafe extern "C" fn(Id, Sel, usize) -> Id =
            // SAFETY: `objc_msgSend` cast to `-[MTLCommandBuffer computeCommandEncoderWithDispatchType:]`.
            unsafe { std::mem::transmute(api.objc_msg_send) };
        // SAFETY: `MTL_DISPATCH_TYPE_CONCURRENT` (`1`) is a valid `MTLDispatchType`.
        let enc = unsafe {
            enc_fn(
                self.handle,
                api.sel_compute_command_encoder_with_dispatch_type,
                MTL_DISPATCH_TYPE_CONCURRENT,
            )
        };
        if enc.is_null() {
            return Err(QuantError::CodecError(
                "MTLCommandBuffer::computeCommandEncoderWithDispatchType: returned nil".into(),
            ));
        }
        // SAFETY: Retain encoder so lifetime outlives `_pool`.
        unsafe { msg_id(api, enc, api.sel_retain) };
        Ok(MetalComputeEncoder {
            _parent: self,
            api,
            handle: enc,
            ended: false,
        })
    }

    pub fn commit_async(mut self) -> Result<MetalPendingCommandBuffer, QuantError> {
        let _pool = AutoreleasePool::new(self.api);
        // SAFETY: `self.handle` is a valid uncommitted `MTLCommandBuffer*`.
        unsafe { msg_void(self.api, self.handle, self.api.sel_commit) };
        self.committed = true;
        let handle = self.handle;
        self.handle = ptr::null_mut();
        Ok(MetalPendingCommandBuffer {
            api: self.api,
            handle,
            waited: false,
        })
    }

    pub fn commit_and_wait(mut self) -> Result<(), QuantError> {
        let _pool = AutoreleasePool::new(self.api);
        // SAFETY: `self.handle` is a valid uncommitted `MTLCommandBuffer*`.
        unsafe { msg_void(self.api, self.handle, self.api.sel_commit) };
        self.committed = true;
        // SAFETY: Block until GPU completes execution of committed work.
        unsafe { msg_void(self.api, self.handle, self.api.sel_wait_until_completed) };
        // SAFETY: Scalar enum getter on completed command buffer.
        let status = unsafe { msg_usize(self.api, self.handle, self.api.sel_status) };
        if status != MTL_COMMAND_BUFFER_STATUS_COMPLETED {
            // SAFETY: Autoreleased `NSError*` valid inside `_pool`.
            let err = unsafe { msg_id(self.api, self.handle, self.api.sel_error) };
            // SAFETY: Reads error text within `_pool`.
            let msg = unsafe { nserror_description(self.api, err) };
            return Err(QuantError::CodecError(format!(
                "Metal command buffer failed (status={status}): {msg}"
            )));
        }
        Ok(())
    }
}

pub struct MetalComputeEncoder<'a> {
    _parent: &'a mut MetalCommandBuffer,
    api: &'static RawMetalApi,
    handle: Id,
    ended: bool,
}

impl Drop for MetalComputeEncoder<'_> {
    fn drop(&mut self) {
        let _pool = AutoreleasePool::new(self.api);
        if !self.handle.is_null() {
            if !self.ended {
                // SAFETY: Every `MTLComputeCommandEncoder` must end encoding before command buffer commit.
                unsafe { msg_void(self.api, self.handle, self.api.sel_end_encoding) };
                self.ended = true;
            }
            // SAFETY: Balance `retain` taken in `MetalCommandBuffer::compute_encoder`.
            unsafe { msg_void(self.api, self.handle, self.api.sel_release) };
        }
    }
}

impl MetalComputeEncoder<'_> {
    pub fn set_pipeline(&mut self, pipeline: &MetalPipeline) {
        let f: unsafe extern "C" fn(Id, Sel, Id) =
            // SAFETY: `objc_msgSend` cast to `setComputePipelineState:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `self.handle` is an active compute encoder and `pipeline.handle` is a valid PSO.
        unsafe { f(self.handle, self.api.sel_set_compute_pipeline_state, pipeline.handle) };
    }

    pub fn set_buffer(&mut self, index: usize, buf: &MetalBuffer, offset: usize) {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            // SAFETY: `objc_msgSend` cast to `setBuffer:offset:atIndex:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        let total_offset = buf.byte_offset.saturating_add(offset);
        // SAFETY: `buf.backing.handle` is a retained `MTLBuffer*` bound at `index` with byte offset `total_offset`.
        unsafe {
            f(
                self.handle,
                self.api.sel_set_buffer_offset_at_index,
                buf.backing.handle,
                total_offset,
                index,
            )
        };
    }

    pub fn set_null_buffer(&mut self, index: usize) {
        let f: unsafe extern "C" fn(Id, Sel, Id, usize, usize) =
            // SAFETY: `objc_msgSend` cast to `setBuffer:offset:atIndex:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: Binding `nil` at `index` is valid for optional shader buffers in Metal.
        unsafe {
            f(
                self.handle,
                self.api.sel_set_buffer_offset_at_index,
                ptr::null_mut(),
                0,
                index,
            )
        };
    }

    pub fn set_bytes<T: Pod>(&mut self, index: usize, value: &T) {
        let bytes = bytemuck::bytes_of(value);
        let f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) =
            // SAFETY: `objc_msgSend` cast to `setBytes:length:atIndex:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `setBytes` synchronously copies `bytes.len()` bytes (`<= 4 KB` Metal limit).
        unsafe {
            f(
                self.handle,
                self.api.sel_set_bytes_length_at_index,
                bytes.as_ptr().cast(),
                bytes.len(),
                index,
            )
        };
    }

    pub fn set_threadgroup_memory(&mut self, index: usize, length_bytes: usize) {
        let f: unsafe extern "C" fn(Id, Sel, usize, usize) =
            // SAFETY: `objc_msgSend` cast to `setThreadgroupMemoryLength:atIndex:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: Assigns dynamic threadgroup shared memory byte size for `threadgroup` arg `index`.
        unsafe {
            f(
                self.handle,
                self.api.sel_set_threadgroup_memory_length_at_index,
                length_bytes,
                index,
            )
        };
    }

    pub fn memory_barrier_buffers(&mut self) {
        // SAFETY: `self.handle` is an active compute encoder.
        let supported = unsafe {
            responds_to_selector(self.api, self.handle, self.api.sel_memory_barrier_with_scope)
        };
        if !supported {
            return;
        }
        let f: unsafe extern "C" fn(Id, Sel, usize) =
            // SAFETY: `objc_msgSend` cast to `-[MTLComputeCommandEncoder memoryBarrierWithScope:]`.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: `MTL_BARRIER_SCOPE_BUFFERS` (`1`) orders prior buffer writes before subsequent reads.
        unsafe { f(self.handle, self.api.sel_memory_barrier_with_scope, MTL_BARRIER_SCOPE_BUFFERS) };
    }

    pub fn dispatch_threadgroups(&mut self, grid: MtlSize, threads_per_group: MtlSize) {
        let f: unsafe extern "C" fn(Id, Sel, MtlSize, MtlSize) =
            // SAFETY: `objc_msgSend` cast to `dispatchThreadgroups:threadsPerThreadgroup:` ABI.
            unsafe { std::mem::transmute(self.api.objc_msg_send) };
        // SAFETY: Active compute encoder dispatches threadgroups cleanly via `MtlSize`.
        unsafe {
            f(
                self.handle,
                self.api.sel_dispatch_threadgroups_threads_per_threadgroup,
                grid,
                threads_per_group,
            )
        };
    }

    pub fn end(mut self) {
        if !self.ended {
            // SAFETY: Active compute encoder ends encoding once.
            unsafe { msg_void(self.api, self.handle, self.api.sel_end_encoding) };
            self.ended = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metal_no_copy_mmap_slice_and_binary_archive_roundtrip() {
        let Ok(ctx) = MetalContext::open(0) else {
            return;
        };
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("danlu_metal_driver_test_{unique}"));
        std::fs::create_dir_all(&dir).unwrap();

        // 1. Whole-shard NoCopy mmap + non-zero offset slice + residency deduplication + read-only guard.
        let shard_path = dir.join("shard.bin");
        let mut raw = vec![0u8; 4096];
        let payload: [u32; 8] = [10, 20, 30, 40, 50, 60, 70, 80];
        let slice_offset = 64usize;
        raw[slice_offset..slice_offset + 32].copy_from_slice(bytemuck::cast_slice(&payload));
        std::fs::write(&shard_path, &raw).unwrap();
        let file = std::fs::File::open(&shard_path).unwrap();
        // SAFETY: Test file is immutable for the lifetime of the mapping.
        let mmap = Arc::new(unsafe { Mmap::map(&file).unwrap() });
        let shard_buf = ctx.wrap_mmap_no_copy(mmap).unwrap();
        assert!(shard_buf.is_read_only());
        assert!(shard_buf.write_bytes(0, &[1, 2, 3, 4]).is_err());

        let view = shard_buf.slice(slice_offset, 32).unwrap();
        assert_eq!(view.byte_offset, slice_offset);
        assert_eq!(view.bytes, 32);
        let mut readback = [0u32; 8];
        view.read_pod(0, &mut readback).unwrap();
        assert_eq!(readback, payload);

        let out_buf = ctx.alloc_zeroed(32).unwrap();
        let _residency =
            MetalResidencyGuard::acquire(&ctx, &[&shard_buf, &view, &out_buf]).unwrap();

        // 2. MTLBinaryArchive cold miss -> flush -> reopen -> warm hit + corrupted recovery.
        let msl = r#"
#include <metal_stdlib>
using namespace metal;
kernel void copy_u32_add_one(
    device const uint* src [[buffer(0)]],
    device uint* dst [[buffer(1)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid < 8u) {
        dst[tid] = src[tid] + 1u;
    }
}
"#;
        let lib = ctx.compile_library(msl).unwrap();
        let archive_path = dir.join("test_cache.metallib_bin");
        {
            let arch = ctx.open_binary_archive(&archive_path).unwrap();
            let pso = lib.pipeline_cached("copy_u32_add_one", Some(&arch)).unwrap();
            assert_eq!(arch.cache_misses(), 1);
            arch.flush().unwrap();

            let mut cmd = ctx.command_buffer().unwrap();
            {
                let mut enc = cmd.compute_encoder().unwrap();
                enc.set_pipeline(&pso);
                enc.set_buffer(0, &view, 0);
                enc.set_buffer(1, &out_buf, 0);
                enc.dispatch_threadgroups(MtlSize::grid_1d(1), MtlSize::grid_1d(8));
                enc.end();
            }
            cmd.commit_and_wait().unwrap();
            let mut got = [0u32; 8];
            out_buf.read_pod(0, &mut got).unwrap();
            assert_eq!(got, [11, 21, 31, 41, 51, 61, 71, 81]);
        }
        assert!(archive_path.is_file());
        {
            let arch_warm = ctx.open_binary_archive(&archive_path).unwrap();
            let _pso = lib
                .pipeline_cached("copy_u32_add_one", Some(&arch_warm))
                .unwrap();
            assert_eq!(arch_warm.cache_hits(), 1);
            assert_eq!(arch_warm.cache_misses(), 0);
        }
        // Corrupted archive file should recover cleanly instead of failing.
        std::fs::write(&archive_path, b"not-a-valid-metal-binary-archive").unwrap();
        {
            let arch_rec = ctx.open_binary_archive(&archive_path).unwrap();
            let _pso = lib
                .pipeline_cached("copy_u32_add_one", Some(&arch_rec))
                .unwrap();
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }
}
