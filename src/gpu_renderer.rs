#![allow(unsafe_op_in_unsafe_fn)]

use crate::camera::Camera;
use crate::logger::log;
use crate::world::VoxelWorld;
use ash::{khr, vk};
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{
    Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc,
};
use std::ffi::CString;
use std::fs;
use std::mem::ManuallyDrop;
use std::time::{Instant, SystemTime};
use winit::raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use winit::window::Window;

const SHADER_PATH: &str = "shaders/voxel.comp";

#[repr(C)]
#[derive(Copy, Clone)]
struct PushConstants {
    cam_pos: [f32; 4],
    cam_forward: [f32; 4],
    cam_right: [f32; 4],
    cam_up: [f32; 4],
    world_dims: [i32; 4],
    flashlight_enabled: i32,  // 0 = выкл, 1 = вкл
    flashlight_intensity: f32, // Яркость (например, 2.0)
    flashlight_angle: f32,     // Угол конуса в радианах (например, 0.5 ≈ 28°)
    flashlight_range: f32,     // Максимальная дистанция (например, 15.0 метров)
}

struct GpuBuffer {
    buffer: vk::Buffer,
    allocation: Option<Allocation>,
}

impl GpuBuffer {
    unsafe fn new(
        device: &ash::Device,
        allocator: &mut Allocator,
        name: &str,
        size_bytes: u64,
        usage: vk::BufferUsageFlags,
    ) -> Self {
        let info = vk::BufferCreateInfo::default()
            .size(size_bytes.max(16))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = device.create_buffer(&info, None).unwrap();
        let reqs = device.get_buffer_memory_requirements(buffer);

        let allocation = allocator
            .allocate(&AllocationCreateDesc {
                name,
                requirements: reqs,
                location: MemoryLocation::CpuToGpu,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .unwrap();

        device
            .bind_buffer_memory(buffer, allocation.memory(), allocation.offset())
            .unwrap();

        Self {
            buffer,
            allocation: Some(allocation),
        }
    }

    unsafe fn write_u32_slice(&self, offset_u32: usize, data: &[u32]) {
        if data.is_empty() {
            return;
        }
        let alloc = self.allocation.as_ref().unwrap();
        let ptr = alloc.mapped_ptr().unwrap().as_ptr() as *mut u32;
        std::ptr::copy_nonoverlapping(data.as_ptr(), ptr.add(offset_u32), data.len());
    }

    unsafe fn destroy(&mut self, device: &ash::Device, allocator: &mut Allocator) {
        device.destroy_buffer(self.buffer, None);
        if let Some(alloc) = self.allocation.take() {
            allocator.free(alloc).unwrap();
        }
    }
}

pub struct GpuRenderer {
    _entry: ash::Entry,
    instance: ash::Instance,
    surface_loader: khr::surface::Instance,
    surface: vk::SurfaceKHR,
    pdevice: vk::PhysicalDevice,
    device: ash::Device,
    queue: vk::Queue,
    allocator: ManuallyDrop<Allocator>,

    swapchain_loader: khr::swapchain::Device,
    swapchain: vk::SwapchainKHR,
    swapchain_images: Vec<vk::Image>,
    swapchain_extent: vk::Extent2D,

    storage_image: vk::Image,
    storage_view: vk::ImageView,
    storage_alloc: Option<Allocation>,

    grid_buffer: GpuBuffer,
    chunk_buffer: GpuBuffer,
    light_buffer: GpuBuffer,
    descriptor_set_layout: vk::DescriptorSetLayout,
    descriptor_pool: vk::DescriptorPool,
    descriptor_set: vk::DescriptorSet,

    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    last_shader_mod: Option<SystemTime>,

    command_pool: vk::CommandPool,
    command_buffer: vk::CommandBuffer,
    image_available_sem: vk::Semaphore,
    render_finished_sem: vk::Semaphore,
    in_flight_fence: vk::Fence,
}

impl GpuRenderer {
    pub fn new(window: &Window, world: &VoxelWorld) -> Self {
        unsafe {
            let entry = ash::Entry::load().expect("Не удалось загрузить библиотеку Vulkan");

            let display_handle = window.display_handle().unwrap().as_raw();
            let window_handle = window.window_handle().unwrap().as_raw();

            let app_name = CString::new("Voxel Lab").unwrap();
            let app_info = vk::ApplicationInfo::default()
                .application_name(&app_name)
                .api_version(vk::API_VERSION_1_3);

            let surface_extensions =
                ash_window::enumerate_required_extensions(display_handle).unwrap();
            let create_info = vk::InstanceCreateInfo::default()
                .application_info(&app_info)
                .enabled_extension_names(surface_extensions);

            let instance = entry.create_instance(&create_info, None).unwrap();
            let surface_loader = khr::surface::Instance::new(&entry, &instance);
            let surface =
                ash_window::create_surface(&entry, &instance, display_handle, window_handle, None)
                    .unwrap();

            let pdevices = instance.enumerate_physical_devices().unwrap();
            let (pdevice, queue_family_index) = pdevices
                .into_iter()
                .find_map(|pdev| {
                    let props = instance.get_physical_device_queue_family_properties(pdev);
                    props.iter().enumerate().find_map(|(idx, info)| {
                        let supports_compute = info
                            .queue_flags
                            .contains(vk::QueueFlags::COMPUTE | vk::QueueFlags::GRAPHICS);
                        let supports_surface = surface_loader
                            .get_physical_device_surface_support(pdev, idx as u32, surface)
                            .unwrap_or(false);
                        if supports_compute && supports_surface {
                            Some((pdev, idx as u32))
                        } else {
                            None
                        }
                    })
                })
                .expect("Не найдена видеокарта с поддержкой Vulkan Compute");

            let dev_props = instance.get_physical_device_properties(pdevice);
            let dev_name = std::ffi::CStr::from_ptr(dev_props.device_name.as_ptr());
            log(&format!("Vulkan инициализирован на GPU: {:?}", dev_name));

            let queue_priorities = [1.0];
            let queue_info = vk::DeviceQueueCreateInfo::default()
                .queue_family_index(queue_family_index)
                .queue_priorities(&queue_priorities);

            let device_extensions = [khr::swapchain::NAME.as_ptr()];
            let device_create_info = vk::DeviceCreateInfo::default()
                .queue_create_infos(std::slice::from_ref(&queue_info))
                .enabled_extension_names(&device_extensions);

            let device = instance
                .create_device(pdevice, &device_create_info, None)
                .unwrap();
            let queue = device.get_device_queue(queue_family_index, 0);

            let mut allocator = Allocator::new(&AllocatorCreateDesc {
                instance: instance.clone(),
                device: device.clone(),
                physical_device: pdevice,
                debug_settings: Default::default(),
                buffer_device_address: false,
                allocation_sizes: Default::default(),
            })
            .unwrap();

            // Загружаем сетку и чанки острова в видеопамять
            let upload_start = Instant::now();
            let grid_bytes = (world.grid.len() * 4) as u64;
            let grid_buffer = GpuBuffer::new(
                &device,
                &mut allocator,
                "grid_ssbo",
                grid_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            );
            grid_buffer.write_u32_slice(0, &world.grid);

            // Выделяем место с запасом +256 чанков на случай строительства новых блоков
            let capacity_chunks = world.chunks.len() + 256;
            let chunk_bytes = (capacity_chunks * 1168 * 4) as u64;
            let chunk_buffer = GpuBuffer::new(
                &device,
                &mut allocator,
                "chunk_ssbo",
                chunk_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            );
            for (chunk_idx, chunk) in world.chunks.iter().enumerate() {
                let packed = chunk.pack_u32();
                chunk_buffer.write_u32_slice(chunk_idx * 1168, &packed);
            }

            // === Создание буфера источников света ===
            let max_lights = 128usize;
            // 16 байт заголовок (light_count + 3 * u32 padding) + 128 * 48 байт
            let light_bytes = (16 + max_lights * 48) as u64;
            let light_buffer = GpuBuffer::new(
                &device,
                &mut allocator,
                "light_ssbo",
                light_bytes,
                vk::BufferUsageFlags::STORAGE_BUFFER,
            );

            // Записываем количество огней
            let light_count = world.lights.len().min(max_lights) as u32;
            light_buffer.write_u32_slice(0, &[light_count, 0, 0, 0]);
            
            // Записываем сами структуры Light как плоский массив f32
            if light_count > 0 {
                let mut lights_as_u32: Vec<u32> = Vec::with_capacity((light_count as usize) * 12);
                for l in world.lights.iter().take(light_count as usize) {
                    let type_as_f32 = f32::from_bits(l.light_type); // или (l.light_type as f32).to_bits()
                    let floats = [
                        l.position[0], l.position[1], l.position[2], type_as_f32,
                        l.color[0], l.color[1], l.color[2], l.intensity,
                        l.range, l.phase, l.cone_angle, l._pad,
                    ];
                    lights_as_u32.extend(floats.iter().map(|&f| f.to_bits()));
                }
                light_buffer.write_u32_slice(4, &lights_as_u32);
            }
            log(&format!("Источников света загружено: {}", light_count));
            // ================================================================
            log(&format!(
                "Воксели загружены в VRAM за {:.2?} ({:.1} МБ)",
                upload_start.elapsed(),
                (grid_bytes + chunk_bytes) as f32 / (1024.0 * 1024.0)
            ));

            let swapchain_loader = khr::swapchain::Device::new(&instance, &device);
            let size = window.inner_size();
            let (swapchain, swapchain_images, swapchain_extent) = Self::create_swapchain(
                &surface_loader,
                &swapchain_loader,
                pdevice,
                surface,
                size.width,
                size.height,
                vk::SwapchainKHR::null(),
            );

            let (storage_image, storage_view, storage_alloc) =
                Self::create_storage_image(&device, &mut allocator, swapchain_extent);

            // 3 привязки в шейдере: 0 = out_image, 1 = GridBuffer, 2 = ChunkBuffer
            let bindings = [
                vk::DescriptorSetLayoutBinding::default()
                    .binding(0)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(2)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
                vk::DescriptorSetLayoutBinding::default()
                    .binding(3)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE),
            ];

            let dsl_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
            let descriptor_set_layout = device
                .create_descriptor_set_layout(&dsl_info, None)
                .unwrap();
            let pool_sizes = [
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_IMAGE)
                    .descriptor_count(1),
                vk::DescriptorPoolSize::default()
                    .ty(vk::DescriptorType::STORAGE_BUFFER)
                    .descriptor_count(3), // БЫЛО 2, стало 3
            ];
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(&pool_sizes);
            let descriptor_pool = device.create_descriptor_pool(&pool_info, None).unwrap();
            let alloc_info = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(descriptor_pool)
                .set_layouts(std::slice::from_ref(&descriptor_set_layout));
            let descriptor_set = device.allocate_descriptor_sets(&alloc_info).unwrap()[0];
            Self::update_descriptor_set(
                &device,
                descriptor_set,
                storage_view,
                grid_buffer.buffer,
                chunk_buffer.buffer,
                light_buffer.buffer,
            );
            let push_range = vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(std::mem::size_of::<PushConstants>() as u32);
            let pl_info = vk::PipelineLayoutCreateInfo::default()
                .set_layouts(std::slice::from_ref(&descriptor_set_layout))
                .push_constant_ranges(std::slice::from_ref(&push_range));
            let pipeline_layout = device.create_pipeline_layout(&pl_info, None).unwrap();
            let last_shader_mod = fs::metadata(SHADER_PATH).and_then(|m| m.modified()).ok();
            let pipeline = Self::compile_compute_pipeline(&device, pipeline_layout)
                .expect("Ошибка компиляции стартового шейдера shaders/voxel.comp");
            let cp_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(queue_family_index)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let command_pool = device.create_command_pool(&cp_info, None).unwrap();
            let cb_info = vk::CommandBufferAllocateInfo::default()
                .command_pool(command_pool)
                .level(vk::CommandBufferLevel::PRIMARY)
                .command_buffer_count(1);
            let command_buffer = device.allocate_command_buffers(&cb_info).unwrap()[0];
            let sem_info = vk::SemaphoreCreateInfo::default();
            let image_available_sem = device.create_semaphore(&sem_info, None).unwrap();
            let render_finished_sem = device.create_semaphore(&sem_info, None).unwrap();
            let fence_info = vk::FenceCreateInfo::default().flags(vk::FenceCreateFlags::SIGNALED);
            let in_flight_fence = device.create_fence(&fence_info, None).unwrap();
            Self {
                _entry: entry,
                instance,
                surface_loader,
                surface,
                pdevice,
                device,
                queue,
                allocator: ManuallyDrop::new(allocator),
                swapchain_loader,
                swapchain,
                swapchain_images,
                swapchain_extent,
                storage_image,
                storage_view,
                storage_alloc: Some(storage_alloc),
                grid_buffer,
                chunk_buffer,
                light_buffer,
                descriptor_set_layout,
                descriptor_pool,
                descriptor_set,
                pipeline_layout,
                pipeline,
                last_shader_mod,
                command_pool,
                command_buffer,
                image_available_sem,
                render_finished_sem,
                in_flight_fence,
            }
        }
    }
    // Обновляет в видеопамяти только измененные после взрыва чанки
    pub fn sync_dirty_chunks(&self, world: &mut VoxelWorld) {
        if world.dirty_chunks.is_empty() {
            return;
        }
        unsafe {
            for g_idx in world.dirty_chunks.drain() {
                let slot = world.grid[g_idx];
                self.grid_buffer
                    .write_u32_slice(g_idx, std::slice::from_ref(&slot));
                if slot > 0 {
                    let chunk_idx = (slot - 1) as usize;
                    let packed = world.chunks[chunk_idx].pack_u32();
                    self.chunk_buffer.write_u32_slice(chunk_idx * 1168, &packed);
                }
            }
        }
    }
    fn check_shader_hot_reload(&mut self) {
        let Ok(meta) = fs::metadata(SHADER_PATH) else {
            return;
        };
        let Ok(modified) = meta.modified() else {
            return;
        };
        if self.last_shader_mod != Some(modified) {
            self.last_shader_mod = Some(modified);
            log("Обнаружено изменение шейдера, перекомпиляция...");
            match Self::compile_compute_pipeline(&self.device, self.pipeline_layout) {
                Ok(new_pipeline) => unsafe {
                    self.device.device_wait_idle().unwrap();
                    self.device.destroy_pipeline(self.pipeline, None);
                    self.pipeline = new_pipeline;
                    log("Шейдер успешно перезагружен!");
                },
                Err(err) => {
                    log(&format!("ОШИБКА ШЕЙДЕРА (оставлен предыдущий):\n{}", err));
                }
            }
        }
    }
    fn compile_compute_pipeline(
        device: &ash::Device,
        layout: vk::PipelineLayout,
    ) -> Result<vk::Pipeline, String> {
        let source = fs::read_to_string(SHADER_PATH)
            .map_err(|e| format!("Не удалось прочитать {}: {}", SHADER_PATH, e))?;
        let mut frontend = naga::front::glsl::Frontend::default();
        let options = naga::front::glsl::Options::from(naga::ShaderStage::Compute);
        let module = frontend
            .parse(&options, &source)
            .map_err(|errors| format!("Ошибка синтаксиса GLSL:\n{:?}", errors))?;
        let info = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .map_err(|e| format!("Ошибка валидации шейдера: {:?}", e))?;
        let spv_options = naga::back::spv::Options::default();
        let spirv = naga::back::spv::write_vec(&module, &info, &spv_options, None)
            .map_err(|e| format!("Ошибка генерации SPIR-V: {:?}", e))?;
        let sm_info = vk::ShaderModuleCreateInfo::default().code(&spirv);
        let shader_module = unsafe {
            device
                .create_shader_module(&sm_info, None)
                .map_err(|e| e.to_string())?
        };
        let entry_name = CString::new("main").unwrap();
        let stage_info = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader_module)
            .name(&entry_name);
        let cp_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage_info)
            .layout(layout);
        let pipeline = unsafe {
            device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    std::slice::from_ref(&cp_info),
                    None,
                )
                .map_err(|(_, e)| e.to_string())?
        };
        unsafe {
            device.destroy_shader_module(shader_module, None);
        }
        Ok(pipeline[0])
    }
    pub fn render(
        &mut self,
        width: u32,
        height: u32,
        camera: &Camera,
        world: &mut VoxelWorld,
        time: f32,
    ) {
        if width == 0 || height == 0 {
            return;
        }
        self.check_shader_hot_reload();
        if width != self.swapchain_extent.width || height != self.swapchain_extent.height {
            self.recreate_swapchain(width, height);
        }
        unsafe {
            self.device
                .wait_for_fences(std::slice::from_ref(&self.in_flight_fence), true, u64::MAX)
                .unwrap();
            // Синхронизируем измененные чанки (после взрывов) в GPU
            self.sync_dirty_chunks(world);
            let acquire_res = self.swapchain_loader.acquire_next_image(
                self.swapchain,
                u64::MAX,
                self.image_available_sem,
                vk::Fence::null(),
            );
            let image_index = match acquire_res {
                Ok((idx, _)) => idx,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.recreate_swapchain(width, height);
                    return;
                }
                Err(e) => panic!("Ошибка Swapchain: {:?}", e),
            };
            self.device
                .reset_fences(std::slice::from_ref(&self.in_flight_fence))
                .unwrap();
            self.device
                .reset_command_buffer(self.command_buffer, vk::CommandBufferResetFlags::empty())
                .unwrap();
            let begin_info = vk::CommandBufferBeginInfo::default();
            self.device
                .begin_command_buffer(self.command_buffer, &begin_info)
                .unwrap();
            Self::transition_image(
                &self.device,
                self.command_buffer,
                self.storage_image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::GENERAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::SHADER_WRITE,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::COMPUTE_SHADER,
            );
            self.device.cmd_bind_pipeline(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline,
            );
            self.device.cmd_bind_descriptor_sets(
                self.command_buffer,
                vk::PipelineBindPoint::COMPUTE,
                self.pipeline_layout,
                0,
                std::slice::from_ref(&self.descriptor_set),
                &[],
            );
            let (fwd, right, up) = camera.basis();
            let push = PushConstants {
                cam_pos: [camera.pos.x, camera.pos.y, camera.pos.z, time],
                cam_forward: [fwd.x, fwd.y, fwd.z, 0.0],
                cam_right: [right.x, right.y, right.z, 0.0],
                cam_up: [up.x, up.y, up.z, 0.0],
                world_dims: [
                    world.chunks_x as i32,
                    world.chunks_y as i32,
                    world.chunks_z as i32,
                    0,
                ],
                // Параметры фонарика
                flashlight_enabled: if camera.flashlight_on { 1 } else { 0 },      // Включен по умолчанию
                flashlight_intensity: 1.0,  // Яркость
                flashlight_angle: 0.6,      // Угол конуса (~34°)
                flashlight_range: 20.0,     // Дистанция 20 метров
            };
            let push_bytes = std::slice::from_raw_parts(
                &push as *const PushConstants as *const u8,
                std::mem::size_of::<PushConstants>(),
            );
            self.device.cmd_push_constants(
                self.command_buffer,
                self.pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                push_bytes,
            );
            let group_x = (self.swapchain_extent.width + 15) / 16;
            let group_y = (self.swapchain_extent.height + 15) / 16;
            self.device
                .cmd_dispatch(self.command_buffer, group_x, group_y, 1);
            let swap_image = self.swapchain_images[image_index as usize];
            Self::transition_image(
                &self.device,
                self.command_buffer,
                self.storage_image,
                vk::ImageLayout::GENERAL,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::SHADER_WRITE,
                vk::AccessFlags::TRANSFER_READ,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::TRANSFER,
            );
            Self::transition_image(
                &self.device,
                self.command_buffer,
                swap_image,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::AccessFlags::empty(),
                vk::AccessFlags::TRANSFER_WRITE,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::TRANSFER,
            );
            let blit = vk::ImageBlit::default()
                .src_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .src_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: self.swapchain_extent.width as i32,
                        y: self.swapchain_extent.height as i32,
                        z: 1,
                    },
                ])
                .dst_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .dst_offsets([
                    vk::Offset3D { x: 0, y: 0, z: 0 },
                    vk::Offset3D {
                        x: self.swapchain_extent.width as i32,
                        y: self.swapchain_extent.height as i32,
                        z: 1,
                    },
                ]);
            self.device.cmd_blit_image(
                self.command_buffer,
                self.storage_image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                swap_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                std::slice::from_ref(&blit),
                vk::Filter::NEAREST,
            );
            Self::transition_image(
                &self.device,
                self.command_buffer,
                swap_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
                vk::AccessFlags::TRANSFER_WRITE,
                vk::AccessFlags::empty(),
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
            );
            self.device.end_command_buffer(self.command_buffer).unwrap();
            let wait_stages = [vk::PipelineStageFlags::TRANSFER];
            let submit_info = vk::SubmitInfo::default()
                .wait_semaphores(std::slice::from_ref(&self.image_available_sem))
                .wait_dst_stage_mask(&wait_stages)
                .command_buffers(std::slice::from_ref(&self.command_buffer))
                .signal_semaphores(std::slice::from_ref(&self.render_finished_sem));
            self.device
                .queue_submit(
                    self.queue,
                    std::slice::from_ref(&submit_info),
                    self.in_flight_fence,
                )
                .unwrap();
            let present_info = vk::PresentInfoKHR::default()
                .wait_semaphores(std::slice::from_ref(&self.render_finished_sem))
                .swapchains(std::slice::from_ref(&self.swapchain))
                .image_indices(std::slice::from_ref(&image_index));
            let _ = self
                .swapchain_loader
                .queue_present(self.queue, &present_info);
        }
    }
    unsafe fn transition_image(
        device: &ash::Device,
        cmd: vk::CommandBuffer,
        image: vk::Image,
        old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
        src_access: vk::AccessFlags,
        dst_access: vk::AccessFlags,
        src_stage: vk::PipelineStageFlags,
        dst_stage: vk::PipelineStageFlags,
    ) {
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(image)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            })
            .src_access_mask(src_access)
            .dst_access_mask(dst_access);
        device.cmd_pipeline_barrier(
            cmd,
            src_stage,
            dst_stage,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            std::slice::from_ref(&barrier),
        );
    }
    fn recreate_swapchain(&mut self, width: u32, height: u32) {
        unsafe {
            self.device.device_wait_idle().unwrap();
            self.device.destroy_image_view(self.storage_view, None);
            self.device.destroy_image(self.storage_image, None);
            if let Some(alloc) = self.storage_alloc.take() {
                self.allocator.free(alloc).unwrap();
            }
            let old_swapchain = self.swapchain;
            let (swapchain, images, extent) = Self::create_swapchain(
                &self.surface_loader,
                &self.swapchain_loader,
                self.pdevice,
                self.surface,
                width,
                height,
                old_swapchain,
            );
            self.swapchain_loader.destroy_swapchain(old_swapchain, None);
            let (storage_image, storage_view, storage_alloc) =
                Self::create_storage_image(&self.device, &mut self.allocator, extent);
            Self::update_descriptor_set(
                &self.device,
                self.descriptor_set,
                storage_view,
                self.grid_buffer.buffer,
                self.chunk_buffer.buffer,
                self.light_buffer.buffer,
            );
            self.swapchain = swapchain;
            self.swapchain_images = images;
            self.swapchain_extent = extent;
            self.storage_image = storage_image;
            self.storage_view = storage_view;
            self.storage_alloc = Some(storage_alloc);
        }
    }
    unsafe fn create_swapchain(
        surface_loader: &khr::surface::Instance,
        swapchain_loader: &khr::swapchain::Device,
        pdevice: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
        width: u32,
        height: u32,
        old_swapchain: vk::SwapchainKHR,
    ) -> (vk::SwapchainKHR, Vec<vk::Image>, vk::Extent2D) {
        let caps = surface_loader
            .get_physical_device_surface_capabilities(pdevice, surface)
            .unwrap();
        let formats = surface_loader
            .get_physical_device_surface_formats(pdevice, surface)
            .unwrap();
        let format = formats
            .iter()
            .find(|f| f.format == vk::Format::B8G8R8A8_UNORM)
            .unwrap_or(&formats[0]);
        let extent = vk::Extent2D {
            width: width.clamp(caps.min_image_extent.width, caps.max_image_extent.width),
            height: height.clamp(caps.min_image_extent.height, caps.max_image_extent.height),
        };
        let image_count = (caps.min_image_count + 1).min(if caps.max_image_count > 0 {
            caps.max_image_count
        } else {
            u32::MAX
        });
        let info = vk::SwapchainCreateInfoKHR::default()
            .surface(surface)
            .min_image_count(image_count)
            .image_format(format.format)
            .image_color_space(format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(vk::SharingMode::EXCLUSIVE)
            .pre_transform(caps.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(vk::PresentModeKHR::IMMEDIATE)
            .clipped(true)
            .old_swapchain(old_swapchain);
        let swapchain = swapchain_loader.create_swapchain(&info, None).unwrap();
        let images = swapchain_loader.get_swapchain_images(swapchain).unwrap();
        (swapchain, images, extent)
    }
    unsafe fn create_storage_image(
        device: &ash::Device,
        allocator: &mut Allocator,
        extent: vk::Extent2D,
    ) -> (vk::Image, vk::ImageView, Allocation) {
        let img_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: extent.width,
                height: extent.height,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::TRANSFER_SRC);
        let image = device.create_image(&img_info, None).unwrap();
        let reqs = device.get_image_memory_requirements(image);
        let allocation = allocator
            .allocate(&AllocationCreateDesc {
                name: "storage_image",
                requirements: reqs,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .unwrap();
        device
            .bind_image_memory(image, allocation.memory(), allocation.offset())
            .unwrap();
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        let view = device.create_image_view(&view_info, None).unwrap();
        (image, view, allocation)
    }
    unsafe fn update_descriptor_set(
        device: &ash::Device,
        set: vk::DescriptorSet,
        view: vk::ImageView,
        grid_buf: vk::Buffer,
        chunk_buf: vk::Buffer,
        light_buf: vk::Buffer,
    ) {
        let img_info = vk::DescriptorImageInfo::default()
            .image_view(view)
            .image_layout(vk::ImageLayout::GENERAL);
        let grid_info = vk::DescriptorBufferInfo::default()
            .buffer(grid_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let chunk_info = vk::DescriptorBufferInfo::default()
            .buffer(chunk_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let light_info = vk::DescriptorBufferInfo::default()
            .buffer(light_buf)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(std::slice::from_ref(&img_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&grid_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&chunk_info)),
            vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(std::slice::from_ref(&light_info)),
        ];
        device.update_descriptor_sets(&writes, &[]);
    }
}
impl Drop for GpuRenderer {
    fn drop(&mut self) {
        unsafe {
            self.device.device_wait_idle().unwrap();
            self.device.destroy_fence(self.in_flight_fence, None);
            self.device
                .destroy_semaphore(self.render_finished_sem, None);
            self.device
                .destroy_semaphore(self.image_available_sem, None);
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_pipeline(self.pipeline, None);
            self.device
                .destroy_pipeline_layout(self.pipeline_layout, None);
            self.device
                .destroy_descriptor_pool(self.descriptor_pool, None);
            self.device
                .destroy_descriptor_set_layout(self.descriptor_set_layout, None);
            self.device.destroy_image_view(self.storage_view, None);
            self.device.destroy_image(self.storage_image, None);
            if let Some(alloc) = self.storage_alloc.take() {
                self.allocator.free(alloc).unwrap();
            }
            self.grid_buffer.destroy(&self.device, &mut self.allocator);
            self.chunk_buffer.destroy(&self.device, &mut self.allocator);
            self.light_buffer.destroy(&self.device, &mut self.allocator);
            ManuallyDrop::drop(&mut self.allocator);
            self.swapchain_loader
                .destroy_swapchain(self.swapchain, None);
            self.device.destroy_device(None);
            self.surface_loader.destroy_surface(self.surface, None);
            self.instance.destroy_instance(None);
        }
    }
}
