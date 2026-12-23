#![windows_subsystem = "windows"]
mod camera;
mod generator;
mod gpu_renderer;
mod input;       // <-- Добавлен модуль
mod logger;
mod math;
mod cpu_raycaster;
mod storage;
mod world;

use camera::Camera;
use gpu_renderer::GpuRenderer;
use input::InputHandler;
use logger::log;
use math::Vec3;
use cpu_raycaster::{RayCaster, TraceFilter};
use std::rc::Rc;
use std::time::Instant;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::window::{Window, WindowId};
use world::VoxelWorld;

const SAVE_PATH: &str = "world.bin";

struct App {
    window: Option<Rc<Window>>,
    gpu: Option<GpuRenderer>,
    world: VoxelWorld,
    cpu_raycaster: RayCaster,
    camera: Camera,
    input: InputHandler, // <-- Новый обработчик
    start_time: Instant,
    last_frame: Instant,
    last_fps_update: Instant,
    frame_count: u32,
    current_fps: u32,
}

impl App {
    fn update_title(&self) {
        if let Some(window) = &self.window {
            let title = format!(
                "Voxel Lab [VULKAN GPU] — {} FPS | Скорость: {:.2} м/с | Фонарик: {}",
                self.current_fps, 
                self.camera.speed,
                if self.camera.flashlight_on { "ВКЛ" } else { "ВЫКЛ" }
            );
            window.set_title(&title);
        }
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        let attrs = Window::default_attributes()
            .with_title("Voxel Lab [VULKAN GPU]")
            .with_inner_size(winit::dpi::LogicalSize::new(1280, 720));
        
        let window = Rc::new(event_loop.create_window(attrs).unwrap());
        let gpu = GpuRenderer::new(&window, &self.world);
        self.window = Some(window);
        self.gpu = Some(gpu);
        self.update_title();
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(window) = &self.window {
            window.request_redraw();
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        // 1. ВСЕ события сначала идут в InputHandler для накопления состояния
        self.input.process_event(&event);

        match event {
            WindowEvent::CloseRequested => {
                log("Закрытие окна...");
                self.gpu.take();
                if let Err(e) = storage::save_world(SAVE_PATH, &self.world) {
                    log(&format!("Ошибка при сохранении мира: {}", e));
                }
                event_loop.exit();
            }
            
            // 2. RedrawRequested - ЕДИНСТВЕННОЕ место, где происходит логика кадра
            WindowEvent::RedrawRequested => {
                let now = Instant::now();
                let dt = now.duration_since(self.last_frame).as_secs_f32();
                let time = self.start_time.elapsed().as_secs_f32();
                self.last_frame = now;

                // Получаем чистый снимок ввода (дискретные события здесь сбрасываются)
                let input_state = self.input.get_frame_state();

                // --- ОБРАБОТКА ДИСКРЕТНЫХ ДЕЙСТВИЙ ---
                if input_state.flashlight_toggled {
                    self.camera.flashlight_on = !self.camera.flashlight_on;
                    self.update_title();
                }

                if input_state.scroll_delta != 0.0 {
                    self.camera.adjust_speed(input_state.scroll_delta);
                    self.update_title();
                }

                if input_state.left_click_pressed {
                    if let Some(window) = &self.window {
                        let size = window.inner_size();
                        if size.width > 0 && size.height > 0 {
                            let ray = self.camera.ray_for_pixel(
                                input_state.cursor_pos.0,
                                input_state.cursor_pos.1,
                                size.width as f32,
                                size.height as f32,
                            );
                            if let Some((_mat, _normal, dist)) =
                                self.cpu_raycaster.trace_ray(&self.world, ray, TraceFilter::ALL)
                            {
                                let hit_point = ray.at(dist);
                                self.world.carve_sphere(hit_point, 0.20);
                            }
                        }
                    }
                }
                // ---------------------------------------

                // Обновляем камеру на основе непрерывного ввода
                self.camera.update(dt, &input_state);

                // FPS counter
                self.frame_count += 1;
                if self.last_fps_update.elapsed().as_secs_f32() >= 1.0 {
                    self.current_fps = self.frame_count;
                    self.frame_count = 0;
                    self.last_fps_update = Instant::now();
                    self.update_title();
                }

                // Рендеринг
                if let (Some(window), Some(gpu)) = (&self.window, &mut self.gpu) {
                    let size = window.inner_size();
                    gpu.render(size.width, size.height, &self.camera, &mut self.world, time);
                }
            }
            _ => {}
        }
    }
}

fn main() {
    logger::init();
    log("Запуск Voxel Lab на Vulkan...");
    
    let world = match storage::load_world(SAVE_PATH) {
        Ok(loaded) => loaded,
        Err(e) => {
            log(&format!("Загрузка не выполнена ({}), создаем мир по умолчанию...", e));
            generator::create_default_world(2048, 1024, 2048)
        }
    };
    
    let camera = Camera::new(Vec3::new(10.24, 3.2, 18.8), -1.57, -0.15);
    let event_loop = EventLoop::new().unwrap();
    event_loop.set_control_flow(ControlFlow::Poll);
    
    let now = Instant::now();
    let mut app = App {
        window: None,
        gpu: None,
        world,
        cpu_raycaster: RayCaster::new(),
        camera,
        input: InputHandler::new(), // <-- Инициализация
        start_time: now,
        last_frame: now,
        last_fps_update: now,
        frame_count: 0,
        current_fps: 0,
    };
    
    event_loop.run_app(&mut app).unwrap();
}