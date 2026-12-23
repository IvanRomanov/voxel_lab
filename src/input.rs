use std::collections::HashSet;
use winit::event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent};
use winit::keyboard::{KeyCode, PhysicalKey};

pub struct InputState {
    // Непрерывное состояние (удерживается)
    pub move_forward: bool,
    pub move_backward: bool,
    pub move_right: bool,
    pub move_left: bool,
    pub move_up: bool,
    pub move_down: bool,
    pub speed_up: bool,
    pub slow_down: bool,
    pub is_rotating: bool,
    pub mouse_delta: (f32, f32),
    pub cursor_pos: (f32, f32),
    
    // Дискретные события (срабатывают 1 раз за кадр и сбрасываются)
    pub flashlight_toggled: bool,
    pub left_click_pressed: bool,
    pub scroll_delta: f32,
}

pub struct InputHandler {
    pressed_keys: HashSet<KeyCode>,
    is_rotating: bool,
    last_mouse_pos: Option<(f64, f64)>,
    current_mouse_pos: (f64, f64),
    
    // Временные флаги для дискретных событий
    flashlight_toggled: bool,
    left_click_pressed: bool,
    scroll_delta: f32,
}

impl InputHandler {
    pub fn new() -> Self {
        Self {
            pressed_keys: HashSet::new(),
            is_rotating: false,
            last_mouse_pos: None,
            current_mouse_pos: (0.0, 0.0),
            flashlight_toggled: false,
            left_click_pressed: false,
            scroll_delta: 0.0,
        }
    }

    /// Вызывается из main.rs для каждого события окна. Только накапливает данные.
    pub fn process_event(&mut self, event: &WindowEvent) {
        match event {
            WindowEvent::KeyboardInput { event, .. } => {
                if let PhysicalKey::Code(code) = event.physical_key {
                    match event.state {
                        ElementState::Pressed => {
                            self.pressed_keys.insert(code);
                            if code == KeyCode::KeyF {
                                self.flashlight_toggled = true;
                            }
                        }
                        ElementState::Released => {
                            self.pressed_keys.remove(&code);
                        }
                    }
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.current_mouse_pos = (position.x, position.y);
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if *button == MouseButton::Right {
                    self.is_rotating = *state == ElementState::Pressed;
                    if self.is_rotating {
                        self.last_mouse_pos = Some(self.current_mouse_pos);
                    }
                } else if *button == MouseButton::Left && *state == ElementState::Pressed {
                    self.left_click_pressed = true;
                }
            }
            WindowEvent::MouseWheel { delta, .. } => {
                self.scroll_delta += match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(pos) => pos.y as f32 * 0.05,
                };
            }
            _ => {}
        }
    }

    /// Вызывается ОДИН раз за кадр в RedrawRequested. 
    /// Возвращает снимок состояния и сбрасывает дискретные события.
    pub fn get_frame_state(&mut self) -> InputState {
        let mouse_delta = if self.is_rotating {
            if let Some((lx, ly)) = self.last_mouse_pos {
                let dx = (self.current_mouse_pos.0 - lx) as f32;
                let dy = (self.current_mouse_pos.1 - ly) as f32;
                self.last_mouse_pos = Some(self.current_mouse_pos);
                (dx, dy)
            } else {
                (0.0, 0.0)
            }
        } else {
            (0.0, 0.0)
        };

        let state = InputState {
            move_forward: self.pressed_keys.contains(&KeyCode::KeyW),
            move_backward: self.pressed_keys.contains(&KeyCode::KeyS),
            move_right: self.pressed_keys.contains(&KeyCode::KeyD),
            move_left: self.pressed_keys.contains(&KeyCode::KeyA),
            move_up: self.pressed_keys.contains(&KeyCode::Space),
            move_down: self.pressed_keys.contains(&KeyCode::ShiftLeft),
            speed_up: self.pressed_keys.contains(&KeyCode::ControlLeft),
            slow_down: self.pressed_keys.contains(&KeyCode::AltLeft),
            is_rotating: self.is_rotating,
            mouse_delta,
            cursor_pos: (self.current_mouse_pos.0 as f32, self.current_mouse_pos.1 as f32),
            
            // Забираем значения и сразу сбрасываем их для следующего кадра
            flashlight_toggled: std::mem::take(&mut self.flashlight_toggled),
            left_click_pressed: std::mem::take(&mut self.left_click_pressed),
            scroll_delta: std::mem::take(&mut self.scroll_delta),
        };
        state
    }
}