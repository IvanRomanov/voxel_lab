use crate::input::InputState;
use crate::math::{Ray, Vec3};

pub struct Camera {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub speed: f32,
    pub flashlight_on: bool,
}

impl Camera {
    pub fn new(pos: Vec3, yaw: f32, pitch: f32) -> Self {
        Self {
            pos,
            yaw,
            pitch,
            speed: 1.2,
            flashlight_on: true,
        }
    }

    pub fn basis(&self) -> (Vec3, Vec3, Vec3) {
        let forward = Vec3::new(
            self.yaw.cos() * self.pitch.cos(),
            self.pitch.sin(),
            self.yaw.sin() * self.pitch.cos(),
        ).normalize();
        
        let world_up = Vec3::new(0.0, 1.0, 0.0);
        let right = Vec3::new(
            forward.y * world_up.z - forward.z * world_up.y,
            forward.z * world_up.x - forward.x * world_up.z,
            forward.x * world_up.y - forward.y * world_up.x,
        ).normalize();
        
        let up = Vec3::new(
            right.y * forward.z - right.z * forward.y,
            right.z * forward.x - right.x * forward.z,
            right.x * forward.y - right.y * forward.x,
        ).normalize();
        
        (forward, right, up)
    }

    pub fn update(&mut self, dt: f32, input: &InputState) {
        let safe_dt = dt.min(0.05);
        let (forward, right, _) = self.basis();
        let mut velocity = Vec3::new(0.0, 0.0, 0.0);

        if input.move_forward { velocity = velocity + forward; }
        if input.move_backward { velocity = velocity - forward; }
        if input.move_right { velocity = velocity + right; }
        if input.move_left { velocity = velocity - right; }
        if input.move_up { velocity.y += 1.0; }
        if input.move_down { velocity.y -= 1.0; }

        let speed_mult = if input.speed_up { 3.0 } else if input.slow_down { 0.25 } else { 1.0 };

        if velocity.length() > 0.0 {
            self.pos = self.pos + velocity.normalize() * (self.speed * speed_mult * safe_dt);
        }

        if input.is_rotating {
            let sensitivity = 0.003;
            self.yaw += input.mouse_delta.0 * sensitivity;
            self.pitch = (self.pitch - input.mouse_delta.1 * sensitivity).clamp(-1.55, 1.55);
        }
    }

    pub fn adjust_speed(&mut self, delta: f32) {
        if delta > 0.0 {
            self.speed = (self.speed * 1.25).min(15.0);
        } else if delta < 0.0 {
            self.speed = (self.speed / 1.25).max(0.1);
        }
    }

    pub fn ray_for_pixel(&self, px: f32, py: f32, width: f32, height: f32) -> Ray {
        let aspect = width / height;
        let u = ((px / width) * 2.0 - 1.0) * aspect;
        let v = 1.0 - (py / height) * 2.0;
        let (forward, right, up) = self.basis();
        let raw_dir = forward + right * u * 0.7 + up * v * 0.7;
        Ray::new(self.pos, raw_dir.normalize()) // Критически важно для масштаба 1 см
    }
}