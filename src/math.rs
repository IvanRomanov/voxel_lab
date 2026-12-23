use std::ops::{Add, Mul, Sub};

// #[derive(...)] просит компилятор автоматически сгенерировать базовое поведение:
// Copy и Clone позволяют легко копировать структуру (как обычные числа),
// а Debug — выводить её в консоль через {:?}
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct Vec3 {
    pub x: f32, // f32 — стандартное 32-битное число с плавающей точкой для 3D-графики
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    // Конструктор (в Rust принято называть его просто new)
    pub fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    // Длина вектора (теорема Пифагора в 3D)
    pub fn length(&self) -> f32 {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    // Нормализация: делаем длину вектора равной 1.0, сохраняя направление.
    // Это критически важно для лучей и освещения!
    pub fn normalize(&self) -> Self {
        let len = self.length();
        if len > 0.0 {
            Self::new(self.x / len, self.y / len, self.z / len)
        } else {
            *self
        }
    }

    // Покомпонентный минимум и максимум (пригодится для поиска пересечения с кубом)
    pub fn min(&self, other: Self) -> Self {
        Self::new(self.x.min(other.x), self.y.min(other.y), self.z.min(other.z))
    }

    pub fn max(&self, other: Self) -> Self {
        Self::new(self.x.max(other.x), self.y.max(other.y), self.z.max(other.z))
    }

}

// --- Перегрузка операторов (+, -, *) через встроенные трейты Rust ---

// Сложение: vec_a + vec_b
impl Add for Vec3 {
    type Output = Self;
    fn add(self, other: Self) -> Self {
        Self::new(self.x + other.x, self.y + other.y, self.z + other.z)
    }
}

// Вычитание: vec_a - vec_b
impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, other: Self) -> Self {
        Self::new(self.x - other.x, self.y - other.y, self.z - other.z)
    }
}

// Умножение вектора на число: vec * 2.5
impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, scalar: f32) -> Self {
        Self::new(self.x * scalar, self.y * scalar, self.z * scalar)
    }
}

// Структура Луча
#[derive(Debug, Copy, Clone)]
pub struct Ray {
    pub origin: Vec3,    // Откуда вылетает луч (позиция камеры)
    pub direction: Vec3, // Куда летит (нормализованный вектор)
}

impl Ray {
    pub fn new(origin: Vec3, direction: Vec3) -> Self {
        Self {
            origin,
            direction: direction.normalize(),
        }
    }

    // Точка на луче на расстоянии t от старта: P(t) = origin + direction * t
    pub fn at(&self, t: f32) -> Vec3 {
        self.origin + self.direction * t
    }
}
