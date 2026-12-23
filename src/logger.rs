use std::fs::{self, File};
use std::io::Write;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

// Глобальное хранилище для файла лога.
// Mutex (взаимное исключение) нужен, чтобы разные потоки (из rayon) не перемешали текст при одновременной записи.
static LOG_FILE: Mutex<Option<File>> = Mutex::new(None);

pub fn init() {
    // Создаем папку logs, если её еще нет
    let _ = fs::create_dir_all("logs");

    // Получаем количество секунд с 1970 года для уникального имени файла при каждом запуске
    let timestamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs();

    let filename = format!("logs/run_{}.log", timestamp);

    if let Ok(file) = File::create(&filename) {
        // Блокируем мьютекс и сохраняем открытый файл
        if let Ok(mut guard) = LOG_FILE.lock() {
            *guard = Some(file);
        }
    }

    // Перехватываем паники (аварийные ошибки), чтобы записать их в лог перед закрытием окна
    std::panic::set_hook(Box::new(|panic_info| {
        log(&format!("CRITICAL PANIC: {}", panic_info));
    }));

    log(&format!("=== Лог инициализирован: {} ===", filename));
}

pub fn log(message: &str) {
    // Вычисляем миллисекунды с начала эпохи для отметки времени внутри строки
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();

    if let Ok(mut guard) = LOG_FILE.lock() {
        if let Some(file) = guard.as_mut() {
            // writeln! работает как println!, но пишет в файл
            let _ = writeln!(file, "[{}] {}", millis, message);
            let _ = file.flush(); // Сразу сбрасываем буфер на диск, чтобы текст не пропал при вылете
        }
    }
}
