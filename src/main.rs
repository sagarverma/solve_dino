use minifb::{Key, Window, WindowOptions};
use rand::Rng;
use std::time::{Duration, Instant};
use std::io::{self, BufRead, Write};

mod api;
use api::{GameState as ApiGameState, Action};

// Game constants (from original JS)
const WIDTH: u32 = 800;
const HEIGHT: u32 = 200;
const FPS: u64 = 60;
const FRAME_DURATION: Duration = Duration::from_millis(1000 / FPS);

// Physics constants
const GRAVITY: f32 = 0.6;
const INITIAL_JUMP_VELOCITY: f32 = -10.0;
const INITIAL_SPEED: f32 = 6.0;
const MAX_SPEED: f32 = 12.0;
const ACCELERATION: f32 = 0.001;

// Dino constants (exact from original game)
const DINO_WIDTH: f32 = 44.0;  // Original sprite width
const DINO_HEIGHT: f32 = 47.0; // Original sprite height
const DINO_START_X: f32 = 50.0;
const GROUND_Y: f32 = HEIGHT as f32 - 10.0; // Match original ground position

// Obstacle constants (from original game)
const CACTUS_SMALL_WIDTH: f32 = 17.0;
const CACTUS_SMALL_HEIGHT: f32 = 35.0;
const CACTUS_LARGE_WIDTH: f32 = 25.0;
const CACTUS_LARGE_HEIGHT: f32 = 50.0;
const PTERODACTYL_WIDTH: f32 = 46.0;
const PTERODACTYL_HEIGHT: f32 = 40.0;
const MIN_OBSTACLE_GAP: f32 = 200.0;
const MAX_OBSTACLE_GAP: f32 = 500.0;

// Colors (in 0xRRGGBB format)
const COLOR_BG: u32 = 0xF7F7F7; // Light gray
const COLOR_DINO: u32 = 0x535353; // Dark gray
const COLOR_OBSTACLE: u32 = 0x535353; // Dark gray
const COLOR_GROUND: u32 = 0xC8C8C8; // Medium gray
const COLOR_TEXT: u32 = 0x535353; // Dark gray
const COLOR_DINO_DEAD: u32 = 0xFF0000; // Red
const COLOR_DINO_EYE: u32 = 0xFFFFFF; // White

#[derive(Debug, Clone, Copy, PartialEq)]
enum DinoState {
    Running,
    Jumping,
    Dead,
}

struct Dino {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    velocity_y: f32,
    state: DinoState,
    ground_y: f32,
    anim_frame: u32, // For running animation
    anim_timer: f32,  // Timer for animation
}

impl Dino {
    fn new() -> Self {
        Self {
            x: DINO_START_X,
            y: GROUND_Y - DINO_HEIGHT,
            width: DINO_WIDTH,
            height: DINO_HEIGHT,
            velocity_y: 0.0,
            state: DinoState::Running,
            ground_y: GROUND_Y - DINO_HEIGHT,
            anim_frame: 0,
            anim_timer: 0.0,
        }
    }

    fn jump(&mut self) {
        if self.state == DinoState::Running {
            self.velocity_y = INITIAL_JUMP_VELOCITY;
            self.state = DinoState::Jumping;
        }
    }

    fn update(&mut self, delta_time: f32) {
        if self.state == DinoState::Dead {
            return;
        }

        if self.state == DinoState::Jumping {
            self.velocity_y += GRAVITY * delta_time;
            self.y += self.velocity_y * delta_time;

            // Check if landed
            if self.y >= self.ground_y {
                self.y = self.ground_y;
                self.velocity_y = 0.0;
                self.state = DinoState::Running;
            }
        }
        
        // Update running animation (12 FPS like original)
        if self.state == DinoState::Running {
            self.anim_timer += delta_time;
            if self.anim_timer >= 1000.0 / 12.0 { // ~83ms per frame
                self.anim_frame = (self.anim_frame + 1) % 2; // Alternate between 2 frames
                self.anim_timer = 0.0;
            }
        }
    }

    fn get_bounds(&self) -> (f32, f32, f32, f32) {
        (self.x, self.y, self.width, self.height)
    }
}

struct Obstacle {
    x: f32,
    y: f32,
    width: f32,
    height: f32,
    is_flying: bool,
    size: u32, // For cacti groups (1-3 cacti together)
    is_large: bool, // Large vs small cactus
}

impl Obstacle {
    fn new(x: f32, is_flying: bool) -> Self {
        let mut rng = rand::thread_rng();
        
        let (y, width, height, size, is_large) = if is_flying {
            // Pterodactyls can fly at different heights
            let height_variants = [50.0, 75.0, 95.0]; // Low (must jump), medium, high (can run under)
            let fly_height = height_variants[rng.gen_range(0..3)];
            (GROUND_Y - fly_height, PTERODACTYL_WIDTH, PTERODACTYL_HEIGHT, 1, false)
        } else {
            // Cacti can be small or large and appear in groups
            let is_large = rng.gen_bool(0.5);
            let (width, height) = if is_large {
                (CACTUS_LARGE_WIDTH, CACTUS_LARGE_HEIGHT)
            } else {
                (CACTUS_SMALL_WIDTH, CACTUS_SMALL_HEIGHT)
            };
            let group_size = rng.gen_range(1..=3); // 1-3 cacti together
            (GROUND_Y - height, width, height, group_size, is_large)
        };

        Self {
            x,
            y,
            width,
            height,
            is_flying,
            size,
            is_large,
        }
    }

    fn update(&mut self, speed: f32, delta_time: f32) {
        self.x -= speed * delta_time;
    }

    fn is_off_screen(&self) -> bool {
        let actual_width = if self.is_flying {
            self.width + 10.0
        } else {
            self.width * self.size as f32
        };
        self.x + actual_width < 0.0
    }

    fn get_bounds(&self) -> (f32, f32, f32, f32) {
        let actual_width = if self.is_flying {
            self.width + 10.0 // Pterodactyl is wider with wings
        } else {
            self.width * self.size as f32 // Cacti in groups
        };
        (self.x, self.y, actual_width, self.height)
    }
}

struct Game {
    dino: Dino,
    obstacles: Vec<Obstacle>,
    speed: f32,
    score: u32,
    high_score: u32,
    next_obstacle_distance: f32,
    game_over: bool,
}

impl Game {
    fn new() -> Self {
        Self {
            dino: Dino::new(),
            obstacles: Vec::new(),
            speed: INITIAL_SPEED,
            score: 0,
            high_score: 0,
            next_obstacle_distance: 300.0,
            game_over: false,
        }
    }

    fn reset(&mut self) {
        if self.score > self.high_score {
            self.high_score = self.score;
        }
        self.dino = Dino::new();
        self.obstacles.clear();
        self.speed = INITIAL_SPEED;
        self.score = 0;
        self.next_obstacle_distance = 300.0;
        self.game_over = false;
    }

    fn update(&mut self, delta_time: f32) {
        if self.game_over {
            return;
        }

        // Update dino
        self.dino.update(delta_time);

        // Increase speed over time
        if self.speed < MAX_SPEED {
            self.speed += ACCELERATION * delta_time;
        }

        // Update score - increase by 1 point per frame at base speed
        self.score += 1;

        // Spawn obstacles
        self.next_obstacle_distance -= self.speed * delta_time;
        if self.next_obstacle_distance <= 0.0 {
            let mut rng = rand::thread_rng();
            
            // Ensure valid gameplay: alternate between ground and air obstacles sometimes
            let is_flying = if let Some(last_obstacle) = self.obstacles.last() {
                // If last obstacle was a large cactus group, next one can be flying
                if !last_obstacle.is_flying && last_obstacle.size >= 2 {
                    rng.gen_bool(0.5)
                } else {
                    rng.gen_bool(0.3)
                }
            } else {
                false // First obstacle is always ground
            };
            
            self.obstacles.push(Obstacle::new(WIDTH as f32, is_flying));
            
            // Adjust gap based on speed - faster = larger gaps
            let speed_factor = (self.speed / INITIAL_SPEED).max(1.0);
            let min_gap = MIN_OBSTACLE_GAP * speed_factor;
            let max_gap = MAX_OBSTACLE_GAP * speed_factor;
            self.next_obstacle_distance = rng.gen_range(min_gap..max_gap);
        }

        // Update obstacles
        for obstacle in &mut self.obstacles {
            obstacle.update(self.speed, delta_time);
        }

        // Remove off-screen obstacles
        self.obstacles.retain(|o| !o.is_off_screen());

        // Check collisions
        self.check_collisions();
    }

    fn check_collisions(&mut self) {
        if self.dino.state == DinoState::Dead {
            return;
        }

        let (dx, dy, dw, dh) = self.dino.get_bounds();
        
        for obstacle in &self.obstacles {
            let (ox, oy, ow, oh) = obstacle.get_bounds();

            // Simple AABB collision detection with small margin
            if dx < ox + ow - 5.0
                && dx + dw > ox + 5.0
                && dy < oy + oh - 5.0
                && dy + dh > oy + 5.0
            {
                self.dino.state = DinoState::Dead;
                self.game_over = true;
                return;
            }
        }
    }

    fn jump(&mut self) {
        if self.game_over {
            self.reset();
        } else {
            self.dino.jump();
        }
    }
}

struct Renderer {
    buffer: Vec<u32>,
}

impl Renderer {
    fn new() -> Self {
        Self {
            buffer: vec![COLOR_BG; (WIDTH * HEIGHT) as usize],
        }
    }

    fn draw(&mut self, game: &Game) -> &[u32] {
        // Clear screen
        self.buffer.fill(COLOR_BG);

        // Draw ground line
        Self::draw_line(0, GROUND_Y as u32, WIDTH, 2, COLOR_GROUND, &mut self.buffer);

        // Draw dino with detailed shape
        let dino_color = if game.dino.state == DinoState::Dead {
            COLOR_DINO_DEAD
        } else {
            COLOR_DINO
        };
        Self::draw_dino(
            game.dino.x as u32, 
            game.dino.y as u32, 
            dino_color, 
            game.dino.state != DinoState::Dead,
            game.dino.anim_frame,
            game.dino.state == DinoState::Jumping,
            &mut self.buffer
        );

        // Draw obstacles with detailed shapes
        for obstacle in &game.obstacles {
            if obstacle.is_flying {
                Self::draw_pterodactyl(obstacle.x as u32, obstacle.y as u32, &mut self.buffer);
            } else {
                // Draw cacti in groups  
                let spacing = if obstacle.is_large { 28.0 } else { 20.0 };
                for i in 0..obstacle.size {
                    let offset_x = i as f32 * spacing;
                    Self::draw_cactus(
                        (obstacle.x + offset_x) as u32, 
                        obstacle.y as u32, 
                        obstacle.width as u32,
                        obstacle.height as u32,
                        obstacle.is_large,
                        &mut self.buffer
                    );
                }
            }
        }

        // Draw score
        Self::draw_text(&format!("Score: {}", game.score), 10, 10, &mut self.buffer);
        Self::draw_text(
            &format!("High: {}", game.high_score),
            10,
            25,
            &mut self.buffer,
        );

        // Draw game over text
        if game.game_over {
            Self::draw_text("GAME OVER", WIDTH / 2 - 45, HEIGHT / 2 - 10, &mut self.buffer);
            Self::draw_text("Press SPACE to restart", WIDTH / 2 - 90, HEIGHT / 2 + 10, &mut self.buffer);
        }

        &self.buffer
    }

    fn draw_dino(x: u32, y: u32, color: u32, alive: bool, anim_frame: u32, is_jumping: bool, buffer: &mut [u32]) {
        // More accurate T-Rex sprite (44x47 from original)
        
        // Tail
        Self::draw_rect(x, y + 25, 4, 6, color, buffer);
        Self::draw_rect(x + 4, y + 22, 4, 8, color, buffer);
        
        // Body
        Self::draw_rect(x + 8, y + 17, 18, 18, color, buffer);
        
        // Neck
        Self::draw_rect(x + 20, y + 10, 6, 12, color, buffer);
        
        // Head
        Self::draw_rect(x + 26, y + 5, 12, 12, color, buffer);
        // Snout
        Self::draw_rect(x + 36, y + 8, 6, 6, color, buffer);
        // Lower jaw
        Self::draw_rect(x + 30, y + 14, 8, 3, color, buffer);
        
        // Eye
        if alive {
            Self::draw_rect(x + 32, y + 8, 2, 2, COLOR_DINO_EYE, buffer);
        } else {
            // X eyes when dead
            Self::draw_rect(x + 31, y + 7, 4, 1, COLOR_BG, buffer);
            Self::draw_rect(x + 32, y + 6, 2, 4, COLOR_BG, buffer);
        }
        
        // Mouth detail
        Self::draw_rect(x + 38, y + 11, 1, 2, COLOR_BG, buffer);
        
        // Arms (tiny T-Rex arms!)
        Self::draw_rect(x + 22, y + 20, 3, 6, color, buffer);
        
        // Legs - animated when running
        if is_jumping {
            // Both legs together when jumping
            Self::draw_rect(x + 12, y + 35, 6, 12, color, buffer);
            Self::draw_rect(x + 20, y + 35, 6, 12, color, buffer);
        } else {
            // Alternating leg animation
            if anim_frame == 0 {
                // Left leg forward, right leg back
                Self::draw_rect(x + 12, y + 33, 6, 14, color, buffer);
                Self::draw_rect(x + 20, y + 37, 6, 10, color, buffer);
            } else {
                // Right leg forward, left leg back
                Self::draw_rect(x + 12, y + 37, 6, 10, color, buffer);
                Self::draw_rect(x + 20, y + 33, 6, 14, color, buffer);
            }
        }
    }
    
    fn draw_cactus(x: u32, y: u32, _width: u32, height: u32, is_large: bool, buffer: &mut [u32]) {
        if is_large {
            // Large cactus (closer to original sprite)
            // Main trunk
            Self::draw_rect(x + 6, y, 14, height, COLOR_OBSTACLE, buffer);
            
            // Left arm
            Self::draw_rect(x, y + 12, 10, 14, COLOR_OBSTACLE, buffer);
            // Right arm
            Self::draw_rect(x + 16, y + 20, 10, 14, COLOR_OBSTACLE, buffer);
            
            // Details/notches
            Self::draw_rect(x + 9, y + 5, 2, 2, COLOR_BG, buffer);
            Self::draw_rect(x + 13, y + 8, 2, 2, COLOR_BG, buffer);
            Self::draw_rect(x + 9, y + height - 8, 2, 2, COLOR_BG, buffer);
        } else {
            // Small cactus (closer to original sprite)
            // Main trunk
            Self::draw_rect(x + 4, y, 10, height, COLOR_OBSTACLE, buffer);
            
            // Left arm
            Self::draw_rect(x, y + 8, 8, 10, COLOR_OBSTACLE, buffer);
            
            // Details/notches
            Self::draw_rect(x + 6, y + 4, 2, 2, COLOR_BG, buffer);
            Self::draw_rect(x + 7, y + height - 6, 2, 2, COLOR_BG, buffer);
        }
    }
    
    fn draw_pterodactyl(x: u32, y: u32, buffer: &mut [u32]) {
        // Body
        Self::draw_rect(x + 5, y + 10, 15, 8, COLOR_OBSTACLE, buffer);
        
        // Head and beak
        Self::draw_rect(x + 18, y + 8, 8, 6, COLOR_OBSTACLE, buffer);
        Self::draw_rect(x + 24, y + 10, 6, 2, COLOR_OBSTACLE, buffer);
        
        // Eye
        Self::draw_rect(x + 22, y + 10, 2, 2, COLOR_DINO_EYE, buffer);
        
        // Wings - spread out
        Self::draw_rect(x, y + 12, 30, 3, COLOR_OBSTACLE, buffer);
        Self::draw_rect(x + 2, y + 8, 20, 2, COLOR_OBSTACLE, buffer);
        
        // Tail
        Self::draw_rect(x + 2, y + 15, 8, 2, COLOR_OBSTACLE, buffer);
        Self::draw_rect(x, y + 15, 4, 4, COLOR_OBSTACLE, buffer);
    }

    fn draw_rect(x: u32, y: u32, w: u32, h: u32, color: u32, buffer: &mut [u32]) {
        for py in y..(y + h).min(HEIGHT) {
            for px in x..(x + w).min(WIDTH) {
                let idx = (py * WIDTH + px) as usize;
                if idx < buffer.len() {
                    buffer[idx] = color;
                }
            }
        }
    }

    fn draw_line(x: u32, y: u32, w: u32, h: u32, color: u32, buffer: &mut [u32]) {
        Self::draw_rect(x, y, w, h, color, buffer);
    }

    fn draw_text(text: &str, x: u32, y: u32, buffer: &mut [u32]) {
        // Simple text rendering - each character is 8x8 pixels
        for (i, c) in text.chars().enumerate() {
            Self::draw_char(c, x + (i as u32 * 9), y, buffer);
        }
    }

    fn draw_char(c: char, x: u32, y: u32, buffer: &mut [u32]) {
        // Very basic 5x7 bitmap font for numbers and letters
        let pattern = get_char_pattern(c);
        for (row, &bits) in pattern.iter().enumerate() {
            for col in 0..5 {
                if bits & (1 << (4 - col)) != 0 {
                    let px = x + col;
                    let py = y + row as u32;
                    if px < WIDTH && py < HEIGHT {
                        let idx = (py * WIDTH + px) as usize;
                        if idx < buffer.len() {
                            buffer[idx] = COLOR_TEXT;
                        }
                    }
                }
            }
        }
    }
}

fn get_char_pattern(c: char) -> &'static [u8; 7] {
    match c {
        '0' => &[0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => &[0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => &[0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => &[0b11111, 0b00010, 0b00100, 0b00010, 0b00001, 0b10001, 0b01110],
        '4' => &[0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => &[0b11111, 0b10000, 0b11110, 0b00001, 0b00001, 0b10001, 0b01110],
        '6' => &[0b00110, 0b01000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => &[0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => &[0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => &[0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00010, 0b01100],
        'S' => &[0b01110, 0b10001, 0b10000, 0b01110, 0b00001, 0b10001, 0b01110],
        'c' => &[0b00000, 0b00000, 0b01110, 0b10000, 0b10000, 0b10001, 0b01110],
        'o' => &[0b00000, 0b00000, 0b01110, 0b10001, 0b10001, 0b10001, 0b01110],
        'r' => &[0b00000, 0b00000, 0b10110, 0b11001, 0b10000, 0b10000, 0b10000],
        'e' => &[0b00000, 0b00000, 0b01110, 0b10001, 0b11111, 0b10000, 0b01110],
        ':' => &[0b00000, 0b00000, 0b01100, 0b01100, 0b00000, 0b01100, 0b01100],
        ' ' => &[0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000],
        'H' => &[0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'i' => &[0b00000, 0b00100, 0b00000, 0b01100, 0b00100, 0b00100, 0b01110],
        'g' => &[0b00000, 0b00000, 0b01111, 0b10001, 0b01111, 0b00001, 0b01110],
        'h' => &[0b10000, 0b10000, 0b10110, 0b11001, 0b10001, 0b10001, 0b10001],
        'G' => &[0b01110, 0b10001, 0b10000, 0b10011, 0b10001, 0b10001, 0b01110],
        'A' => &[0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'M' => &[0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'E' => &[0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'O' => &[0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => &[0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'R' => &[0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'P' => &[0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        's' => &[0b00000, 0b00000, 0b01110, 0b10000, 0b01110, 0b00001, 0b11110],
        't' => &[0b00100, 0b00100, 0b01110, 0b00100, 0b00100, 0b00100, 0b00010],
        'a' => &[0b00000, 0b00000, 0b01110, 0b00001, 0b01111, 0b10001, 0b01111],
        _ => &[0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000, 0b00000],
    }
}

fn main() {
    // Check for command line arguments
    let args: Vec<String> = std::env::args().collect();
    
    if args.contains(&"--headless".to_string()) && args.contains(&"--api".to_string()) {
        run_headless_api();
        return;
    }
    
    run_gui();
}

fn run_headless_api() {
    let mut game = Game::new();
    let mut renderer = Renderer::new();
    let mut last_update = Instant::now();
    
    // Send initial state
    let state = ApiGameState::from_game(&game, &renderer.buffer, WIDTH, HEIGHT);
    println!("{}", serde_json::to_string(&state).unwrap());
    io::stdout().flush().unwrap();
    
    // Main loop - read actions from stdin
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        if let Ok(line) = line {
            // Parse action
            if let Ok(action) = serde_json::from_str::<Action>(&line) {
                // Execute action
                if action.action == "jump" {
                    game.jump();
                }
                // "noop" does nothing
                
                // Update game state (simulate one frame)
                let now = Instant::now();
                let elapsed = now.duration_since(last_update);
                let delta_time = elapsed.as_secs_f32() * 60.0;  // 60 FPS
                
                game.update(delta_time);
                
                // Render frame
                renderer.draw(&game);
                
                // Send new state
                let state = ApiGameState::from_game(&game, &renderer.buffer, WIDTH, HEIGHT);
                println!("{}", serde_json::to_string(&state).unwrap());
                io::stdout().flush().unwrap();
                
                last_update = now;
                
                // Reset if game over
                if game.game_over {
                    game.reset();
                }
            }
        }
    }
}

fn run_gui() {
    let mut window = Window::new(
        "T-Rex Dino Game - Pure Rust",
        WIDTH as usize,
        HEIGHT as usize,
        WindowOptions::default(),
    )
    .expect("Unable to create window");

    // Limit to max 60 fps update rate
    window.set_target_fps(60);

    let mut game = Game::new();
    let mut renderer = Renderer::new();
    let mut last_update = Instant::now();

    while window.is_open() && !window.is_key_down(Key::Escape) {
        let now = Instant::now();
        let elapsed = now.duration_since(last_update);

        if elapsed >= FRAME_DURATION {
            let delta_time = elapsed.as_secs_f32() * FPS as f32;

            // Handle input
            if window.is_key_pressed(Key::Space, minifb::KeyRepeat::No)
                || window.is_key_pressed(Key::Up, minifb::KeyRepeat::No)
            {
                game.jump();
            }

            // Update game state
            game.update(delta_time);

            // Draw
            let buffer = renderer.draw(&game);
            
            // Update window with our buffer
            window
                .update_with_buffer(buffer, WIDTH as usize, HEIGHT as usize)
                .expect("Failed to update window");

            last_update = now;
        }
    }
}
