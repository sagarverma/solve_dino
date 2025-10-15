use crate::Game;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
pub struct GameState {
    pub frame: Vec<u8>,  // Flattened RGB pixel data
    pub reward: f32,
    pub score: u32,
    pub game_over: bool,
    pub distance: u32,
    pub obstacles_cleared: u32,
}

#[derive(Serialize, Deserialize)]
pub struct Action {
    pub action: String,  // "noop" or "jump"
}

impl GameState {
    pub fn from_game(game: &Game, buffer: &[u32], width: u32, height: u32) -> Self {
        // Convert u32 buffer to RGB bytes (downsampled to 84x84)
        let frame = Self::downsample_frame(buffer, width, height, 84, 84);
        
        // Calculate reward
        let reward = Self::calculate_reward(game);
        
        GameState {
            frame,
            reward,
            score: game.score,
            game_over: game.game_over,
            distance: (game.speed * 10.0) as u32,  // Approximate distance
            obstacles_cleared: game.obstacles.len() as u32,
        }
    }
    
    fn downsample_frame(buffer: &[u32], src_width: u32, src_height: u32, dst_width: usize, dst_height: usize) -> Vec<u8> {
        let mut result = Vec::with_capacity(dst_width * dst_height * 3);
        
        let x_ratio = src_width as f32 / dst_width as f32;
        let y_ratio = src_height as f32 / dst_height as f32;
        
        for y in 0..dst_height {
            for x in 0..dst_width {
                let src_x = (x as f32 * x_ratio) as u32;
                let src_y = (y as f32 * y_ratio) as u32;
                
                if src_x < src_width && src_y < src_height {
                    let idx = (src_y * src_width + src_x) as usize;
                    if idx < buffer.len() {
                        let pixel = buffer[idx];
                        // Extract RGB from 0xRRGGBB format
                        result.push(((pixel >> 16) & 0xFF) as u8);  // R
                        result.push(((pixel >> 8) & 0xFF) as u8);   // G
                        result.push((pixel & 0xFF) as u8);          // B
                    } else {
                        result.extend_from_slice(&[247, 247, 247]); // Background color
                    }
                } else {
                    result.extend_from_slice(&[247, 247, 247]); // Background color
                }
            }
        }
        
        result
    }
    
    fn calculate_reward(game: &Game) -> f32 {
        if game.game_over {
            -200.0  // Even stronger penalty for dying
        } else {
            // Enhanced reward structure for better learning:
            // 1. Base survival reward (encourages staying alive)
            // 2. Distance-based reward (encourages going further)
            // 3. Speed bonus (encourages faster gameplay)
            // 4. Obstacle avoidance bonus (encourages smart jumping)
            let base_reward = 1.0;  // Higher base reward for staying alive
            let distance_reward = game.score as f32 * 0.1;  // 0.1 per point (10x higher)
            let speed_bonus = (game.speed - 6.0) * 2.0;  // 2.0 per speed unit (4x higher)
            
            // Bonus for surviving longer (encourages endurance)
            let survival_bonus = if game.score > 100 { 10.0 } else { 0.0 };
            
            base_reward + distance_reward + speed_bonus + survival_bonus
        }
    }
}

