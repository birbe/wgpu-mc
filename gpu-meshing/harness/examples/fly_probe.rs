use gpu_meshing_harness::gpu_driven::{FlyCamera, FlyInput};
use glam::Vec3;

fn main() {
    let mut fly = FlyCamera::from_view(Vec3::new(0.0, 1.0, 3.0), Vec3::ZERO, FlyCamera::DEFAULT_SPEED);
    println!("start pos={:?} speed={:.1} yaw={:.3} pitch={:.3}", fly.position, fly.speed, fly.yaw, fly.pitch);
    let forward = FlyInput { forward: 1.0, strafe: 0.0, up: 0.0 };
    for _ in 0..60 { fly.step(1.0 / 60.0, forward); }
    println!("after 1s forward pos={:?} speed={:.1}", fly.position, fly.speed);
    fly.scroll_speed(3.0);
    println!("after scroll +3 speed={:.2}", fly.speed);
    fly.scroll_speed(-10.0);
    println!("after scroll -10 speed={:.2}", fly.speed);
    fly.look(100.0, -50.0);
    println!("after look yaw={:.3} pitch={:.3} forward={:?}", fly.yaw, fly.pitch, fly.forward());
}
