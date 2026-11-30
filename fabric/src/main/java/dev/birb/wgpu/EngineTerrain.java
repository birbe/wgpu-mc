package dev.birb.wgpu;

import dev.birb.wgpu.backend.WgpuDevice;
import dev.birb.wgpu.backend.WgpuRenderPass;
import dev.birb.wm.WM;
import net.minecraft.client.Minecraft;

/**
 * Toggles between Minecraft's own terrain path and the wgpu-mc terrain path
 * while the engine is being brought back up.
 */
public final class EngineTerrain {
    private static volatile boolean enabled;

    /**
     * Section (16-block) coordinates of the camera used to build this frame's
     * view matrix. The section offsets fed to the engine must use the same
     * sample: {@code player.chunkPosition()} is the tick position, which can be
     * on the other side of a chunk boundary while the interpolated render
     * camera is not, producing a one-frame jump when crossing.
     */
    private static int cameraSectionX;
    private static int cameraSectionZ;
    private static boolean haveCameraSection;

    private EngineTerrain() {
    }

    public static boolean enabled() {
        return enabled;
    }

    public static void setEnabled(boolean value) {
        enabled = value;
        WgpuMcMod.LOGGER.info("wgpu-mc terrain renderer {}", value ? "enabled" : "disabled");
    }

    public static void toggle() {
        if (!enabled && !WM.engine_terrain_available()) {
            WgpuMcMod.LOGGER.warn(
                    "engine terrain pipeline is unavailable; staying on Minecraft terrain"
            );
            return;
        }
        setEnabled(!enabled);
    }

    public static void setCameraSection(int sectionX, int sectionZ) {
        cameraSectionX = sectionX;
        cameraSectionZ = sectionZ;
        haveCameraSection = true;
    }

    public static void renderIfEnabled() {
        if (!enabled) {
            return;
        }

        Minecraft minecraft = Minecraft.getInstance();
        WgpuDevice device = WgpuDevice.getInstance();
        if (device != null && haveCameraSection) {
            device.updateScene(
                    cameraSectionX,
                    cameraSectionZ,
                    minecraft.options.renderDistance().get()
            );
        }

        WgpuRenderPass pass = WgpuRenderPass.current();
        if (pass != null) {
            pass.renderEngine();
        }
    }
}
