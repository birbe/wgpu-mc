package dev.birb.wgpu;

import dev.birb.wgpu.backend.WgpuDevice;
import dev.birb.wgpu.backend.WgpuRenderPass;
import net.minecraft.client.Minecraft;

/**
 * Toggles between Minecraft's own terrain path and the wgpu-mc terrain path
 * while the engine is being brought back up.
 */
public final class EngineTerrain {
    private static volatile boolean enabled;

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
        setEnabled(!enabled);
    }

    public static void renderIfEnabled() {
        if (!enabled) {
            return;
        }

        Minecraft minecraft = Minecraft.getInstance();
        WgpuDevice device = WgpuDevice.getInstance();
        if (device != null && minecraft.player != null) {
            var chunk = minecraft.player.chunkPosition();
            device.updateScene(chunk.x(), chunk.z(), minecraft.options.renderDistance().get());
        }

        WgpuRenderPass pass = WgpuRenderPass.current();
        if (pass != null) {
            pass.renderEngine();
        }
    }
}
