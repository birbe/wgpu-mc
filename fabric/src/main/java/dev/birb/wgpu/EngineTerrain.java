package dev.birb.wgpu;

import dev.birb.wgpu.backend.WgpuRenderPass;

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
        WgpuRenderPass pass = WgpuRenderPass.current();
        if (pass != null) {
            pass.renderEngine();
        }
    }
}
