package dev.birb.wgpu;

import dev.birb.wgpu.backend.WgpuDevice;
import dev.birb.wgpu.backend.WgpuRenderPass;
import net.minecraft.client.Minecraft;

/**
 * The engine is now the only terrain renderer. Minecraft's chunk compiler still
 * runs (it is what feeds section data to the engine), but its CPU vertex
 * building is cancelled by {@code SectionCompilerMixin}.
 */
public final class EngineTerrain {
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
        return true;
    }

    public static void setCameraSection(int sectionX, int sectionZ) {
        cameraSectionX = sectionX;
        cameraSectionZ = sectionZ;
        haveCameraSection = true;
    }

    /**
     * Run the Hi-Z depth prepass for the frame that is about to be recorded.
     * Must be called before Minecraft opens its main render pass;
     * {@code executeSolid} is too late.
     */
    public static void prepareOcclusion() {
        WgpuDevice device = WgpuDevice.getInstance();
        if (device == null) {
            return;
        }
        var scene = device.getScene();
        if (scene == null || scene.address() == 0L) {
            return;
        }
        Minecraft minecraft = Minecraft.getInstance();
        if (minecraft.level != null) {
            float animationTime = minecraft.level.getGameTime()
                    + minecraft.getDeltaTracker().getGameTimeDeltaPartialTick(false);
            dev.birb.wm.WM.set_animation_time(scene, animationTime);
        }
        // The prepass must use the same camera section as the matrices that
        // were just uploaded; `renderIfEnabled` used to be the first place
        // that pushed this, which is a frame too late for the prepass.
        if (haveCameraSection) {
            device.updateScene(
                    cameraSectionX,
                    cameraSectionZ,
                    minecraft.options.renderDistance().get()
            );
        }
        // Uploads (matrices/uniforms) must land before the prepass reads them.
        var encoder = device.getCommandEncoder();
        if (encoder != null) {
            encoder.flushUploads();
        }
        dev.birb.wm.WM.prepare_occlusion(device.getWm(), scene);
    }

    public static void renderIfEnabled() {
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
