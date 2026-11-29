package dev.birb.wgpu.mixin.render;

import com.mojang.renderpearl.api.commands.RenderPass;
import dev.birb.wgpu.EngineTerrain;
import dev.birb.wgpu.rust.WgpuNative;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.chunk.ChunkSectionsToRender;
import net.minecraft.client.renderer.feature.FeatureRenderDispatcher;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import org.joml.Matrix4f;

@Mixin(LevelRenderer.class)
public class LevelRendererMixin {

    @Inject(method = "render", at = @At("HEAD"))
    private void wgpu$uploadMatrices(
            com.mojang.blaze3d.resource.GraphicsResourceAllocator resourceAllocator,
            boolean renderOutline,
            CameraRenderState cameraState,
            com.mojang.renderpearl.api.buffers.GpuBufferSlice terrainFog,
            org.joml.Vector4f fogColor,
            boolean shouldRenderSky,
            boolean consistentDepthRequired,
            CallbackInfo ci
    ) {
        if (cameraState == null) {
            return;
        }
        if (cameraState.projectionMatrix != null) {
            float[] projection = new float[16];
            cameraState.projectionMatrix.get(projection);
            WgpuNative.setMatrix(0, projection);
        }
        if (cameraState.viewRotationMatrix != null) {
            float[] view = new float[16];
            cameraState.viewRotationMatrix.get(view);
            WgpuNative.setMatrix(2, view);
        }
        float[] identity = new float[16];
        new Matrix4f().get(identity);
        WgpuNative.setMatrix(3, identity);
    }

    @Inject(method = "executeSolid", at = @At("HEAD"), cancellable = true)
    private void wgpu$executeSolid(
            ChunkSectionsToRender chunkSectionsToRender,
            FeatureRenderDispatcher.PreparedFrame featureFrame,
            RenderPass renderPass,
            CallbackInfo ci
    ) {
        if (!EngineTerrain.enabled()) {
            return;
        }

        EngineTerrain.renderIfEnabled();
        // Keep entity/block-entity features in this pass; only terrain is replaced.
        featureFrame.executeSolid(renderPass);
        ci.cancel();
    }
}
