package dev.birb.wgpu.mixin.render;

import com.mojang.renderpearl.api.commands.RenderPass;
import dev.birb.wgpu.EngineTerrain;
import dev.birb.wm.WM;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.chunk.ChunkSectionsToRender;
import net.minecraft.client.renderer.feature.FeatureRenderDispatcher;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import org.joml.Matrix4f;

import java.lang.foreign.MemorySegment;

@Mixin(LevelRenderer.class)
public class LevelRendererMixin {

    private static boolean wgpu$loggedMatrices;
    /** Engine terrain may only draw once a usable projection has been uploaded. */
    private static boolean wgpu$matricesValid;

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
            Matrix4f p = cameraState.projectionMatrix;
            // During the load transition the projection can be degenerate
            // (infinite scale). Uploading it makes the engine terrain project
            // to garbage, so skip the whole set until it is sane again.
            boolean finite = Float.isFinite(p.m00()) && Float.isFinite(p.m11())
                    && Float.isFinite(p.m22()) && Float.isFinite(p.m32())
                    && p.m00() != 0.0f && p.m11() != 0.0f;
            wgpu$matricesValid = finite;
            if (finite) {
                float[] projection = new float[16];
                p.get(projection);
                // Mirror `preprocessing.rs`: OpenGL clip space -> WGPU clip
                // space (y = -y, z = 0.5*z + 0.5*w). Host GLSL pipelines get
                // this injected per shader; the engine's native WGSL does not,
                // so apply it to the projection the engine uses.
                for (int column = 0; column < 4; column++) {
                    int base = column * 4;
                    projection[base + 1] = -projection[base + 1];
                    projection[base + 2] =
                            0.5f * (projection[base + 2] + projection[base + 3]);
                }
                WM.set_matrix(0, MemorySegment.ofArray(projection), projection.length);
            } else if (!wgpu$loggedMatrices) {
                wgpu$loggedMatrices = true;
                org.slf4j.LoggerFactory.getLogger("electrum").warn(
                        "wgpu-mc: degenerate projection at load (m00={} m11={} m22={}), deferring engine terrain",
                        p.m00(), p.m11(), p.m22()
                );
            }
        } else {
            wgpu$matricesValid = false;
        }
        if (wgpu$matricesValid && cameraState.viewRotationMatrix != null) {
            // The engine shader builds `world_pos` from a section position that
            // is relative to the camera's section, i.e. it is already in a frame
            // anchored at the camera section's origin. The view transform only
            // needs to remove the camera's offset *inside* that section (and its
            // absolute Y, since section Y is not camera-relative).
            // A view matrix is rotation * translate(-eye): the translation has to
            // be applied in world space, i.e. post-multiplied. `translate` before
            // `mul(rotation)` would subtract the eye offset in view space, which
            // makes the world swing around as the camera rotates.
            Matrix4f viewMatrix = new Matrix4f(cameraState.viewRotationMatrix);
            if (cameraState.pos != null && cameraState.blockPos != null) {
                int sectionBlockX = cameraState.blockPos.getX() & ~15;
                int sectionBlockZ = cameraState.blockPos.getZ() & ~15;
                // The engine's section offsets must come from this same camera
                // sample (not the tick position), or crossing a chunk boundary
                // can produce a one-frame 16-block jump.
                EngineTerrain.setCameraSection(sectionBlockX >> 4, sectionBlockZ >> 4);
                viewMatrix.translate(
                        (float) -(cameraState.pos.x - sectionBlockX),
                        (float) -cameraState.pos.y,
                        (float) -(cameraState.pos.z - sectionBlockZ)
                );
            }
            float[] view = new float[16];
            viewMatrix.get(view);
            WM.set_matrix(2, MemorySegment.ofArray(view), view.length);
        }
        float[] identity = new float[16];
        new Matrix4f().get(identity);
        WM.set_matrix(3, MemorySegment.ofArray(identity), identity.length);

        // Matrices are uploaded; build the Hi-Z depth prepass while no render
        // pass is open yet. The cull results are consumed in `executeSolid`.
        if (wgpu$matricesValid) {
            EngineTerrain.prepareOcclusion();
        }

        if (!wgpu$loggedMatrices && cameraState.projectionMatrix != null) {
            wgpu$loggedMatrices = true;
            Matrix4f p = cameraState.projectionMatrix;
            org.slf4j.LoggerFactory.getLogger("electrum").info(
                    "wgpu-mc matrices: proj m00={} m11={} m22={} m32={} eye=({},{},{}) yaw={} pitch={}",
                    p.m00(), p.m11(), p.m22(), p.m32(),
                    cameraState.pos == null ? 0 : cameraState.pos.x,
                    cameraState.pos == null ? 0 : cameraState.pos.y,
                    cameraState.pos == null ? 0 : cameraState.pos.z,
                    cameraState.yRot,
                    cameraState.xRot
            );
        }
    }

    @Inject(method = "executeSolid", at = @At("HEAD"), cancellable = true)
    private void wgpu$executeSolid(
            ChunkSectionsToRender chunkSectionsToRender,
            FeatureRenderDispatcher.PreparedFrame featureFrame,
            RenderPass renderPass,
            CallbackInfo ci
    ) {
        if (!wgpu$matricesValid) {
            // Matrices are degenerate during the load transition.
            return;
        }

        // The engine draws all terrain layers here. Do not cancel the method:
        // `ChunkSectionsToRenderMixin` skips only the vanilla terrain group,
        // while `featureFrame.executeSolid` still draws entities and block
        // entities into the same pass.
        EngineTerrain.renderIfEnabled();
    }
}
