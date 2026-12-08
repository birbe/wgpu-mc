package dev.birb.wgpu.mixin.render;

import com.mojang.blaze3d.vertex.PoseStack;
import com.mojang.math.Axis;
import com.mojang.renderpearl.api.commands.RenderPass;
import dev.birb.wgpu.EngineTerrain;
import dev.birb.wgpu.backend.WmNative;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.chunk.ChunkSectionsToRender;
import net.minecraft.client.renderer.feature.FeatureRenderDispatcher;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;
import net.minecraft.client.renderer.state.GameRenderState;
import net.minecraft.client.renderer.state.OptionsRenderState;
import net.minecraft.client.renderer.state.level.CameraEntityRenderState;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.client.renderer.state.level.PlayerRenderState;
import net.minecraft.util.Mth;
import org.joml.Matrix4f;
import org.joml.Vector3f;

@Mixin(LevelRenderer.class)
public class LevelRendererMixin {

    private static boolean wgpu$loggedMatrices;
    /**
     * NeoForge adds {@code preventFlinch} to the camera entity state for damage
     * types tagged {@code neoforge:no_flinch}. The common module also builds
     * against Fabric, where the field does not exist.
     */
    private static final java.lang.reflect.Field wgpu$preventFlinchField =
            wgpu$findPreventFlinch();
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
            // The engine's terrain is drawn with its own matrices, but vanilla
            // applies view bobbing, damage tilt and the portal/nausea spin to
            // the level projection before drawing entities, block entities and
            // the hand. Apply the same screen-space effects here or the engine
            // terrain stays level while those components tilt.
            Matrix4f p = new Matrix4f(cameraState.projectionMatrix);
            wgpu$applyCameraEffects(p, cameraState);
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
                WmNative.setMatrix(0, projection);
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
            WmNative.setMatrix(2, view);
        }
        float[] identity = new float[16];
        new Matrix4f().get(identity);
        WmNative.setMatrix(3, identity);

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

    private static java.lang.reflect.Field wgpu$findPreventFlinch() {
        try {
            return CameraEntityRenderState.class.getField("preventFlinch");
        } catch (Throwable ignored) {
            return null;
        }
    }

    private static boolean wgpu$preventFlinch(CameraRenderState cameraState) {
        if (wgpu$preventFlinchField == null) {
            return false;
        }
        try {
            return wgpu$preventFlinchField.getBoolean(cameraState.entityRenderState);
        } catch (Throwable ignored) {
            return false;
        }
    }

    /** Mirrors {@code GameRenderer.bobHurt} for the engine's level projection. */
    private static void wgpu$bobHurt(CameraRenderState cameraState, PoseStack poseStack, double damageTiltStrength) {
        if (!cameraState.entityRenderState.isLiving) {
            return;
        }

        float hurt = cameraState.entityRenderState.hurtTime;
        if (cameraState.entityRenderState.isDeadOrDying) {
            float duration = Math.min(cameraState.entityRenderState.deathTime, 20.0F);
            poseStack.rotateDegrees(Axis.ZP, 40.0F - 8000.0F / (duration + 200.0F));
        }

        if (hurt < 0.0F || wgpu$preventFlinch(cameraState)) {
            return;
        }

        hurt /= cameraState.entityRenderState.hurtDuration;
        hurt = Mth.sin(hurt * hurt * hurt * hurt * (float) Math.PI);
        float hurtDir = cameraState.entityRenderState.hurtDir;
        poseStack.rotateDegrees(Axis.YP, -hurtDir);
        poseStack.rotateDegrees(Axis.ZP, (float) (-hurt * 14.0 * damageTiltStrength));
        poseStack.rotateDegrees(Axis.YP, hurtDir);
    }

    /** Mirrors {@code GameRenderer.bobView} for the engine's level projection. */
    private static void wgpu$bobView(CameraRenderState cameraState, PoseStack poseStack) {
        if (!cameraState.entityRenderState.isPlayer) {
            return;
        }

        float walk = cameraState.entityRenderState.backwardsInterpolatedWalkDistance;
        float bob = cameraState.entityRenderState.bob;
        poseStack.translate(
                Mth.sin(walk * (float) Math.PI) * bob * 0.5F,
                -Math.abs(Mth.cos(walk * (float) Math.PI) * bob),
                0.0F
        );
        poseStack.rotateDegrees(Axis.ZP, Mth.sin(walk * (float) Math.PI) * bob * 3.0F);
        poseStack.rotateDegrees(Axis.XP, Math.abs(Mth.cos(walk * (float) Math.PI - 0.2F) * bob) * 5.0F);
    }

    private static void wgpu$applyCameraEffects(Matrix4f projection, CameraRenderState cameraState) {
        GameRenderState game = Minecraft.getInstance().gameRenderer.gameRenderState();
        OptionsRenderState options = game.optionsRenderState;

        PoseStack bob = new PoseStack();
        wgpu$bobHurt(cameraState, bob, options.damageTiltStrength);
        if (options.bobView) {
            wgpu$bobView(cameraState, bob);
        }
        projection.mul(bob.last().pose());

        PlayerRenderState player = game.levelRenderState.playerRenderState;
        float spinning = Math.max(player.portalEffectIntensity, player.nauseaEffectIntensity)
                * (options.screenEffectScale * options.screenEffectScale);
        if (spinning > 0.0F) {
            float skew = 5.0F / (spinning * spinning + 5.0F) - spinning * 0.04F;
            skew *= skew;
            Vector3f axis = new Vector3f(0.0F, Mth.SQRT_OF_TWO / 2.0F, Mth.SQRT_OF_TWO / 2.0F);
            float angle = player.spinningEffectAngle * (float) (Math.PI / 180.0);
            projection.rotate(angle, axis);
            projection.scale(1.0F / skew, 1.0F, 1.0F);
            projection.rotate(-angle, axis);
        }
    }
}
