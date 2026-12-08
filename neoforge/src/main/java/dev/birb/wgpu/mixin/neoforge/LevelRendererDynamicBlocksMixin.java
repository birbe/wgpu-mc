package dev.birb.wgpu.mixin.neoforge;

import com.mojang.blaze3d.vertex.PoseStack;
import dev.birb.wgpu.compat.DynamicBlockModels;
import dev.birb.wgpu.compat.neoforge.LevelBackedMovingBlockRenderState;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.SubmitNodeCollector;
import net.minecraft.client.renderer.chunk.SectionRenderDispatcher;
import net.minecraft.client.renderer.state.level.LevelRenderState;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.phys.Vec3;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

import java.util.List;

/**
 * The engine bakes terrain models from blockstate JSON and only understands
 * static, position-independent models. NeoForge dynamic models (AE2 cable
 * buses, connected glass, crafting cubes, ...) build their geometry from the
 * live level and have no static model the engine can bake.
 *
 * <p>{@link DynamicBlockModels} captures the affected positions while the
 * section compiler walks each section. Submit those positions through the
 * vanilla moving-block feature renderer, which evaluates {@code collectParts}
 * with the real level/model data and draws through the normal wgpu pass.</p>
 */
@Mixin(LevelRenderer.class)
public class LevelRendererDynamicBlocksMixin {

    @Inject(method = "submitBlockEntities", at = @At("HEAD"))
    private void wgpu$submitDynamicBlocks(
            PoseStack poseStack,
            LevelRenderState levelRenderState,
            SubmitNodeCollector submitNodeCollector,
            CallbackInfo ci
    ) {
        Minecraft minecraft = Minecraft.getInstance();
        if (!(minecraft.level instanceof ClientLevel level)) {
            return;
        }

        Vec3 camera = levelRenderState.cameraRenderState.pos;
        if (camera == null) {
            return;
        }

        LevelRenderer renderer = (LevelRenderer) (Object) this;
        for (SectionRenderDispatcher.RenderSection section : renderer.visibleSections()) {
            List<BlockPos> blocks = DynamicBlockModels.blocks(section.getSectionNode());
            if (blocks == null) {
                continue;
            }

            for (BlockPos pos : blocks) {
                BlockState state = level.getBlockState(pos);
                if (state.isAir()) {
                    continue;
                }

                poseStack.pushPose();
                poseStack.translate(
                        pos.getX() - camera.x,
                        pos.getY() - camera.y,
                        pos.getZ() - camera.z
                );
                submitNodeCollector.submitMovingBlock(
                        poseStack,
                        new LevelBackedMovingBlockRenderState(level, pos, state),
                        0
                );
                poseStack.popPose();
            }
        }
    }
}
