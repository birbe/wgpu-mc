package dev.birb.wgpu.mixin.neoforge;

import com.mojang.blaze3d.vertex.PoseStack;
import net.minecraft.client.Minecraft;
import net.minecraft.client.multiplayer.ClientLevel;
import net.minecraft.client.renderer.SubmitNodeCollector;
import net.minecraft.client.renderer.block.MovingBlockRenderState;
import net.minecraft.client.renderer.block.dispatch.BlockStateModel;
import net.minecraft.client.renderer.blockentity.BlockEntityRenderDispatcher;
import net.minecraft.client.renderer.blockentity.state.BlockEntityRenderState;
import net.minecraft.client.renderer.state.level.CameraRenderState;
import net.minecraft.core.BlockPos;
import net.minecraft.world.level.block.RenderShape;
import net.minecraft.world.level.block.state.BlockState;
import net.neoforged.neoforge.client.model.DynamicBlockStateModel;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * The engine bakes terrain models from blockstate JSON and only understands
 * static, position-independent models. NeoForge dynamic models (for example
 * AE2's cable bus) build their geometry from per-position model data and have
 * no static blockstate model to bake.
 *
 * <p>Those blocks still have block entities, so the vanilla block-entity
 * submission path visits them every frame. Submit the dynamic model through the
 * existing moving-block feature renderer, which evaluates the model with the
 * real level and model data and writes through the normal wgpu render pass.</p>
 */
@Mixin(BlockEntityRenderDispatcher.class)
public class BlockEntityRenderDispatcherMixin {

    @Inject(method = "submit", at = @At("HEAD"))
    private void wgpu$submitDynamicBlockModel(
            BlockEntityRenderState state,
            PoseStack poseStack,
            SubmitNodeCollector submitNodeCollector,
            CameraRenderState camera,
            CallbackInfo ci
    ) {
        Minecraft minecraft = Minecraft.getInstance();
        if (!(minecraft.level instanceof ClientLevel level)) {
            return;
        }

        BlockPos pos = state.blockPos;
        BlockState blockState = level.getBlockState(pos);
        if (blockState.isAir() || blockState.getRenderShape() != RenderShape.MODEL) {
            return;
        }

        BlockStateModel model = minecraft.getModelManager()
                .getBlockStateModelSet()
                .get(blockState);
        if (!(model instanceof DynamicBlockStateModel)) {
            return;
        }
        // Do not double-draw dynamic models whose blockstate the engine already
        // baked (for example AE2 machines that also provide a static fallback
        // model). Only fill in the models the engine had to skip.
        if (dev.birb.wgpu.backend.WmNative.engineRendersState(
                net.minecraft.world.level.block.Block.getId(blockState))) {
            return;
        }

        MovingBlockRenderState moving = new MovingBlockRenderState();
        moving.blockPos = pos;
        moving.randomSeedPos = pos;
        moving.blockState = blockState;
        moving.biome = level.getBiome(pos);
        moving.cardinalLighting = level.cardinalLighting();
        moving.lightEngine = level.getLightEngine();
        moving.modelData = level.getModelData(pos);
        submitNodeCollector.submitMovingBlock(poseStack, moving, 0);
    }
}
