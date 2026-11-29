package dev.birb.wgpu.mixin.render;

import com.mojang.renderpearl.api.commands.RenderPass;
import dev.birb.wgpu.EngineTerrain;
import net.minecraft.client.renderer.LevelRenderer;
import net.minecraft.client.renderer.chunk.ChunkSectionsToRender;
import net.minecraft.client.renderer.feature.FeatureRenderDispatcher;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(LevelRenderer.class)
public class LevelRendererMixin {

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
