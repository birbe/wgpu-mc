package dev.birb.wgpu.mixin.render;

import net.minecraft.client.renderer.chunk.ChunkSectionsToRender;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * The engine owns terrain rendering. Cancel Minecraft's terrain group draws
 * (solid/cutout/translucent/OIT) entirely; vanilla never builds or binds those
 * meshes now. Entities, block entities, clouds, weather and the sky are
 * unaffected.
 */
@Mixin(ChunkSectionsToRender.class)
public class ChunkSectionsToRenderMixin {

    @Inject(method = "renderGroup", at = @At("HEAD"), cancellable = true)
    private void wgpu$skipTerrainGroups(CallbackInfo ci) {
        ci.cancel();
    }

    @Inject(method = "renderOit", at = @At("HEAD"), cancellable = true)
    private void wgpu$skipTerrainOit(CallbackInfo ci) {
        ci.cancel();
    }
}
