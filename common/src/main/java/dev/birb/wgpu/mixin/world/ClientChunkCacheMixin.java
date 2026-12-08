package dev.birb.wgpu.mixin.world;

import dev.birb.wgpu.WgpuMcMod;
import dev.birb.wgpu.backend.WgpuDevice;
import net.minecraft.client.multiplayer.ClientChunkCache;
import net.minecraft.world.level.ChunkPos;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Drops the engine's cached sections for a chunk column when the client
 * unloads it. Without this the shared section buffer and section table keep
 * drawing the old chunk until something else happens to overwrite its slot.
 */
@Mixin(ClientChunkCache.class)
public class ClientChunkCacheMixin {

    @Inject(method = "drop", at = @At("HEAD"))
    private void wgpu$unloadChunk(ChunkPos pos, CallbackInfo ci) {
        WgpuDevice device = WgpuDevice.getInstance();
        if (device == null) {
            return;
        }
        var scene = device.getScene();
        if (scene == null || scene.address() == 0L) {
            return;
        }
        // `drop` may run on the network thread before the packet handler hops
        // to the client thread; the helper marshals the scene access.
        WgpuMcMod.unloadEngineChunk(scene, pos.x(), pos.z());
    }
}
