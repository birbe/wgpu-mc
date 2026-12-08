package dev.birb.wgpu.mixin.world;

import dev.birb.wgpu.WgpuMcMod;
import net.minecraft.client.multiplayer.ClientPacketListener;
import net.minecraft.network.protocol.game.ClientboundLoginPacket;
import net.minecraft.network.protocol.game.ClientboundRespawnPacket;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

/**
 * Clears the engine's cached sections when the client leaves a world, joins a
 * new one, or respawns into a different dimension. Those transitions build a
 * brand-new section set; keeping the previous world's sections made the old
 * terrain stay visible until every new section happened to overwrite its slot.
 */
@Mixin(ClientPacketListener.class)
public class ClientPacketListenerMixin {

    @Inject(method = "clearLevel", at = @At("HEAD"))
    private void wgpu$clearOnLeave(CallbackInfo ci) {
        WgpuMcMod.clearEngineSections("leave world");
    }

    @Inject(method = "handleLogin", at = @At("HEAD"))
    private void wgpu$clearOnLogin(ClientboundLoginPacket packet, CallbackInfo ci) {
        WgpuMcMod.clearEngineSections("join world");
    }

    @Inject(method = "handleRespawn", at = @At("HEAD"))
    private void wgpu$clearOnRespawn(ClientboundRespawnPacket packet, CallbackInfo ci) {
        WgpuMcMod.clearEngineSections("respawn/dimension change");
    }
}
