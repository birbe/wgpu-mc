package dev.birb.wgpu.fabric;

import dev.birb.wgpu.EngineReloadListener;
import dev.birb.wgpu.WgpuMcMod;
import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import net.fabricmc.fabric.api.resource.ResourceManagerHelper;
import net.minecraft.server.packs.PackType;

public final class WgpuMcFabric implements ClientModInitializer {

    @Override
    public void onInitializeClient() {
        WgpuMcMod.initCommon();
        ResourceManagerHelper.get(PackType.CLIENT_RESOURCES)
                .registerReloadListener(new FabricEngineReloadListener());
        KeyMappingHelper.registerKeyMapping(WgpuMcMod.DUMP_FRAME);
        ClientTickEvents.END_CLIENT_TICK.register(WgpuMcMod::onClientTick);
    }
}
