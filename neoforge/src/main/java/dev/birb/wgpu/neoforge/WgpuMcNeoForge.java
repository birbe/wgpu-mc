package dev.birb.wgpu.neoforge;

import dev.birb.wgpu.EngineReloadListener;
import dev.birb.wgpu.WgpuMcMod;
import net.minecraft.client.Minecraft;
import net.neoforged.api.distmarker.Dist;
import net.neoforged.bus.api.IEventBus;
import net.neoforged.fml.common.Mod;
import net.neoforged.fml.event.lifecycle.FMLClientSetupEvent;
import net.neoforged.neoforge.client.event.AddClientReloadListenersEvent;
import net.neoforged.neoforge.client.event.ClientTickEvent;
import net.neoforged.neoforge.client.event.RegisterKeyMappingsEvent;
import net.neoforged.neoforge.common.NeoForge;

@Mod(value = WgpuMcMod.MOD_ID, dist = Dist.CLIENT)
public final class WgpuMcNeoForge {

    public WgpuMcNeoForge(IEventBus modBus) {
        modBus.addListener(this::clientSetup);
        modBus.addListener(this::registerKeyMappings);
        modBus.addListener(this::addReloadListeners);
        NeoForge.EVENT_BUS.addListener(this::clientTick);
    }

    private void clientSetup(FMLClientSetupEvent event) {
        event.enqueueWork(WgpuMcMod::initCommon);
    }

    private void registerKeyMappings(RegisterKeyMappingsEvent event) {
        event.register(WgpuMcMod.DUMP_FRAME);
    }

    private void addReloadListeners(AddClientReloadListenersEvent event) {
        event.addListener(EngineReloadListener.ID, new EngineReloadListener());
    }

    private void clientTick(ClientTickEvent.Post event) {
        WgpuMcMod.onClientTick(Minecraft.getInstance());
    }
}
