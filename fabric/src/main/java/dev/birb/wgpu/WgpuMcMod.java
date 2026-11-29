package dev.birb.wgpu;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import com.mojang.blaze3d.platform.InputConstants;
import net.minecraft.client.KeyMapping;
import dev.birb.wgpu.helper.RegistryCapture;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

public class WgpuMcMod implements ClientModInitializer {

    public static final Logger LOGGER = LoggerFactory.getLogger("electrum");

    public static final KeyMapping ENGINE_TERRAIN_TOGGLE = new KeyMapping(
            "key.wgpu_mc.engine_terrain",
            InputConstants.Type.KEYBOARD,
            InputConstants.KEY_F6,
            KeyMapping.Category.MISC
    );

    @Override
    public void onInitializeClient() {
        // The built-in registry is populated before client initializers run.
        RegistryCapture.captureAll();
        KeyMappingHelper.registerKeyMapping(ENGINE_TERRAIN_TOGGLE);
        ClientTickEvents.END_CLIENT_TICK.register(client -> {
            while (ENGINE_TERRAIN_TOGGLE.consumeClick()) {
                EngineTerrain.toggle();
            }
        });
    }
}
