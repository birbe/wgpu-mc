package dev.birb.wgpu;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import net.fabricmc.fabric.api.resource.ResourceManagerHelper;
import net.minecraft.server.packs.PackType;
import org.lwjgl.sdl.SDLMouse;
import com.mojang.blaze3d.platform.InputConstants;
import net.minecraft.client.KeyMapping;
import dev.birb.wgpu.helper.RegistryCapture;
import dev.birb.wgpu.rust.WgpuNative;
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

    public static final KeyMapping DUMP_FRAME = new KeyMapping(
            "key.wgpu_mc.dump_frame",
            InputConstants.Type.KEYBOARD,
            InputConstants.KEY_F8,
            KeyMapping.Category.MISC
    );

    private static boolean autoJoinAttempted;
    private static long inputState = -1;
    private static boolean wasInScreen;

    /**
     * SDL can drop relative mouse mode (e.g. when focus changes during world
     * load) while Minecraft still believes the mouse is grabbed, which lets the
     * cursor leave the window. Re-assert it whenever a grabbed mouse is not in
     * relative mode and no GUI screen is open.
     */
    private static void maintainCursorCapture(net.minecraft.client.Minecraft client) {
        if (client.level == null || client.mouseHandler == null) {
            return;
        }
        long handle = client.getWindow().handle();

        boolean screenOpen = client.gui.screen() != null;

        if (!screenOpen && !client.mouseHandler.isMouseGrabbed()) {
            // Mouse grab was never established (or was released without a screen).
            // grabMouse() itself bails out when the window is not active.
            client.mouseHandler.grabMouse();
        }

        boolean grabbed = client.mouseHandler.isMouseGrabbed();
        boolean relative = SDLMouse.SDL_GetWindowRelativeMouseMode(handle);

        if (!screenOpen && grabbed && !relative) {
            if (SDLMouse.SDL_SetWindowRelativeMouseMode(handle, true)) {
                LOGGER.info("wgpu-mc: re-enabled relative mouse mode");
            } else {
                LOGGER.warn("wgpu-mc: failed to enable relative mouse mode");
            }
        }

        // Log on transitions only (world join used to fire while the loading
        // screen was still open, which hid the steady-state values).
        boolean focused = client.getWindow().isFocused();
        long state = (screenOpen ? 1 : 0) | (focused ? 2 : 0) | (grabbed ? 4 : 0) | (relative ? 8 : 0);
        if (state != inputState) {
            inputState = state;
            LOGGER.info(
                    "wgpu-mc input: screen={} focused={} grabbed={} relative={}",
                    screenOpen,
                    focused,
                    grabbed,
                    relative
            );
        }
    }

    @Override
    public void onInitializeClient() {
        // The built-in registry is populated before client initializers run.
        RegistryCapture.captureAll();
        KeyMappingHelper.registerKeyMapping(ENGINE_TERRAIN_TOGGLE);
        ResourceManagerHelper.get(PackType.CLIENT_RESOURCES)
                .registerReloadListener(new EngineReloadListener());
        KeyMappingHelper.registerKeyMapping(DUMP_FRAME);
        ClientTickEvents.END_CLIENT_TICK.register(client -> {
            while (ENGINE_TERRAIN_TOGGLE.consumeClick()) {
                EngineTerrain.toggle();
            }
            while (DUMP_FRAME.consumeClick()) {
                dev.birb.wm.WM.request_frame_dump();
            }

            maintainCursorCapture(client);

            boolean inScreen = client.gui.screen() != null;
            if (inScreen != wasInScreen) {
                wasInScreen = inScreen;
                WgpuNative.setInScreen(inScreen);
            }

            if (System.getenv("WGPU_MC_ENGINE_TERRAIN") != null
                    && client.level != null && !EngineTerrain.enabled()) {
                EngineTerrain.setEnabled(true);
            }

            // Dev convenience: `WGPU_MC_AUTOJOIN=<save folder>` jumps straight
            // into a world from the title screen.
            String autoJoin = System.getenv("WGPU_MC_AUTOJOIN");
            if (autoJoin != null && !autoJoinAttempted && client.level == null
                    && client.gui.screen() instanceof net.minecraft.client.gui.screens.TitleScreen) {
                autoJoinAttempted = true;
                LOGGER.info("wgpu-mc auto-joining world '{}'", autoJoin);
                client.createWorldOpenFlows().openWorld(autoJoin, () -> {
                    LOGGER.warn("wgpu-mc auto-join failed for '{}'", autoJoin);
                });
            }
        });
    }
}
