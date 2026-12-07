package dev.birb.wgpu;

import net.fabricmc.api.ClientModInitializer;
import net.fabricmc.fabric.api.client.event.lifecycle.v1.ClientTickEvents;
import net.fabricmc.fabric.api.client.keymapping.v1.KeyMappingHelper;
import net.fabricmc.fabric.api.resource.ResourceManagerHelper;
import net.minecraft.server.packs.PackType;
import org.lwjgl.sdl.SDLMouse;
import com.mojang.blaze3d.platform.InputConstants;
import net.minecraft.client.KeyMapping;
import net.minecraft.client.Minecraft;
import dev.birb.wgpu.backend.WgpuDevice;
import dev.birb.wgpu.helper.RegistryCapture;
import dev.birb.wm.WM;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;

public class WgpuMcMod implements ClientModInitializer {

    public static final Logger LOGGER = LoggerFactory.getLogger("electrum");

    public static final KeyMapping DUMP_FRAME = new KeyMapping(
            "key.wgpu_mc.dump_frame",
            InputConstants.Type.KEYBOARD,
            InputConstants.KEY_F8,
            KeyMapping.Category.MISC
    );

    private static boolean autoJoinAttempted;
    private static long inputState = -1;
    private static boolean wasInScreen;
    private static net.minecraft.client.multiplayer.ClientLevel lastInvalidatedLevel;
    private static volatile boolean invalidateAfterReload;

    // Large single-tick movement (teleport / portal) detection.
    private static net.minecraft.client.multiplayer.ClientLevel lastTeleportLevel;
    private static double lastPlayerX;
    private static double lastPlayerZ;
    private static boolean haveLastPlayerPos;

    // Automated capture sequence (WGPU_MC_SHOT_DIR): wait for the world to
    // settle, save one engine-rendered frame, then quit.
    private static int shotStage;
    private static int shotTicks;
    private static boolean teleportAttempted;

    private static float envFloat(String name, float fallback) {
        String value = System.getenv(name);
        if (value == null) {
            return fallback;
        }
        try {
            return Float.parseFloat(value.trim());
        } catch (NumberFormatException error) {
            return fallback;
        }
    }

    private static int envInt(String name, int fallback) {
        String value = System.getenv(name);
        if (value == null) {
            return fallback;
        }
        try {
            return Integer.parseInt(value.trim());
        } catch (NumberFormatException error) {
            return fallback;
        }
    }

    private static void requestDump(String path) {
        java.io.File file = new java.io.File(path);
        java.io.File parent = file.getParentFile();
        if (parent != null && !parent.exists() && !parent.mkdirs()) {
            LOGGER.warn("wgpu-mc capture: could not create {}", parent);
        }
        byte[] pathBytes = file.getAbsolutePath().getBytes(java.nio.charset.StandardCharsets.UTF_8);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocate(pathBytes.length);
            MemorySegment.copy(pathBytes, 0, segment, ValueLayout.JAVA_BYTE, 0, pathBytes.length);
            WM.request_frame_dump_to(segment, pathBytes.length);
        }
        LOGGER.info("wgpu-mc capture: requested frame dump to {}", path);
    }

    private static void logCamera(net.minecraft.client.Minecraft client) {
        if (client.player == null) {
            return;
        }
        LOGGER.info(
                "wgpu-mc capture camera: pos=({}, {}, {}) yaw={} pitch={}",
                client.player.getX(),
                client.player.getY(),
                client.player.getZ(),
                client.player.getYRot(),
                client.player.getXRot()
        );
    }

    /**
     * Resource reloads publish a new block manager generation. Sections that
     * were compiled for the previous generation will not be fed again on
     * their own, so mark the loaded world dirty on the next client tick.
     */
    public static void requestGeometryInvalidation() {
        invalidateAfterReload = true;
    }

    /**
     * Drop every section the engine has cached. Called when leaving/joining a
     * world, changing dimension, or after a large teleport: the old world's
     * geometry lives in a separate buffer/section table and would otherwise
     * keep rendering until new sections happen to overwrite it.
     *
     * Packet handlers run this before their own main-thread hop, so marshal
     * through {@link Minecraft#execute(Runnable)} (which runs inline when
     * already on the client thread).
     */
    public static void clearEngineSections(String reason) {
        Minecraft client = Minecraft.getInstance();
        if (client == null) {
            return;
        }
        client.execute(() -> clearEngineSectionsNow(reason));
    }

    private static void clearEngineSectionsNow(String reason) {
        WgpuDevice device = WgpuDevice.getInstance();
        if (device == null) {
            return;
        }
        var scene = device.getScene();
        if (scene == null || scene.address() == 0L) {
            return;
        }
        WM.clear_scene_sections(scene);
        LOGGER.info("wgpu-mc: cleared cached engine sections ({})", reason);
    }

    /** Queue one unloaded chunk column; must touch the scene on the client thread. */
    public static void unloadEngineChunk(MemorySegment scene, int chunkX, int chunkZ) {
        Minecraft client = Minecraft.getInstance();
        if (client == null) {
            return;
        }
        client.execute(() -> WM.unload_scene_chunk(scene, chunkX, chunkZ));
    }

    private static void invalidateCompiledGeometry(net.minecraft.client.Minecraft client) {
        try {
            client.levelRenderer.invalidateCompiledGeometry(
                    client.level,
                    client.options,
                    client.gameRenderer.mainCamera(),
                    client.getBlockColors()
            );
        } catch (Throwable error) {
            LOGGER.warn("wgpu-mc: failed to invalidate compiled geometry", error);
        }
    }

    private static void invalidateOnWorldJoin(net.minecraft.client.Minecraft client) {
        if (client.level == null) {
            lastInvalidatedLevel = null;
            return;
        }
        if (client.level == lastInvalidatedLevel && !invalidateAfterReload) {
            return;
        }
        lastInvalidatedLevel = client.level;
        boolean afterReload = invalidateAfterReload;
        invalidateAfterReload = false;
        clearEngineSections(afterReload ? "resource reload" : "world join");
        invalidateCompiledGeometry(client);
        LOGGER.info(
                "wgpu-mc: invalidated compiled geometry {}",
                afterReload ? "after resource reload" : "after world join"
        );
    }

    /**
     * A single-tick horizontal jump larger than this is a teleport/portal, not
     * ordinary movement. Rebuild the engine's section set from scratch so the
     * pre-teleport terrain cannot linger.
     */
    private static void checkLargeTeleport(net.minecraft.client.Minecraft client) {
        if (client.level == null || client.player == null) {
            lastTeleportLevel = null;
            haveLastPlayerPos = false;
            return;
        }
        if (client.level != lastTeleportLevel) {
            lastTeleportLevel = client.level;
            haveLastPlayerPos = false;
        }
        double x = client.player.getX();
        double z = client.player.getZ();
        if (haveLastPlayerPos) {
            double dx = x - lastPlayerX;
            double dz = z - lastPlayerZ;
            if (dx * dx + dz * dz > 64.0 * 64.0) {
                clearEngineSections("large teleport");
                invalidateCompiledGeometry(client);
            }
        }
        lastPlayerX = x;
        lastPlayerZ = z;
        haveLastPlayerPos = true;
    }

    private static void tickCaptureSequence(net.minecraft.client.Minecraft client) {
        String dir = System.getenv("WGPU_MC_SHOT_DIR");
        if (dir == null || client.level == null || client.player == null
                || client.gui.screen() != null) {
            return;
        }

        // Use a fixed camera for reproducible screenshots. The save stores the
        // player's last rotation, so without this a previous run could leave
        // the capture looking at the void.
        client.player.setXRot(envFloat("WGPU_MC_SHOT_PITCH", -15.0f));
        client.player.setYRot(envFloat("WGPU_MC_SHOT_YAW", 30.0f));
        String shotTime = System.getenv("WGPU_MC_SHOT_TIME");
        if (shotTime != null) {
            try {
                client.level.setTimeFromServer(Long.parseLong(shotTime.trim()));
            } catch (NumberFormatException ignored) {
            }
        }
        int warmup = envInt("WGPU_MC_SHOT_WARMUP", 200);

        // Dev helper for reproducing a specific biome/water area in captures.
        if (!teleportAttempted) {
            String teleport = System.getenv("WGPU_MC_TP");
            if (teleport != null && !teleport.isBlank() && client.player != null) {
                teleportAttempted = true;
                client.player.connection.sendCommand(
                        "tp @s " + teleport.trim().replace(',', ' ')
                );
                LOGGER.info("wgpu-mc capture: teleporting player to {}", teleport);
            }
        }

        switch (shotStage) {
            case 0 -> {
                // Do not open the pause menu when the window loses focus: the
                // capture sequence must keep rendering and loading chunks.
                client.options.pauseOnLostFocus = false;
                int renderDistance = envInt("WGPU_MC_RENDER_DISTANCE", -1);
                if (renderDistance > 0) {
                    client.options.renderDistance().set(renderDistance);
                }
                shotStage = 1;
                shotTicks = 0;
                LOGGER.info(
                        "wgpu-mc capture: world ready, warming up {} ticks (render distance {})",
                        warmup,
                        client.options.renderDistance().get()
                );
            }
            case 1 -> {
                if (++shotTicks >= warmup) {
                    logCamera(client);
                    if (System.getenv("WGPU_MC_CAPTURE") != null) {
                        WM.request_gpu_capture();
                    }
                    if (System.getenv("WGPU_MC_DUMP_MESHES") != null) {
                        dev.birb.wgpu.backend.WgpuDevice device =
                                dev.birb.wgpu.backend.WgpuDevice.getInstance();
                        if (device != null) {
                            WM.debug_dump_scene(device.getScene());
                        }
                    }
                    requestDump(dir + "/wgpu.ppm");
                    shotStage = 2;
                    shotTicks = 0;
                }
            }
            case 2 -> {
                if (++shotTicks >= 3) {
                    LOGGER.info("wgpu-mc capture: frame saved; exiting");
                    shotStage = 3;
                    client.stop();
                }
            }
            default -> {
            }
        }
    }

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
        ResourceManagerHelper.get(PackType.CLIENT_RESOURCES)
                .registerReloadListener(new EngineReloadListener());
        KeyMappingHelper.registerKeyMapping(DUMP_FRAME);
        ClientTickEvents.END_CLIENT_TICK.register(client -> {
            while (DUMP_FRAME.consumeClick()) {
                dev.birb.wm.WM.request_frame_dump();
            }

            maintainCursorCapture(client);
            invalidateOnWorldJoin(client);
            checkLargeTeleport(client);
            tickCaptureSequence(client);

            boolean inScreen = client.gui.screen() != null;
            if (inScreen != wasInScreen) {
                wasInScreen = inScreen;
                WM.set_in_screen(inScreen);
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
