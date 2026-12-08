package dev.birb.wgpu.backend;

import com.mojang.renderpearl.api.device.BackendCreationException;
import com.mojang.renderpearl.api.device.GpuBackend;
import com.mojang.renderpearl.api.device.GpuDebugOptions;
import com.mojang.renderpearl.api.device.GpuDevice;
import com.mojang.renderpearl.frontend.FrontendGpuDevice;
import dev.birb.wgpu.rust.WgpuNative;
import org.jetbrains.annotations.Nullable;
import org.jspecify.annotations.NonNull;
import org.lwjgl.sdl.SDLVideo;
import org.lwjgl.system.Platform;

public class WgpuBackend implements GpuBackend {

    private boolean loaded;

    /**
     * Load RenderDoc's capture library only when explicitly requested.
     *
     * RenderDoc hooks every Vulkan entry point in-process. Its command-recording
     * bookkeeping does not scale to the resources large mods register: with Tech
     * Reborn's 4096x2048 block atlas (and wgpu-mc's 2048-layer texture arrays)
     * the first frame can sit inside renderdoc.dll for minutes while memory
     * climbs into the gigabytes. Captures are therefore opt-in so normal runs
     * stay fast. Set `WGPU_MC_RENDERDOC=1` to enable; `WGPU_MC_NO_RENDERDOC`
     * still forces it off and takes precedence. RenderDoc must be loaded before
     * the wgpu/Vulkan instance exists, which is why this happens here rather
     * than from a keybind.
     */
    private static void loadRenderDoc() {
        if (Platform.get() != Platform.WINDOWS
                || System.getenv("WGPU_MC_NO_RENDERDOC") != null) {
            return;
        }
        String enable = System.getenv("WGPU_MC_RENDERDOC");
        if (enable == null
                || !(enable.equals("1") || enable.equalsIgnoreCase("true"))) {
            return;
        }
        try {
            System.loadLibrary("renderdoc");
            return;
        } catch (UnsatisfiedLinkError ignored) {
        }

        String home = System.getenv("RENDERDOC_HOME");
        if (home != null && loadRenderDocFrom(new java.io.File(home, "renderdoc.dll"))) {
            return;
        }
        for (String env : new String[]{"ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"}) {
            String base = System.getenv(env);
            if (base != null
                    && loadRenderDocFrom(new java.io.File(base + "\\RenderDoc\\renderdoc.dll"))) {
                return;
            }
        }
        System.err.println("[wgpu-mc] renderdoc.dll not found; RenderDoc overlay disabled");
    }

    private static boolean loadRenderDocFrom(java.io.File dll) {
        if (!dll.isFile()) {
            return false;
        }
        try {
            System.load(dll.getAbsolutePath());
            return true;
        } catch (UnsatisfiedLinkError error) {
            System.err.println("[wgpu-mc] failed to load " + dll + ": " + error.getMessage());
            return false;
        }
    }

    @Override
    public @NonNull String getName() {
        return "wgpu";
    }

    @Override
    public void loadLibrary() throws BackendCreationException {
        if (this.loaded) {
            return;
        }
        loadRenderDoc();
        try {
            WgpuNative.loadWm();
            this.loaded = true;
        } catch (Throwable t) {
            throw new BackendCreationException(
                    "Failed to load wgpu-mc native library",
                    BackendCreationException.Reason.PLATFORM_ERROR
            );
        }
    }

    @Override
    public void unloadLibrary() {
        // The JVM cannot unload the native library once loaded; keep it alive.
    }

    @Override
    public long createWindow(@Nullable String title, int width, int height, long flags) {
        long backendFlag = Platform.get() == Platform.MACOSX
                ? SDLVideo.SDL_WINDOW_METAL
                : SDLVideo.SDL_WINDOW_VULKAN;
        long window = SDLVideo.SDL_CreateWindow(
                title == null ? "Minecraft" : title,
                width,
                height,
                backendFlag | flags
        );
        if (window == 0L) {
            throw new IllegalStateException("SDL_CreateWindow failed: " + org.lwjgl.sdl.SDLError.SDL_GetError());
        }
        // Dev aid: keep the window visible during scripted runs, otherwise the
        // Metal layer stops vending drawables when the terminal covers it.
        if (System.getenv("WGPU_MC_ONTOP") != null) {
            SDLVideo.SDL_SetWindowAlwaysOnTop(window, true);
            SDLVideo.SDL_RaiseWindow(window);
        }
        return window;
    }

    @Override
    public @NonNull GpuDevice createDevice(@NonNull GpuDebugOptions debugOptions) throws BackendCreationException {
        try {
            return new FrontendGpuDevice(new WgpuDevice(debugOptions));
        } catch (Throwable t) {
            t.printStackTrace();
            throw new BackendCreationException(
                    "Failed to create wgpu device: " + t,
                    BackendCreationException.Reason.PLATFORM_ERROR
            );
        }
    }
}
