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

    @Override
    public @NonNull String getName() {
        return "wgpu";
    }

    @Override
    public void loadLibrary() throws BackendCreationException {
        if (this.loaded) {
            return;
        }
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
            throw new BackendCreationException(
                    "Failed to create wgpu device: " + t.getMessage(),
                    BackendCreationException.Reason.PLATFORM_ERROR
            );
        }
    }
}
