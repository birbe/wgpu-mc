package dev.birb.wgpu.backend;

import com.mojang.renderpearl.api.device.GpuSurface;
import com.mojang.renderpearl.api.device.SurfaceException;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.api.CommandEncoderBackend;
import com.mojang.renderpearl.backend.api.GpuSurfaceBackend;
import dev.birb.wm.WM;
import org.jspecify.annotations.NonNull;
import org.lwjgl.sdl.SDLProperties;
import org.lwjgl.sdl.SDLVideo;

import java.lang.foreign.MemorySegment;
import java.util.Collection;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.function.BooleanSupplier;

public class WgpuSurface implements GpuSurfaceBackend {

    private final WgpuDevice device;
    private final BooleanSupplier isIconified;
    private MemorySegment nextTexture;

    public WgpuSurface(WgpuDevice device, long windowHandle, BooleanSupplier isIconified) {
        this.device = device;
        this.isIconified = isIconified;

        int properties = SDLVideo.SDL_GetWindowProperties(windowHandle);
        long x11Display = SDLProperties.SDL_GetPointerProperty(
                properties, SDLVideo.SDL_PROP_WINDOW_X11_DISPLAY_POINTER, 0L);
        long x11Window = SDLProperties.SDL_GetNumberProperty(
                properties, SDLVideo.SDL_PROP_WINDOW_X11_WINDOW_NUMBER, 0L);

        if (x11Display != 0L && x11Window != 0L) {
            WM.create_surface(device.getWm(), x11Display, x11Window);
            return;
        }

        long win32Window = SDLProperties.SDL_GetPointerProperty(
                properties, SDLVideo.SDL_PROP_WINDOW_WIN32_HWND_POINTER, 0L);
        if (win32Window != 0L) {
            WM.create_surface(device.getWm(), 0L, win32Window);
            return;
        }

        long waylandSurface = SDLProperties.SDL_GetPointerProperty(
                properties, SDLVideo.SDL_PROP_WINDOW_WAYLAND_SURFACE_POINTER, 0L);
        if (waylandSurface != 0L) {
            throw new UnsupportedOperationException("Wayland surfaces are not implemented yet");
        }

        long cocoaWindow = SDLProperties.SDL_GetPointerProperty(
                properties, SDLVideo.SDL_PROP_WINDOW_COCOA_WINDOW_POINTER, 0L);
        if (cocoaWindow != 0L) {
            WM.create_surface(device.getWm(), 0L, cocoaWindow);
            return;
        }

        throw new IllegalStateException("Unsupported SDL window platform");
    }

    @Override
    public void configure(GpuSurface.Configuration config) throws SurfaceException {
        this.device.ensureScene(config.width(), config.height());
        WM.resize_scene(this.device.getScene(), config.width(), config.height());
        WM.configure_surface(
                device.getWm(),
                config.width(),
                config.height(),
                config.presentMode().ordinal()
        );
    }

    public Optional<GpuSurface.Configuration> currentConfiguration() {
        return Optional.empty();
    }

    @Override
    public @NonNull Collection<GpuSurface.PresentMode> supportedPresentModes() {
        return List.of(GpuSurface.PresentMode.values());
    }

    @Override
    public boolean isSuboptimal() {
        return false;
    }

    public boolean isAcquired() {
        return nextTexture != null && nextTexture.address() != 0L;
    }

    @Override
    public void acquireNextTexture() throws SurfaceException {
        this.nextTexture = WM.acquire_next_texture(device.getWm());
        if (this.nextTexture == null || this.nextTexture.address() == 0L) {
            throw new SurfaceException("Failed to acquire surface texture");
        }
    }

    @Override
    public void blitFromTexture(@NonNull CommandEncoderBackend commandEncoder, @NonNull GpuTextureView textureView) {
        WgpuTextureView view = (WgpuTextureView) textureView;
        if (System.getenv("WGPU_MC_PASS_LOG") != null) {
            System.out.println("blit source texture=" + Long.toHexString(((WgpuTexture) view.texture()).texture.address())
                    + " size=" + view.getWidth(0) + "x" + view.getHeight(0));
        }
        WM.blit_from_texture(
                device.getWm(),
                ((WgpuCommandEncoder) commandEncoder).getNativeCommandEncoder(),
                view.getNative(),
                ((WgpuTexture) view.texture()).texture,
                Objects.requireNonNull(this.nextTexture)
        );
    }

    @Override
    public void present() {
        WM.present_surface(device.getWm(), Objects.requireNonNull(this.nextTexture));
        this.nextTexture = null;
    }

    @Override
    public void close() {
        WM.drop_surface(device.getWm());
    }
}
