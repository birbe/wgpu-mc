package dev.birb.wgpu.backend;

import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import dev.birb.wm.WM;
import lombok.Getter;

import java.lang.foreign.MemorySegment;
import java.util.concurrent.atomic.AtomicBoolean;

public class WgpuTextureView implements GpuTextureView, NativeResource {

    private final MemorySegment nativeView;
    private final AtomicBoolean closed = new AtomicBoolean();
    private final WgpuTexture texture;
    private final int baseMipLevel;
    private final int mipLevels;
    @Getter
    private final WgpuDevice device;

    WgpuTextureView(WgpuDevice device, WgpuTexture texture, int baseMipLevel, int mipLevels) {
        this.device = device;
        this.texture = texture;
        this.baseMipLevel = baseMipLevel;
        this.mipLevels = mipLevels;

        boolean isCube = (texture.usage() & GpuTexture.USAGE_CUBEMAP_COMPATIBLE) != 0;
        int arraySize = isCube ? 6 : 0;

        nativeView = WM.create_texture_view(
                device.getWm(),
                texture.texture,
                texture.usage(),
                baseMipLevel,
                mipLevels,
                arraySize
        );
    }

    @Override
    public boolean isClosed() {
        return closed.get();
    }

    @Override
    public GpuTexture texture() {
        return texture;
    }

    @Override
    public int baseMipLevel() {
        return baseMipLevel;
    }

    @Override
    public int mipLevels() {
        return mipLevels;
    }

    @Override
    public int getWidth(int mipLevel) {
        return texture.getWidth(baseMipLevel + mipLevel);
    }

    @Override
    public int getHeight(int mipLevel) {
        return texture.getHeight(baseMipLevel + mipLevel);
    }

    @Override
    public void close() {
        if (!closed.compareAndExchange(false, true)) {
            WM.drop_texture_view(nativeView);
        }
    }

    @Override
    public MemorySegment getNativeUnsafe() {
        return nativeView;
    }
}
