package dev.birb.wgpu.backend;

import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.backend.common.BaseGpuTexture;
import dev.birb.wgpu.helper.GpuFormatHelper;
import dev.birb.wm.WM;
import org.jspecify.annotations.NonNull;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.util.concurrent.atomic.AtomicBoolean;

public class WgpuTexture extends BaseGpuTexture {

    final MemorySegment texture;
    private final AtomicBoolean closed = new AtomicBoolean();

    public WgpuTexture(
            WgpuDevice device,
            @GpuTexture.Usage int usage,
            String label,
            GpuFormat format,
            int width,
            int height,
            int depthOrLayers,
            int mipLevels
    ) {
        super(usage, label, format, width, height, depthOrLayers, mipLevels);

        try (Arena arena = Arena.ofConfined()) {
            texture = WM.create_texture(
                    device.getWm(),
                    GpuFormatHelper.gpuFormatToRustOrdinal(format),
                    width,
                    height,
                    depthOrLayers,
                    usage,
                    arena.allocateFrom(label),
                    mipLevels
            );
        }
    }

    @Override
    public void close() {
        if (!closed.compareAndExchange(false, true)) {
            WM.drop_texture(texture);
        }
    }

    @Override
    public boolean isClosed() {
        return closed.get();
    }
}
