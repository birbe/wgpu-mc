package dev.birb.wgpu.backend;

import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
import com.mojang.renderpearl.backend.common.BaseGpuBuffer;
import dev.birb.wm.WM;
import lombok.Getter;
import net.minecraft.util.Mth;
import org.jspecify.annotations.NonNull;
import org.lwjgl.system.MemoryUtil;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.util.concurrent.atomic.AtomicBoolean;

public class WgpuBuffer extends BaseGpuBuffer {

    private final MemorySegment nativeBuffer;
    private final AtomicBoolean closed = new AtomicBoolean();
    private final WgpuDevice device;

    private static final int DONT_MAP = ~(USAGE_MAP_WRITE | USAGE_MAP_READ);

    public WgpuBuffer(WgpuDevice device, String label, @GpuBuffer.Usage int usage, long size, boolean mapped) {
        super(usage, Mth.roundToward(size, 16));
        this.device = device;

        int nativeUsage = normalizeUsage(usage);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment labelSeg = arena.allocateFrom(label);
            if (mapped) {
                nativeBuffer = WM.allocate_gpu_buffer_mapped(device.getWm(), Mth.roundToward(size, 16), nativeUsage);
            } else {
                nativeBuffer = WM.create_buffer(device.getWm(), labelSeg, nativeUsage, Mth.roundToward(size, 16));
            }
        }
    }

    public WgpuBuffer(WgpuDevice device, String label, @GpuBuffer.Usage int usage, ByteBuffer data) {
        super(usage, Mth.roundToward(data.remaining(), 16));
        this.device = device;

        int nativeUsage = normalizeUsage(usage);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment labelSeg = arena.allocateFrom(label);
            MemorySegment dataSeg = arena.allocate(data.remaining());
            dataSeg.asByteBuffer().put(data.duplicate());
            nativeBuffer = WM.create_buffer_init(device.getWm(), labelSeg, nativeUsage, dataSeg, data.remaining());
        }
    }

    private static int normalizeUsage(int usage) {
        if ((usage & USAGE_MAP_WRITE) != 0) {
            usage |= USAGE_COPY_DST;
        }
        if ((usage & USAGE_MAP_READ) != 0) {
            usage |= USAGE_COPY_SRC;
        }
        if ((usage & DONT_MAP) != 0) {
            usage &= ~(USAGE_MAP_WRITE | USAGE_MAP_READ);
        }
        return usage;
    }

    public MemorySegment getNativeBuffer() {
        return nativeBuffer;
    }

    @Override
    public boolean isClosed() {
        return closed.get();
    }

    @Override
    public void close() {
        if (!closed.compareAndExchange(false, true)) {
            WM.drop_buffer(nativeBuffer);
        }
    }

    @Override
    public GpuBufferSlice.@NonNull MappedView map(long offset, long length, boolean read, boolean write) {
        ByteBuffer data = MemoryUtil.memAlignedAlloc(16, (int) length);
        if (write) {
            return new GpuBufferSlice.MappedView(
                    new GpuBufferSlice(this, offset, length),
                    data,
                    () -> {
                        MemorySegment source =
                                MemorySegment.ofAddress(MemoryUtil.memAddress0(data));
                        WgpuCommandEncoder encoder = device.getCommandEncoder();
                        if (encoder != null) {
                            encoder.writeBufferStaged(this, offset, source, length);
                        } else {
                            WM.write_to_buffer(
                                    device.getWm(),
                                    nativeBuffer,
                                    offset,
                                    length,
                                    source
                            );
                        }
                        MemoryUtil.memAlignedFree(data);
                    }
            );
        }
        return new GpuBufferSlice.MappedView(
                new GpuBufferSlice(this, offset, length),
                data,
                () -> MemoryUtil.memAlignedFree(data)
        );
    }
}
