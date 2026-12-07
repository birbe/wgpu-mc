package dev.birb.wgpu.backend;

import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
import com.mojang.renderpearl.api.buffers.TransientMemory;
import dev.birb.wm.WM;
import net.minecraft.util.Mth;
import org.jspecify.annotations.NonNull;

import java.io.Closeable;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.List;

public class WgpuTransientMemory implements TransientMemory, Closeable {

    private final WgpuDevice device;
    private final WgpuCommandEncoder encoder;
    private Arena arena = Arena.ofConfined();
    private final MemorySegment stagingBelt;

    public WgpuTransientMemory(WgpuDevice device, WgpuCommandEncoder encoder) {
        this.device = device;
        this.encoder = encoder;
        this.stagingBelt = WM.create_staging_belt(device.getWm());
    }

    public MemorySegment getStagingBelt() {
        return stagingBelt;
    }

    /** Release the host arena whose slices backed this frame's CPU allocations. */
    public void endFrame() {
        this.arena.close();
        this.arena = Arena.ofConfined();
    }

    @Override
    public @NonNull ByteBuffer allocateCpu(long size, long alignment, long minimumAllocation, long elementSize) {
        return arena.allocate(Mth.roundToward(size, alignment), alignment).asByteBuffer();
    }

    @Override
    public GpuBufferSlice.@NonNull MappedView allocateStaging(long size, long alignment, @GpuBuffer.Usage int usage, long minimumAllocation, long elementSize) {
        return this.allocateGpuMapped(size, alignment, usage, minimumAllocation, elementSize);
    }

    @Override
    public @NonNull GpuBufferSlice allocateGpu(long size, long alignment, @GpuBuffer.Usage int usage, long minimumAllocation, long elementSize) {
        long newSize = Mth.roundToward(size, Math.max(alignment, minimumAllocation));
        WgpuBuffer buffer = new WgpuBuffer(device, "", usage, newSize, false);
        return new GpuBufferSlice(buffer, 0, size);
    }

    @Override
    public GpuBufferSlice.@NonNull MappedView allocateGpuMapped(long size, long alignment, @GpuBuffer.Usage int usage, long minimumAllocation, long elementSize) {
        long newSize = Mth.roundToward(size, alignment);
        WgpuBuffer buffer = new WgpuBuffer(device, "", usage, newSize, false);
        MemorySegment cpuBuffer = arena.allocate(newSize, alignment);

        return new GpuBufferSlice.MappedView(
                new GpuBufferSlice(buffer, 0, newSize),
                cpuBuffer.asByteBuffer(),
                () -> encoder.writeBufferStaged(buffer, 0, cpuBuffer, newSize)
        );
    }

    @Override
    public @NonNull GpuBufferSlice uploadStaging(@NonNull List<ByteBuffer> data, long alignment, @GpuBuffer.Usage int usage, long minimumAllocation, long elementSize) {
        long totalSize = 0;
        for (ByteBuffer buffer : data) {
            totalSize += Mth.roundToward(buffer.remaining(), alignment);
        }

        MemorySegment staging = Arena.ofAuto().allocate(totalSize, alignment);
        long offset = 0;
        for (ByteBuffer buffer : data) {
            staging.asSlice(offset).asByteBuffer().put(buffer.duplicate());
            offset += Mth.roundToward(buffer.remaining(), alignment);
        }

        ByteBuffer combined = staging.asByteBuffer();
        return new GpuBufferSlice(new WgpuBuffer(device, "", usage, combined), 0, totalSize);
    }

    @Override
    public @NonNull GpuBufferSlice uploadGpu(@NonNull List<ByteBuffer> data, long alignment, @GpuBuffer.Usage int usage, long minimumAllocation, long elementSize) {
        return this.uploadStaging(data, alignment, usage, minimumAllocation, elementSize);
    }

    @Override
    public @NonNull List<GpuBufferSlice> multiUploadStaging(@NonNull List<ByteBuffer> data, long alignment, @GpuBuffer.Usage int usage) {
        List<GpuBufferSlice> result = new ArrayList<>(data.size());
        for (ByteBuffer buffer : data) {
            result.add(this.uploadStaging(buffer, alignment, usage));
        }
        return result;
    }

    @Override
    public @NonNull List<GpuBufferSlice> multiUploadGpu(@NonNull List<ByteBuffer> data, long alignment, @GpuBuffer.Usage int usage) {
        return this.multiUploadStaging(data, alignment, usage);
    }

    @Override
    public void close() {
        this.arena.close();
    }
}
