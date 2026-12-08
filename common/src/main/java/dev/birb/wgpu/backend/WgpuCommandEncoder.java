package dev.birb.wgpu.backend;

import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
import com.mojang.renderpearl.api.buffers.TransientMemory;
import com.mojang.renderpearl.api.commands.GpuFence;
import com.mojang.renderpearl.api.commands.GpuQueryPool;
import com.mojang.renderpearl.api.commands.RenderPassDescriptor;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.backend.api.CommandEncoderBackend;
import com.mojang.renderpearl.backend.api.RenderPassBackend;
import dev.birb.wm.WM;
import lombok.Getter;
import org.joml.Vector4fc;
import org.jspecify.annotations.NonNull;
import org.jspecify.annotations.Nullable;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.util.Objects;
import java.util.Optional;

public class WgpuCommandEncoder implements CommandEncoderBackend {

    private static final java.util.concurrent.atomic.AtomicInteger CLEAR_LOGGED = new java.util.concurrent.atomic.AtomicInteger();

    private final MemorySegment nativeCommandEncoder;
    private final MemorySegment nativeCopyEncoder;
    private final WgpuDevice device;
    private final WgpuTransientMemory transientMemory;
    private boolean copyEncoderUsed;

    @Nullable
    private WgpuRenderPass renderPass;

    WgpuCommandEncoder(WgpuDevice device) {
        this.device = device;
        this.nativeCommandEncoder = WM.create_command_encoder(device.getWm());
        this.nativeCopyEncoder = WM.create_command_encoder(device.getWm());
        this.transientMemory = new WgpuTransientMemory(device, this);
    }

    public MemorySegment getNativeCommandEncoder() {
        return nativeCommandEncoder;
    }

    public MemorySegment getNativeCopyEncoder() {
        return nativeCopyEncoder;
    }

    /**
     * Record a staged upload into the frame's upload command buffer. This is
     * the single place transient/buffer writes go through so they don't each
     * create a wgpu-internal staging buffer and command buffer.
     */
    void writeBufferStaged(WgpuBuffer buffer, long offset, MemorySegment data, long size) {
        if (size <= 0) {
            return;
        }
        WM.staging_belt_write_buffer(
                device.getWm(),
                transientMemory.getStagingBelt(),
                nativeCopyEncoder,
                buffer.getNativeBuffer(),
                offset,
                size,
                data
        );
        this.copyEncoderUsed = true;
    }

    private void markCopyUsed() {
        this.copyEncoderUsed = true;
    }

    /**
     * Submit any pending uploads/texture copies before the frame's prepass or
     * render passes. Safe to call when there is nothing to upload.
     */
    public void flushUploads() {
        if (!this.copyEncoderUsed) {
            return;
        }
        WM.staging_belt_finish(transientMemory.getStagingBelt(), nativeCopyEncoder);
        WM.flush_copy_encoder(device.getWm(), nativeCopyEncoder);
        this.copyEncoderUsed = false;
    }

    @Override
    public void submit() {
        flushUploads();
        WM.flush_encoder(device.getWm(), nativeCommandEncoder);
        this.transientMemory.endFrame();
    }

    @Override
    public @NonNull TransientMemory transientMemory() {
        return transientMemory;
    }

    @Override
    public @NonNull RenderPassBackend createRenderPass(@NonNull RenderPassDescriptor descriptor) {
        this.renderPass = new WgpuRenderPass(this.device, this, descriptor);
        return this.renderPass;
    }

    @Override
    public void submitRenderPass() {
        if (this.renderPass != null) {
            this.renderPass.close();
            this.renderPass = null;
        }
    }

    /**
     * Packs an RGBA color into the u32 layout consumed by `unpack4x8unorm` in
     * clear.wgsl / clear_region.wgsl. WGSL takes component 0 from the
     * least-significant byte, so the bytes must be R,G,B,A in memory order
     * (0xAABBGGRR). `ARGB.color(a, r, g, b)` produces the opposite layout
     * (0xAARRGGBB), which swaps red and blue and always zeroes red when the
     * source alpha is 0 (LevelRenderer clears the main target with alpha 0).
     */
    private static int packRgba(Vector4fc color) {
        int r = channelToByte(color.x());
        int g = channelToByte(color.y());
        int b = channelToByte(color.z());
        int a = channelToByte(color.w());
        return (a << 24) | (b << 16) | (g << 8) | r;
    }

    private static int channelToByte(float value) {
        return Math.max(0, Math.min(255, (int) (value * 255.0f)));
    }

    @Override
    public void clearColorTexture(@NonNull GpuTexture colorTexture, @NonNull Vector4fc clearColor) {
        if (System.getenv("WGPU_MC_PASS_LOG") != null && CLEAR_LOGGED.getAndIncrement() < 20) {
            System.out.println("clear color texture="
                    + Long.toHexString(((WgpuTexture) colorTexture).texture.address())
                    + " color=" + clearColor.x() + "," + clearColor.y() + "," + clearColor.z() + "," + clearColor.w());
        }
        var view = device.createTextureView(colorTexture, 0, colorTexture.getMipLevels());
        WM.clear_color_texture(
                this.nativeCommandEncoder,
                ((WgpuTextureView) view).getNative(),
                packRgba(clearColor)
        );
    }

    @Override
    public void clearColorAndDepthTextures(@NonNull GpuTexture colorTexture, @NonNull Vector4fc clearColor, @NonNull GpuTexture depthTexture, double clearDepth) {
        this.clearColorTexture(colorTexture, clearColor);
        this.clearDepthTexture(depthTexture, clearDepth);
    }

    @Override
    public void clearColorAndDepthTextures(@NonNull GpuTexture colorTexture, @NonNull Vector4fc clearColor, @NonNull GpuTexture depthTexture, double clearDepth, int regionX, int regionY, int regionWidth, int regionHeight, int mipLevel) {
        WM.clear_color_and_depth_region(
                this.nativeCommandEncoder,
                ((WgpuTexture) colorTexture).texture,
                packRgba(clearColor),
                ((WgpuTexture) depthTexture).texture,
                (float) clearDepth,
                regionX,
                regionY,
                regionWidth,
                regionHeight,
                mipLevel
        );
    }

    @Override
    public void clearDepthTexture(@NonNull GpuTexture depthTexture, double clearDepth) {
        WM.clear_depth_texture(this.nativeCommandEncoder, ((WgpuTexture) depthTexture).texture, (float) clearDepth);
    }

    /**
     * NeoForge's patched RenderPearl adds this method to
     * {@code CommandEncoderBackend}; the vanilla/Fabric interface does not have
     * it. The engine only creates depth-only targets, so stencil clears are not
     * currently reachable. Implemented as a no-op to satisfy both interfaces
     * without changing the native ABI.
     */
    public void clearStencilTexture(@NonNull GpuTexture stencilTexture, int clearStencil) {
        // Intentionally empty; see the method comment.
    }

    @Override
    public void writeToBuffer(@NonNull GpuBufferSlice destination, @NonNull ByteBuffer data) {
        long offset = destination.offset();
        int length = data.remaining();
        if (length == 0) {
            return;
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocate(length);
            segment.asByteBuffer().put(data.duplicate());
            WM.staging_belt_write_buffer(
                    device.getWm(),
                    transientMemory.getStagingBelt(),
                    nativeCopyEncoder,
                    ((WgpuBuffer) destination.buffer()).getNativeBuffer(),
                    offset,
                    length,
                    segment
            );
            markCopyUsed();
        }
    }

    @Override
    public void copyToBuffer(@NonNull GpuBufferSlice source, @NonNull GpuBufferSlice target) {
        WM.copy_buffer_to_buffer(
                device.getWm(),
                nativeCommandEncoder,
                ((WgpuBuffer) source.buffer()).getNativeBuffer(),
                ((WgpuBuffer) target.buffer()).getNativeBuffer(),
                source.offset(),
                target.offset(),
                source.length()
        );
    }

    @Override
    public void writeToTexture(@NonNull GpuTexture destination, @NonNull ByteBuffer source, int mipLevel, int depthOrLayer, int destX, int destY, int width, int height) {
        if (source.remaining() == 0 || width == 0 || height == 0) {
            return;
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocate(source.remaining());
            segment.asByteBuffer().put(source.duplicate());
            WM.staging_belt_write_texture(
                    transientMemory.getStagingBelt(),
                    nativeCopyEncoder,
                    ((WgpuTexture) destination).texture,
                    segment,
                    source.remaining(),
                    mipLevel,
                    depthOrLayer,
                    destX,
                    destY,
                    width,
                    height
            );
            markCopyUsed();
        }
    }

    @Override
    public void copyBufferToTexture(
            @NonNull GpuBufferSlice source,
            int sourceX,
            int sourceY,
            int sourceWidth,
            int sourceHeight,
            @NonNull GpuTexture destination,
            int destinationX,
            int destinationY,
            int copyWidth,
            int copyHeight,
            int mipLevel,
            int arrayLayer
    ) {
        WM.copy_buffer_to_texture(
                device.getWm(),
                this.nativeCommandEncoder,
                ((WgpuBuffer) source.buffer()).getNativeBuffer(),
                source.offset(),
                source.offset() + source.length(),
                sourceX,
                sourceY,
                sourceWidth,
                sourceHeight,
                ((WgpuTexture) destination).texture,
                destinationX,
                destinationY,
                copyWidth,
                copyHeight,
                mipLevel,
                arrayLayer
        );
    }

    @Override
    public void copyTextureToBuffer(@NonNull GpuTexture source, @NonNull GpuBuffer destination, long offset, @NonNull Runnable callback, int mipLevel) {
        callback.run();
    }

    @Override
    public void copyTextureToBuffer(@NonNull GpuTexture source, @NonNull GpuBuffer destination, long offset, @NonNull Runnable callback, int mipLevel, int x, int y, int width, int height) {
        WM.copy_texture_to_buffer(
                nativeCommandEncoder,
                ((WgpuTexture) source).texture,
                ((WgpuBuffer) destination).getNativeBuffer(),
                offset,
                mipLevel,
                x,
                y,
                width,
                height
        );
        callback.run();
    }

    @Override
    public void copyTextureToTexture(@NonNull GpuTexture source, @NonNull GpuTexture destination, int mipLevel, int destX, int destY, int sourceX, int sourceY, int width, int height) {
        WM.copy_texture_to_texture(
                nativeCommandEncoder,
                ((WgpuTexture) source).texture,
                ((WgpuTexture) destination).texture,
                mipLevel,
                destX,
                destY,
                sourceX,
                sourceY,
                width,
                height
        );
    }

    @Override
    public @NonNull GpuFence createFence() {
        return new GpuFence() {
            @Override
            public boolean awaitCompletion(long timeoutNS) {
                return true;
            }

            @Override
            public void close() {
            }
        };
    }

    @Override
    public void writeTimestamp(@NonNull GpuQueryPool pool, int index) {
    }

    WgpuDevice device() {
        return device;
    }
}
