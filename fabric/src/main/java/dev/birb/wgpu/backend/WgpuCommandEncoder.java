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
import net.minecraft.util.ARGB;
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
    private final WgpuDevice device;
    private final WgpuTransientMemory transientMemory;

    @Nullable
    private WgpuRenderPass renderPass;

    WgpuCommandEncoder(WgpuDevice device) {
        this.device = device;
        this.nativeCommandEncoder = WM.create_command_encoder(device.getWm());
        this.transientMemory = new WgpuTransientMemory(device, this);
    }

    public MemorySegment getNativeCommandEncoder() {
        return nativeCommandEncoder;
    }

    @Override
    public void submit() {
        WM.flush_encoder(device.getWm(), nativeCommandEncoder);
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
                ARGB.color(
                        (int) (clearColor.x() * 255.0f),
                        (int) (clearColor.y() * 255.0f),
                        (int) (clearColor.z() * 255.0f),
                        (int) (clearColor.w() * 255.0f)
                )
        );
    }

    @Override
    public void clearColorAndDepthTextures(@NonNull GpuTexture colorTexture, @NonNull Vector4fc clearColor, @NonNull GpuTexture depthTexture, double clearDepth) {
        this.clearColorTexture(colorTexture, clearColor);
        this.clearDepthTexture(depthTexture, clearDepth);
    }

    @Override
    public void clearColorAndDepthTextures(@NonNull GpuTexture colorTexture, @NonNull Vector4fc clearColor, @NonNull GpuTexture depthTexture, double clearDepth, int regionX, int regionY, int regionWidth, int regionHeight, int mipLevel) {
        this.clearColorAndDepthTextures(colorTexture, clearColor, depthTexture, clearDepth);
    }

    @Override
    public void clearDepthTexture(@NonNull GpuTexture depthTexture, double clearDepth) {
        WM.clear_depth_texture(this.nativeCommandEncoder, ((WgpuTexture) depthTexture).texture, (float) clearDepth);
    }

    @Override
    public void writeToBuffer(@NonNull GpuBufferSlice destination, @NonNull ByteBuffer data) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocate(data.remaining());
            segment.asByteBuffer().put(data.duplicate());
            WM.write_to_buffer(
                    device.getWm(),
                    ((WgpuBuffer) destination.buffer()).getNativeBuffer(),
                    destination.offset(),
                    data.remaining(),
                    segment
            );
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
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocate(source.remaining());
            segment.asByteBuffer().put(source.duplicate());
            WM.write_to_texture(
                    device.getWm(),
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
