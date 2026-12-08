package dev.birb.wgpu.backend;

import dev.birb.wgpu.WgpuMcMod;

import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.buffers.GpuBufferSlice;
import com.mojang.renderpearl.api.commands.GpuQueryPool;
import com.mojang.renderpearl.api.commands.RenderPass;
import com.mojang.renderpearl.api.commands.RenderPassDescriptor;
import com.mojang.renderpearl.backend.api.BackendRenderPipeline;
import com.mojang.renderpearl.api.pipeline.IndexType;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.api.RenderPassBackend;
import com.mojang.renderpearl.util.TextureViewAndSampler;
import dev.birb.wm.WM;
import lombok.Getter;
import org.joml.Vector4fc;
import org.jspecify.annotations.NonNull;
import org.jspecify.annotations.Nullable;
import org.lwjgl.PointerBuffer;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.nio.IntBuffer;
import java.util.Collection;
import java.util.Objects;
import java.util.Optional;
import java.util.OptionalDouble;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.Supplier;

public class WgpuRenderPass implements RenderPassBackend {

    private static final int MAGIC = 0x53535750; // "PWSS"
    private static final int VERSION = 1;

    private final MemorySegment nativePass;
    private final WgpuDevice device;
    private final AtomicBoolean closed = new AtomicBoolean();
    private final int scissorX;
    private final int scissorY;
    private final int scissorWidth;
    private final int scissorHeight;
    /**
     * Offscreen item-atlas passes receive GL-style (bottom-left) scissor rects;
     * wgpu expects top-left. Screen GUI passes are already top-left, so the
     * flip must not be applied globally (doing so hides the whole GUI).
     */
    private final boolean flipScissor;
    private static volatile WgpuRenderPass current;
    private static final java.util.concurrent.atomic.AtomicInteger LOGGED = new java.util.concurrent.atomic.AtomicInteger();

    public WgpuRenderPass(WgpuDevice device, WgpuCommandEncoder encoder, RenderPassDescriptor descriptor) {
        this.device = device;

        RenderPass.RenderArea area = descriptor.renderArea();
        if (area != null) {
            this.scissorX = area.x();
            this.scissorY = area.y();
            this.scissorWidth = area.width();
            this.scissorHeight = area.height();
        } else {
            int width = 0;
            int height = 0;
            for (RenderPassDescriptor.Attachment<Optional<Vector4fc>> attachment : descriptor.colorAttachments()) {
                if (attachment != null && attachment.textureView() != null) {
                    width = attachment.textureView().getWidth(0);
                    height = attachment.textureView().getHeight(0);
                    break;
                }
            }
            this.scissorX = 0;
            this.scissorY = 0;
            this.scissorWidth = width;
            this.scissorHeight = height;
        }

        String label = null;
        try {
            label = descriptor.label() == null ? null : descriptor.label().get();
        } catch (Throwable ignored) {
        }
        this.flipScissor = label != null
                && label.toLowerCase(java.util.Locale.ROOT).contains("item atlas");

        RpSpecWriter writer = new RpSpecWriter();
        if (System.getenv("WGPU_MC_PASS_LOG") != null && LOGGED.getAndIncrement() < 60) {
            StringBuilder sb = new StringBuilder("pass attachments:");
            int index = 0;
            for (RenderPassDescriptor.Attachment<Optional<Vector4fc>> attachment : descriptor.colorAttachments()) {
                sb.append(" [").append(index++).append("]=");
                sb.append(attachment == null || attachment.textureView() == null
                        ? "null"
                        : Long.toHexString(((WgpuTexture) attachment.textureView().texture()).texture.address()));
            }
            var depth = descriptor.depthAttachment();
            sb.append(" depth=").append(depth == null || depth.textureView() == null
                    ? "null"
                    : Long.toHexString(((WgpuTexture) depth.textureView().texture()).texture.address()));
            System.out.println(sb);
        }
        writer.u32(MAGIC);
        writer.u16(VERSION);
        writer.u32(descriptor.colorAttachments().size());
        for (RenderPassDescriptor.Attachment<Optional<Vector4fc>> attachment : descriptor.colorAttachments()) {
            if (attachment == null) {
                writer.u64(0);
                writer.bool(false);
                continue;
            }
            writer.u64(((WgpuTextureView) attachment.textureView()).getNative().address());
            if (attachment.clearValue().isPresent()) {
                Vector4fc clear = attachment.clearValue().get();
                writer.bool(true);
                writer.f32(clear.x());
                writer.f32(clear.y());
                writer.f32(clear.z());
                writer.f32(clear.w());
            } else {
                writer.bool(false);
            }
        }

        var depthAttachment = descriptor.depthAttachment();
        writer.bool(depthAttachment != null);
        if (depthAttachment != null) {
            writer.u64(((WgpuTextureView) depthAttachment.textureView()).getNative().address());
            if (depthAttachment.clearValue().isPresent()) {
                writer.bool(true);
                writer.f64(depthAttachment.clearValue().getAsDouble());
            } else {
                writer.bool(false);
            }
        }

        byte[] spec = writer.toByteArray();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocateFrom(ValueLayout.JAVA_BYTE, spec);
            this.nativePass = WM.rp_create_render_pass(encoder.getNativeCommandEncoder(), segment, spec.length);
        }
        current = this;
    }

    public static @Nullable WgpuRenderPass current() {
        return current;
    }

    public void renderEngine() {
        WgpuDevice device = this.device;
        if (device.getScene() != null && device.getScene().address() != 0L) {
            WM.render_engine_into_pass(device.getWm(), device.getScene(), this.nativePass);
        }
    }

    public MemorySegment getNativePass() {
        return nativePass;
    }

    @Override
    public void pushDebugGroup(@NonNull Supplier<String> label) {
    }

    @Override
    public void popDebugGroup() {
    }

    private String currentPipeline = "";
    private static final java.util.concurrent.atomic.AtomicInteger TEX_BIND_LOGS =
            new java.util.concurrent.atomic.AtomicInteger();

    @Override
    public void setPipeline(@NonNull BackendRenderPipeline pipeline) {
        WgpuBackendRenderPipeline wgpuPipeline = (WgpuBackendRenderPipeline) pipeline;
        this.currentPipeline = wgpuPipeline.getName();
        WM.rp_bind_pipeline(this.nativePass, wgpuPipeline.getNativePipeline());
    }

    @Override
    public void setUniform(int index, @Nullable Object value) {
        if (value instanceof GpuBufferSlice slice) {
            WM.rp_set_uniform_buffer(
                    this.nativePass,
                    index,
                    ((WgpuBuffer) slice.buffer()).getNativeBuffer(),
                    slice.offset(),
                    slice.length()
            );
        } else if (value instanceof TextureViewAndSampler texture) {
            if (System.getenv("WGPU_MC_TEX_BIND_LOG") != null
                    && currentPipeline.toLowerCase().contains("item")
                    && TEX_BIND_LOGS.getAndIncrement() % 20 == 0) {
                WgpuTextureView view = (WgpuTextureView) texture.view();
                WgpuMcMod.LOGGER.info(
                        "texture bind: pipeline={} index={} size={}x{} mips={} format={}",
                        currentPipeline,
                        index,
                        view.getWidth(0),
                        view.getHeight(0),
                        view.mipLevels(),
                        view.texture().getFormat()
                );
            }
            WM.rp_set_uniform_texture(
                    this.nativePass,
                    index,
                    ((WgpuTextureView) texture.view()).getNative(),
                    ((WgpuSampler) texture.sampler()).getNativeSampler()
            );
        } else if (value != null) {
            throw new IllegalArgumentException("Unsupported uniform value " + value.getClass());
        }
    }

    @Override
    public void pushConstants(@NonNull ByteBuffer value) {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocate(value.remaining());
            segment.asByteBuffer().put(value.duplicate());
            WM.rp_push_constants(this.nativePass, segment, value.remaining());
        }
    }

    public void setViewport(int x, int y, int width, int height) {
        WM.rp_set_viewport(this.nativePass, x, y, width, height);
    }

    /**
     * Offscreen item-atlas passes get GL-style bottom-left rects; flip them to
     * wgpu's top-left framebuffer coordinates. Other passes are passed through.
     */
    private void applyScissor(int x, int y, int width, int height) {
        if (width <= 0 || height <= 0) {
            return;
        }
        if (!this.flipScissor) {
            WM.rp_set_scissor(this.nativePass, x, y, width, height);
            return;
        }
        int targetHeight = this.scissorHeight;
        int flippedY = targetHeight - (y + height);
        if (flippedY < 0) {
            height += flippedY;
            flippedY = 0;
        }
        height = Math.min(height, targetHeight - flippedY);
        if (height <= 0) {
            return;
        }
        WM.rp_set_scissor(this.nativePass, x, flippedY, width, height);
    }

    @Override
    public void enableScissor(int x, int y, int width, int height) {
        applyScissor(x, y, width, height);
    }

    @Override
    public void disableScissor() {
        if (this.scissorWidth > 0 && this.scissorHeight > 0) {
            applyScissor(this.scissorX, this.scissorY, this.scissorWidth, this.scissorHeight);
        }
    }

    @Override
    public void setVertexBuffer(int slot, @Nullable GpuBufferSlice vertexBuffer) {
        if (vertexBuffer == null) {
            return;
        }
        WM.rp_set_vertex_buffer(
                this.nativePass,
                slot,
                ((WgpuBuffer) vertexBuffer.buffer()).getNativeBuffer(),
                vertexBuffer.offset(),
                vertexBuffer.length()
        );
    }

    @Override
    public void setIndexBuffer(@NonNull GpuBuffer indexBuffer, @NonNull IndexType indexType) {
        WM.rp_set_index_buffer(this.nativePass, ((WgpuBuffer) indexBuffer).getNativeBuffer(), indexType.ordinal());
    }

    @Override
    public void drawIndexed(int indexCount, int instanceCount, int firstIndex, int vertexOffset, int firstInstance) {
        WM.rp_draw_indexed(this.device.getWm(), this.nativePass, indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
    }

    @Override
    public void multiDrawIndexed(@NonNull IntBuffer drawParameters, int instanceCount, int firstInstance, int drawCount) {
        int base = drawParameters.position();
        for (int i = 0; i < drawCount; i++) {
            int indexCount = drawParameters.get(base + i * 3);
            int firstIndex = drawParameters.get(base + i * 3 + 1);
            int vertexOffset = drawParameters.get(base + i * 3 + 2);
            this.drawIndexed(indexCount, instanceCount, firstIndex, vertexOffset, firstInstance);
        }
    }

    @Override
    public void multiDrawIndexed(@NonNull PointerBuffer firstIndexOffsets, @NonNull IntBuffer indexCounts, @NonNull IntBuffer vertexOffsets, int drawCount) {
        for (int i = 0; i < drawCount; i++) {
            this.drawIndexed(
                    indexCounts.get(indexCounts.position() + i),
                    1,
                    0,
                    vertexOffsets.get(vertexOffsets.position() + i),
                    (int) firstIndexOffsets.get(firstIndexOffsets.position() + i)
            );
        }
    }

    @Override
    public void drawIndexedIndirect(@NonNull GpuBufferSlice commands, int drawCount) {
        WM.rp_draw_indexed_indirect(
                this.device.getWm(),
                this.nativePass,
                ((WgpuBuffer) commands.buffer()).getNativeBuffer(),
                commands.offset(),
                drawCount
        );
    }

    @Override
    public void draw(int vertexCount, int instanceCount, int firstVertex, int firstInstance) {
        WM.rp_draw(this.device.getWm(), this.nativePass, vertexCount, instanceCount, firstVertex, firstInstance);
    }

    @Override
    public void multiDraw(@NonNull IntBuffer drawParameters, int instanceCount, int firstInstance, int drawCount) {
        int base = drawParameters.position();
        for (int i = 0; i < drawCount; i++) {
            this.draw(
                    drawParameters.get(base + i * 3),
                    instanceCount,
                    drawParameters.get(base + i * 3 + 1),
                    firstInstance
            );
        }
    }

    @Override
    public void multiDraw(@NonNull IntBuffer firstVertices, @NonNull IntBuffer vertexCounts, int drawCount) {
        for (int i = 0; i < drawCount; i++) {
            this.draw(
                    vertexCounts.get(vertexCounts.position() + i),
                    1,
                    firstVertices.get(firstVertices.position() + i),
                    0
            );
        }
    }

    @Override
    public void drawIndirect(@NonNull GpuBufferSlice commands, int drawCount) {
        WM.rp_draw_indirect(
                this.device.getWm(),
                this.nativePass,
                ((WgpuBuffer) commands.buffer()).getNativeBuffer(),
                commands.offset(),
                drawCount
        );
    }

    @Override
    public void writeTimestamp(@NonNull GpuQueryPool pool, int index) {
    }

    public void close() {
        if (!closed.compareAndExchange(false, true)) {
            WM.rp_drop_render_pass(this.nativePass);
            if (current == this) {
                current = null;
            }
        }
    }
}
