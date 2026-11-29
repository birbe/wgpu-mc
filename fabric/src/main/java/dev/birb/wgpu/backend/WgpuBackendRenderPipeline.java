package dev.birb.wgpu.backend;

import com.mojang.renderpearl.api.pipeline.BlendEquation;
import com.mojang.renderpearl.api.pipeline.ColorTargetState;
import com.mojang.renderpearl.api.pipeline.DepthStencilState;
import com.mojang.renderpearl.api.pipeline.ShaderType;
import com.mojang.renderpearl.api.pipeline.UniformType;
import com.mojang.renderpearl.backend.api.BackendRenderPipeline;
import dev.birb.wm.WM;
import org.jetbrains.annotations.Nullable;
import org.jspecify.annotations.NonNull;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.util.concurrent.atomic.AtomicBoolean;

public class WgpuBackendRenderPipeline implements BackendRenderPipeline {

    private static final int MAGIC = 0x504D5750; // "PWMP"
    private static final int VERSION = 1;

    private final MemorySegment nativePipeline;
    private final AtomicBoolean closed = new AtomicBoolean();

    WgpuBackendRenderPipeline(WgpuDevice device, BackendRenderPipeline.CreateInfo info) {
        RpSpecWriter writer = new RpSpecWriter();
        writer.u32(MAGIC);
        writer.u16(VERSION);
        writer.string(info.name());

        writer.u32(info.shaders().size());
        for (BackendRenderPipeline.CreateInfo.Shader shader : info.shaders()) {
            writer.u32(shader.module().type() == ShaderType.VERTEX ? 0 : 1);
            writer.string(shader.entryPoint());
            ByteBuffer spv = shader.module().spv().duplicate();
            spv.rewind();
            ShaderSourceCache.Entry glsl = ShaderSourceCache.get(spv);
            if (glsl != null) {
                writer.u8(1);
                writer.string(glsl.source());
                writer.string(glsl.directives());
            } else {
                writer.u8(0);
                byte[] bytes = new byte[spv.remaining()];
                spv.duplicate().get(bytes);
                writer.bytes(bytes);
            }
        }

        writer.u32(info.vertexBuffers().size());
        for (BackendRenderPipeline.CreateInfo.VertexBuffer vertexBuffer : info.vertexBuffers()) {
            writer.u32(vertexBuffer.bufferSlot());
            writer.u32(vertexBuffer.stride());
            writer.u32(vertexBuffer.stepRate());
        }

        writer.u32(info.attribBindings().size());
        for (BackendRenderPipeline.CreateInfo.AttribBinding binding : info.attribBindings()) {
            writer.u32(binding.bufferSlot());
            writer.u32(binding.location());
            writer.u32(binding.offset());
            writer.u32(binding.format().ordinal());
        }

        writer.u32(info.uniforms().size());
        for (var uniform : info.uniforms()) {
            writer.string(uniform.name());
            writer.u32(switch (uniform.type()) {
                case UNIFORM_BUFFER -> 0;
                case TEXEL_BUFFER -> 1;
                case COMBINED_IMAGE_SAMPLER -> 2;
            });
            writer.u32(uniform.gpuFormat() == null ? 0 : uniform.gpuFormat().ordinal());
        }

        writer.u32(info.pushConstantsSize());

        DepthStencilState depth = info.depthStencilState();
        writer.bool(depth != null);
        if (depth != null) {
            writer.bool(depth.writeDepth());
            writer.u32(depth.depthTest().ordinal());
            writer.f32(depth.depthBiasConstant());
            writer.f32(depth.depthBiasScaleFactor());
        }

        writer.u32(info.polygonMode().ordinal());
        writer.bool(info.cull());

        writer.u32(info.colorTargetStates().size());
        for (@Nullable ColorTargetState target : info.colorTargetStates()) {
            if (target == null) {
                writer.u32(0);
                writer.u32(0);
                writer.bool(false);
                continue;
            }
            writer.u32(target.format().ordinal());
            writer.u32(target.writeMask());
            if (target.blendFunction().isPresent()) {
                var blend = target.blendFunction().get();
                BlendEquation color = blend.color();
                BlendEquation alpha = blend.alpha();
                writer.bool(true);
                writer.u32(color.sourceFactor().ordinal());
                writer.u32(color.destFactor().ordinal());
                writer.u32(color.op().ordinal());
                writer.u32(alpha.sourceFactor().ordinal());
                writer.u32(alpha.destFactor().ordinal());
                writer.u32(alpha.op().ordinal());
            } else {
                writer.bool(false);
            }
        }

        writer.u32(info.primitiveTopology().ordinal());

        byte[] spec = writer.toByteArray();
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocateFrom(java.lang.foreign.ValueLayout.JAVA_BYTE, spec);
            this.nativePipeline = WM.rp_compile_pipeline(device.getWm(), segment, spec.length);
        }
    }

    @Nullable
    BackendRenderPipeline finishCompile() {
        if (this.nativePipeline == null || this.nativePipeline.address() == 0L) {
            return null;
        }
        return this;
    }

    @Override
    public boolean isClosed() {
        return closed.get() || nativePipeline == null || nativePipeline.address() == 0L;
    }

    @Override
    public void close() {
        if (!closed.compareAndExchange(false, true) && nativePipeline != null && nativePipeline.address() != 0L) {
            WM.rp_drop_pipeline(nativePipeline);
        }
    }

    @NonNull
    MemorySegment getNativePipeline() {
        if (isClosed()) {
            throw new IllegalStateException("Pipeline is closed");
        }
        return nativePipeline;
    }
}
