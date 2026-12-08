package dev.birb.wgpu.backend;

import com.google.gson.Gson;
import com.google.gson.JsonArray;
import com.google.gson.JsonNull;
import com.google.gson.JsonObject;
import com.mojang.renderpearl.api.pipeline.BlendEquation;
import com.mojang.renderpearl.api.pipeline.ColorTargetState;
import com.mojang.renderpearl.api.pipeline.DepthStencilState;
import com.mojang.renderpearl.api.pipeline.ShaderType;
import com.mojang.renderpearl.api.pipeline.UniformType;
import com.mojang.renderpearl.backend.api.BackendRenderPipeline;
import dev.birb.wgpu.helper.RenderPipelineCapture;
import dev.birb.wm.WM;
import org.jetbrains.annotations.Nullable;
import org.jspecify.annotations.NonNull;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Adapts a Renderpearl backend pipeline into the engine's generic JSON pipeline spec.
 *
 * <p>The backend API flattens bind groups and discards shader defines. We therefore
 * capture the original RenderPipeline at the frontend boundary and emit a complete
 * one-time JSON description, which the Rust side compiles through the same generic
 * pipeline path as engine-owned pipelines.</p>
 */
public class WgpuBackendRenderPipeline implements BackendRenderPipeline {

    private final MemorySegment nativePipeline;
    private final AtomicBoolean closed = new AtomicBoolean();
    private final String name;

    public String getName() {
        return name;
    }

    WgpuBackendRenderPipeline(WgpuDevice device, BackendRenderPipeline.CreateInfo info) {
        this.name = info.name();
        RenderPipelineCapture.Captured captured = RenderPipelineCapture.get(info.name());
        JsonObject root = new JsonObject();
        root.addProperty("name", info.name());

        String directives = captured == null
                ? ""
                : captured.pipeline().getShaderDefines().asSourceDirectives();

        JsonArray shaders = new JsonArray();
        for (BackendRenderPipeline.CreateInfo.Shader shader : info.shaders()) {
            JsonObject entry = new JsonObject();
            entry.addProperty("stage", shader.module().type() == ShaderType.VERTEX ? 0 : 1);
            entry.addProperty("entry", shader.entryPoint());
            entry.addProperty("directives", directives);

            String source = null;
            Object shaderId = null;
            Throwable failure = null;
            if (captured != null) {
                try {
                    shaderId = captured.pipeline().getShaders().get(shader.module().type());
                    if (shaderId != null) {
                        source = captured.source().getShader(
                                (net.minecraft.resources.Identifier) shaderId,
                                shader.module().type());
                    }
                } catch (Throwable throwable) {
                    failure = throwable;
                    source = null;
                }
            }
            if (source == null && System.getenv("WGPU_MC_SHADER_LOG") != null) {
                System.out.println("no GLSL source for " + info.name()
                        + " stage=" + shader.module().type()
                        + " shaderId=" + shaderId
                        + " captured=" + (captured != null)
                        + (failure != null ? " error=" + failure : ""));
            }
            if (source != null) {
                entry.addProperty("source", source);
            }
            entry.add("spirv", bytesToArray(shader.module().spv()));
            shaders.add(entry);
        }
        root.add("shaders", shaders);

        JsonArray vertexBuffers = new JsonArray();
        for (BackendRenderPipeline.CreateInfo.VertexBuffer vb : info.vertexBuffers()) {
            JsonObject entry = new JsonObject();
            entry.addProperty("slot", vb.bufferSlot());
            entry.addProperty("stride", vb.stride());
            entry.addProperty("step_rate", vb.stepRate());
            vertexBuffers.add(entry);
        }
        root.add("vertex_buffers", vertexBuffers);

        JsonArray attribs = new JsonArray();
        for (BackendRenderPipeline.CreateInfo.AttribBinding attrib : info.attribBindings()) {
            JsonObject entry = new JsonObject();
            entry.addProperty("slot", attrib.bufferSlot());
            entry.addProperty("location", attrib.location());
            entry.addProperty("offset", attrib.offset());
            entry.addProperty("format", attrib.format().ordinal());
            attribs.add(entry);
        }
        root.add("attribs", attribs);

        JsonArray bindGroups = new JsonArray();
        if (captured != null) {
            var layouts = captured.pipeline().getBindGroupLayouts();
            for (int set = 0; set < layouts.size(); set++) {
                JsonObject group = new JsonObject();
                group.addProperty("set", set);
                JsonArray uniforms = new JsonArray();
                for (var uniform : layouts.get(set).uniforms()) {
                    JsonObject entry = new JsonObject();
                    entry.addProperty("name", uniform.name());
                    entry.addProperty("kind", switch (uniform.type()) {
                        case UNIFORM_BUFFER -> 0;
                        case TEXEL_BUFFER -> 1;
                        case COMBINED_IMAGE_SAMPLER -> 2;
                        default -> throw new IllegalArgumentException("Unsupported uniform " + uniform);
                    });
                    uniforms.add(entry);
                }
                group.add("uniforms", uniforms);
                bindGroups.add(group);
            }
        }
        root.add("bind_groups", bindGroups);

        JsonArray uniforms = new JsonArray();
        for (var uniform : info.uniforms()) {
            JsonObject entry = new JsonObject();
            entry.addProperty("name", uniform.name());
            entry.addProperty("kind", switch (uniform.type()) {
                case UNIFORM_BUFFER -> 0;
                case TEXEL_BUFFER -> 1;
                case COMBINED_IMAGE_SAMPLER -> 2;
            });
            uniforms.add(entry);
        }
        root.add("uniforms", uniforms);

        root.addProperty("push_constants", info.pushConstantsSize());

        DepthStencilState depth = info.depthStencilState();
        if (depth == null) {
            root.add("depth", JsonNull.INSTANCE);
        } else {
            JsonObject entry = new JsonObject();
            entry.addProperty("write", depth.writeDepth());
            entry.addProperty("test", depth.depthTest().ordinal());
            entry.addProperty("bias_constant", depth.depthBiasConstant());
            entry.addProperty("bias_slope", depth.depthBiasScaleFactor());
            root.add("depth", entry);
        }

        root.addProperty("polygon", info.polygonMode().ordinal());
        root.addProperty("cull", info.cull());
        // Host (Minecraft) geometry follows the GL/Vulkan winding, which is
        // reversed relative to Metal's front-face default.
        root.addProperty("front_face", "cw");

        JsonArray targets = new JsonArray();
        for (@Nullable ColorTargetState target : info.colorTargetStates()) {
            if (target == null) {
                targets.add(JsonNull.INSTANCE);
                continue;
            }
            JsonObject entry = new JsonObject();
            entry.addProperty("format", target.format().ordinal());
            entry.addProperty("write_mask", target.writeMask());
            if (target.blendFunction().isPresent()) {
                var blend = target.blendFunction().get();
                BlendEquation color = blend.color();
                BlendEquation alpha = blend.alpha();
                entry.addProperty("blend", true);
                entry.addProperty("src_color", color.sourceFactor().ordinal());
                entry.addProperty("dst_color", color.destFactor().ordinal());
                entry.addProperty("color_op", color.op().ordinal());
                entry.addProperty("src_alpha", alpha.sourceFactor().ordinal());
                entry.addProperty("dst_alpha", alpha.destFactor().ordinal());
                entry.addProperty("alpha_op", alpha.op().ordinal());
            } else {
                entry.addProperty("blend", false);
            }
            targets.add(entry);
        }
        root.add("targets", targets);
        root.addProperty("topology", info.primitiveTopology().ordinal());

        byte[] json = new Gson().toJson(root).getBytes(StandardCharsets.UTF_8);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocateFrom(java.lang.foreign.ValueLayout.JAVA_BYTE, json);
            this.nativePipeline = WM.rp_compile_pipeline(device.getWm(), segment, json.length);
        }
    }

    private static JsonArray bytesToArray(ByteBuffer buffer) {
        JsonArray array = new JsonArray();
        ByteBuffer copy = buffer.duplicate();
        copy.rewind();
        while (copy.hasRemaining()) {
            array.add(copy.get() & 0xff);
        }
        return array;
    }

    @Nullable
    BackendRenderPipeline finishCompile() {
        // Keep going even when the native pipeline failed: the frontend treats a
        // null pipeline as a fatal "required shader program missing" error and
        // aborts the whole resource reload. A failed pipeline instead binds as a
        // null native handle, which makes its draws no-ops.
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
        return nativePipeline == null ? MemorySegment.NULL : nativePipeline;
    }
}
