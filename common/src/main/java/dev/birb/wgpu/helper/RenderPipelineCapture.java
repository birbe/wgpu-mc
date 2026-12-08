package dev.birb.wgpu.helper;

import com.mojang.renderpearl.api.pipeline.RenderPipeline;
import com.mojang.renderpearl.api.pipeline.ShaderSource;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/** Captures the original Renderpearl pipeline and shader source before backend flattening. */
public final class RenderPipelineCapture {
    public record Captured(RenderPipeline pipeline, ShaderSource source) {
    }

    private static final Map<String, Captured> PIPELINES = new ConcurrentHashMap<>();

    private RenderPipelineCapture() {
    }

    public static void capture(RenderPipeline pipeline, ShaderSource source) {
        PIPELINES.put(pipeline.getLocation().toString(), new Captured(pipeline, source));
    }

    public static Captured get(String name) {
        return PIPELINES.get(name);
    }
}
