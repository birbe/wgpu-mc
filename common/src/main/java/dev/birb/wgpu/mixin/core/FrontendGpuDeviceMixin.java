package dev.birb.wgpu.mixin.core;

import com.mojang.renderpearl.api.pipeline.CompiledRenderPipeline;
import com.mojang.renderpearl.api.pipeline.RenderPipeline;
import com.mojang.renderpearl.api.pipeline.ShaderSource;
import com.mojang.renderpearl.frontend.FrontendGpuDevice;
import dev.birb.wgpu.helper.RenderPipelineCapture;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;

@Mixin(FrontendGpuDevice.class)
public class FrontendGpuDeviceMixin {
    @Inject(method = "compilePipeline", at = @At("HEAD"))
    private void wgpu$capturePipeline(
            RenderPipeline pipeline,
            ShaderSource source,
            Executor executor,
            CallbackInfoReturnable<CompletableFuture<CompiledRenderPipeline.Pending>> cir
    ) {
        RenderPipelineCapture.capture(pipeline, source);
    }
}
