package dev.birb.wgpu.mixin.shader;

import com.mojang.renderpearl.api.pipeline.ShaderSource;
import com.mojang.renderpearl.api.pipeline.ShaderType;
import com.mojang.renderpearl.backend.api.SpvModule;
import com.mojang.renderpearl.frontend.shaders.GlslCompiler;
import dev.birb.wgpu.backend.ShaderSourceCache;
import net.minecraft.client.renderer.ShaderDefines;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(GlslCompiler.class)
public class GlslCompilerMixin {

    @Inject(method = "compileToSpv", at = @At("RETURN"))
    private void wgpu$captureSource(
            String name,
            String source,
            ShaderType type,
            ShaderDefines defines,
            ShaderSource shaderSource,
            CallbackInfoReturnable<SpvModule> cir
    ) {
        SpvModule module = cir.getReturnValue();
        if (module != null) {
            ShaderSourceCache.put(module.spv(), source, defines.asSourceDirectives());
        }
    }
}
