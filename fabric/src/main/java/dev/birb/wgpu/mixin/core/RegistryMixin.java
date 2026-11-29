package dev.birb.wgpu.mixin.core;

import dev.birb.wgpu.helper.RegistryCapture;
import net.minecraft.core.Registry;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.resources.ResourceKey;
import net.minecraft.world.level.block.Block;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(Registry.class)
public class RegistryMixin {

    @Inject(
            method = "register(Lnet/minecraft/core/Registry;Lnet/minecraft/resources/ResourceKey;Ljava/lang/Object;)Ljava/lang/Object;",
            at = @At("RETURN")
    )
    private static <V, T extends V> void wgpu$captureBlock(
            Registry<V> registry,
            ResourceKey<V> key,
            T value,
            CallbackInfoReturnable<T> cir
    ) {
        if (registry == BuiltInRegistries.BLOCK && value instanceof Block block) {
            RegistryCapture.capture(block);
        }
    }
}
