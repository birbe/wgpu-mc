package dev.birb.wgpu;

import dev.birb.wgpu.rust.WgpuNative;
import net.fabricmc.fabric.api.resource.IdentifiableResourceReloadListener;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.resources.PreparableReloadListener;
import net.minecraft.server.packs.resources.ResourceManager;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;

/**
 * Re-bakes the block registry and reloads the engine shader graph once
 * Minecraft's resources are available.
 *
 * <p>{@code create_device} runs before the resource manager can resolve
 * blockstates/models into the mod's {@code assets/wgpu_mc} namespace, so the
 * first bake and shader load are only a bootstrap. This listener repeats both
 * at the end of every client resource reload.</p>
 */
public final class EngineReloadListener implements IdentifiableResourceReloadListener {

    private static final Identifier ID = Identifier.fromNamespaceAndPath("wgpu_mc", "engine_reload");

    @Override
    public Identifier getFabricId() {
        return ID;
    }

    @Override
    public CompletableFuture<Void> reload(
            SharedState sharedState,
            Executor prepareExecutor,
            PreparationBarrier barrier,
            Executor reloadExecutor
    ) {
        return barrier.wait(sharedState).thenRunAsync(() -> {
            try {
                boolean available = WgpuNative.reloadEngine();
                WgpuMcMod.requestGeometryInvalidation();
                WgpuMcMod.LOGGER.info("wgpu-mc engine reloaded; terrain pipeline available: {}", available);
            } catch (Throwable throwable) {
                WgpuMcMod.LOGGER.error("wgpu-mc engine reload failed", throwable);
            }
        }, reloadExecutor);
    }
}
