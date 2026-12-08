package dev.birb.wgpu.fabric;

import dev.birb.wgpu.EngineReloadListener;
import net.fabricmc.fabric.api.resource.IdentifiableResourceReloadListener;
import net.minecraft.resources.Identifier;

import java.util.concurrent.CompletableFuture;
import java.util.concurrent.Executor;

/** Fabric wrapper that exposes the common reload listener under a stable ID. */
public final class FabricEngineReloadListener implements IdentifiableResourceReloadListener {

    private final EngineReloadListener delegate = new EngineReloadListener();

    @Override
    public Identifier getFabricId() {
        return EngineReloadListener.ID;
    }

    @Override
    public CompletableFuture<Void> reload(
            SharedState sharedState,
            Executor prepareExecutor,
            PreparationBarrier barrier,
            Executor reloadExecutor
    ) {
        return delegate.reload(sharedState, prepareExecutor, barrier, reloadExecutor);
    }
}
