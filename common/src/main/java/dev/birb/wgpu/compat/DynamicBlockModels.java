package dev.birb.wgpu.compat;

import dev.birb.wgpu.backend.WmNative;
import net.minecraft.client.Minecraft;
import net.minecraft.client.renderer.chunk.RenderSectionRegion;
import net.minecraft.core.BlockPos;
import net.minecraft.core.SectionPos;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Tracks block positions whose model is a NeoForge {@code DynamicBlockStateModel}
 * but which the engine could not bake from blockstate JSON.
 *
 * <p>The engine's mesher only understands static, position-independent models.
 * Dynamic models (AE2 cable buses, connected glass, crafting cubes, ...) have to
 * be evaluated through vanilla's model pipeline instead. The section compiler
 * already walks every block, so capture those positions there and let the
 * renderer submit them each frame.</p>
 */
public final class DynamicBlockModels {

    private static final Map<Long, List<BlockPos>> SECTIONS = new ConcurrentHashMap<>();
    private static final Map<BlockState, Boolean> IS_DYNAMIC = new ConcurrentHashMap<>();

    private static final Class<?> NOT_FOUND = Object.class;
    private static final Class<?> DYNAMIC_MODEL_CLASS = findDynamicModelClass();

    private DynamicBlockModels() {
    }

    private static Class<?> findDynamicModelClass() {
        try {
            return Class.forName("net.neoforged.neoforge.client.model.DynamicBlockStateModel");
        } catch (Throwable ignored) {
            return NOT_FOUND;
        }
    }

    /**
     * Replace the captured dynamic-block list for one section. Called from the
     * section compiler, possibly on a worker thread.
     */
    public static void capture(SectionPos section, RenderSectionRegion region) {
        List<BlockPos> blocks = null;
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        int minX = section.minBlockX();
        int minY = section.minBlockY();
        int minZ = section.minBlockZ();

        for (int y = 0; y < 16; y++) {
            for (int z = 0; z < 16; z++) {
                for (int x = 0; x < 16; x++) {
                    pos.set(minX + x, minY + y, minZ + z);
                    BlockState state = region.getBlockState(pos);
                    if (state.isAir() || !isDynamic(state)) {
                        continue;
                    }
                    if (engineRenders(state)) {
                        continue;
                    }
                    if (blocks == null) {
                        blocks = new ArrayList<>();
                    }
                    blocks.add(pos.immutable());
                }
            }
        }

        long key = section.asLong();
        if (blocks == null) {
            SECTIONS.remove(key);
        } else {
            SECTIONS.put(key, List.copyOf(blocks));
        }
    }

    /** Dynamic-block positions captured for a section, or {@code null}. */
    public static List<BlockPos> blocks(long sectionNode) {
        return SECTIONS.get(sectionNode);
    }

    /** Drop captured state on a resource reload or when leaving a world. */
    public static void clear() {
        SECTIONS.clear();
        IS_DYNAMIC.clear();
    }

    private static boolean isDynamic(BlockState state) {
        Boolean cached = IS_DYNAMIC.get(state);
        if (cached != null) {
            return cached;
        }

        boolean dynamic = false;
        if (DYNAMIC_MODEL_CLASS != NOT_FOUND) {
            try {
                Object model = Minecraft.getInstance()
                        .getModelManager()
                        .getBlockStateModelSet()
                        .get(state);
                dynamic = DYNAMIC_MODEL_CLASS.isInstance(model);
            } catch (Throwable ignored) {
                // Models may not be available yet during the first section
                // compiles; a later recompile after the resource reload captures
                // the section again.
            }
        }

        IS_DYNAMIC.put(state, dynamic);
        return dynamic;
    }

    private static boolean engineRenders(BlockState state) {
        try {
            return WmNative.engineRendersState(Block.getId(state));
        } catch (Throwable ignored) {
            // If the query is unavailable, do not risk drawing the model twice.
            return true;
        }
    }
}
