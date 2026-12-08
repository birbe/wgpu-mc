package dev.birb.wgpu.helper;

import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.Property;

import java.util.ArrayList;
import java.util.List;

/**
 * Collects block states during registry bootstrap. The payload is pushed to Rust in
 * one bulk call; Rust owns the state-id to engine-key mapping from then on.
 */
public final class RegistryCapture {

    private record Entry(int globalId, String blockName, String stateKey) {
    }

    private static final List<Entry> ENTRIES = new ArrayList<>();

    private RegistryCapture() {
    }

    /**
     * Captures the already-populated built-in block registry.
     *
     * Mixing into {@code Registry} is not allowed because it is an interface; the
     * registry is complete by the time the render backend is created, so iterate it
     * directly. This is idempotent and can be retried if called during early boot.
     */
    public static synchronized void captureAll() {
        if (!ENTRIES.isEmpty()) {
            return;
        }
        for (Block block : BuiltInRegistries.BLOCK) {
            capture(block);
        }
    }

    public static synchronized void capture(Block block) {
        String blockName = BuiltInRegistries.BLOCK.getKey(block).toString();
        for (BlockState state : block.getStateDefinition().getPossibleStates()) {
            StringBuilder key = new StringBuilder();
            for (Property<?> property : state.getProperties()) {
                if (key.length() > 0) {
                    key.append(',');
                }
                key.append(property.getName()).append('=').append(valueName(state, property));
            }
            ENTRIES.add(new Entry(Block.getId(state), blockName, key.toString()));
        }
    }

    @SuppressWarnings({"rawtypes", "unchecked"})
    private static String valueName(BlockState state, Property<?> property) {
        Comparable value = state.getValue((Property) property);
        return ((Property) property).getName(value);
    }

    public static synchronized String payload() {
        captureAll();
        StringBuilder builder = new StringBuilder(ENTRIES.size() * 48);
        for (Entry entry : ENTRIES) {
            builder.append(entry.globalId())
                    .append('\t')
                    .append(entry.blockName())
                    .append('\t')
                    .append(entry.stateKey())
                    .append('\n');
        }
        return builder.toString();
    }

    public static synchronized int size() {
        return ENTRIES.size();
    }
}
