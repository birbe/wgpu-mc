package dev.birb.wgpu.backend;

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;

/**
 * Hand-written Panama handles for hot calls whose array arguments should be
 * passed to Rust without an intermediate native copy.
 *
 * <p>jextract generates plain downcall handles, which reject heap-backed
 * {@link MemorySegment}s ("Heap segment not allowed"). These handles use
 * {@link Linker.Option#critical(boolean)} with heap access enabled, so a Java
 * primitive array can be pinned for the duration of the call and passed as a
 * raw pointer. That is the same zero-copy behaviour the old JNI critical
 * region provided, without the JNI overhead.</p>
 */
public final class WmNative {

    private WmNative() {
    }

    private static final class Handles {
        static final MethodHandle BAKE_SECTION_SIMPLE;
        static final MethodHandle SET_MATRIX;
        static final MethodHandle ENGINE_RENDERS_STATE;

        static {
            Linker linker = Linker.nativeLinker();
            SymbolLookup lookup = SymbolLookup.loaderLookup();
            BAKE_SECTION_SIMPLE = linker.downcallHandle(
                    lookup.findOrThrow("bake_section_simple"),
                    FunctionDescriptor.ofVoid(
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG
                    ),
                    Linker.Option.critical(true)
            );
            SET_MATRIX = linker.downcallHandle(
                    lookup.findOrThrow("set_matrix"),
                    FunctionDescriptor.ofVoid(
                            ValueLayout.JAVA_INT,
                            ValueLayout.ADDRESS,
                            ValueLayout.JAVA_LONG
                    ),
                    Linker.Option.critical(true)
            );
            ENGINE_RENDERS_STATE = linker.downcallHandle(
                    lookup.findOrThrow("engine_renders_state"),
                    FunctionDescriptor.of(
                            ValueLayout.JAVA_INT,
                            ValueLayout.JAVA_INT
                    )
            );
        }
    }

    /**
     * Feed one section payload. The array is pinned for the duration of the
     * native call; Rust copies everything it needs before returning.
     */
    public static void bakeSectionSimple(int x, int y, int z, byte[] payload) {
        try {
            Handles.BAKE_SECTION_SIMPLE.invokeExact(
                    x,
                    y,
                    z,
                    MemorySegment.ofArray(payload),
                    (long) payload.length
            );
        } catch (Throwable error) {
            throw new RuntimeException("bake_section_simple failed", error);
        }
    }

    /**
     * Whether the engine has a baked model for this global block-state id.
     * Engine-unsupported states (custom model loaders) return {@code false}.
     */
    public static boolean engineRendersState(int globalId) {
        try {
            return (int) Handles.ENGINE_RENDERS_STATE.invokeExact(globalId) != 0;
        } catch (Throwable error) {
            throw new RuntimeException("engine_renders_state failed", error);
        }
    }

    /** Upload one engine matrix from a host float[16]. */
    public static void setMatrix(int id, float[] values) {
        try {
            Handles.SET_MATRIX.invokeExact(
                    id,
                    MemorySegment.ofArray(values),
                    (long) values.length
            );
        } catch (Throwable error) {
            throw new RuntimeException("set_matrix failed", error);
        }
    }
}
