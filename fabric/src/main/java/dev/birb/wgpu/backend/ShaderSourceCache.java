package dev.birb.wgpu.backend;

import java.nio.ByteBuffer;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * Captures the GLSL source that Renderpearl is about to compile, keyed by the
 * resulting SPIR-V hash. The backend can then recompile the shimmed GLSL instead of
 * consuming the combined-sampler SPIR-V that naga rejects.
 */
public final class ShaderSourceCache {

    public record Entry(String source, String directives) {
    }

    private static final Map<String, Entry> SOURCES = new ConcurrentHashMap<>();

    private ShaderSourceCache() {
    }

    public static void put(ByteBuffer spv, String source, String directives) {
        SOURCES.put(hash(spv), new Entry(source, directives));
    }

    public static Entry get(ByteBuffer spv) {
        return SOURCES.get(hash(spv));
    }

    private static String hash(ByteBuffer spv) {
        try {
            MessageDigest digest = MessageDigest.getInstance("SHA-256");
            ByteBuffer copy = spv.duplicate();
            copy.rewind();
            byte[] bytes = new byte[copy.remaining()];
            copy.get(bytes);
            return HexFormat.of().formatHex(digest.digest(bytes));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException(e);
        }
    }
}
