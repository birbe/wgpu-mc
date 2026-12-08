package dev.birb.wgpu.backend;

import java.io.ByteArrayOutputStream;
import java.nio.charset.StandardCharsets;

/** Tiny little-endian writer for the Renderpearl bridge specs. */
final class RpSpecWriter {
    private final ByteArrayOutputStream out = new ByteArrayOutputStream();

    void u8(int value) {
        out.write(value & 0xFF);
    }

    void bool(boolean value) {
        u8(value ? 1 : 0);
    }

    void u16(int value) {
        u8(value);
        u8(value >>> 8);
    }

    void u32(int value) {
        u8(value);
        u8(value >>> 8);
        u8(value >>> 16);
        u8(value >>> 24);
    }

    void u64(long value) {
        u32((int) value);
        u32((int) (value >>> 32));
    }

    void f32(float value) {
        u32(Float.floatToRawIntBits(value));
    }

    void f64(double value) {
        u64(Double.doubleToRawLongBits(value));
    }

    void string(String value) {
        byte[] bytes = value.getBytes(StandardCharsets.UTF_8);
        u32(bytes.length);
        out.writeBytes(bytes);
    }

    void bytes(byte[] bytes) {
        u32(bytes.length);
        out.writeBytes(bytes);
    }

    byte[] toByteArray() {
        return out.toByteArray();
    }
}
