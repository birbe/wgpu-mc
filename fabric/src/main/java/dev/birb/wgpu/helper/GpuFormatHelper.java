package dev.birb.wgpu.helper;

import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.pipeline.BlendFactor;
import com.mojang.renderpearl.api.pipeline.BlendOp;

public class GpuFormatHelper {

    /**
     * The Rust bridge uses the Renderpearl enum ordinal directly. Keep this in one
     * place so a mapping change is a single edit.
     */
    public static int gpuFormatToRustOrdinal(GpuFormat format) {
        return format.ordinal();
    }

    public static int blendFactorToRustEnum(BlendFactor factor) {
        return factor.ordinal();
    }

    public static int blendOpToRustEnum(BlendOp op) {
        return op.ordinal();
    }
}
