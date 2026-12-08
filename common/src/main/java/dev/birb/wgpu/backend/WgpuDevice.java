package dev.birb.wgpu.backend;

import com.mojang.renderpearl.api.GpuFormat;
import com.mojang.renderpearl.api.buffers.GpuBuffer;
import com.mojang.renderpearl.api.commands.GpuQueryPool;
import com.mojang.renderpearl.api.device.DeviceFeatures;
import com.mojang.renderpearl.api.device.DeviceInfo;
import com.mojang.renderpearl.api.device.DeviceLimits;
import com.mojang.renderpearl.api.device.DeviceType;
import com.mojang.renderpearl.api.device.GpuDebugOptions;
import com.mojang.renderpearl.api.device.HintsAndWorkarounds;
import com.mojang.renderpearl.backend.api.GpuSurfaceBackend;
import com.mojang.renderpearl.backend.api.BackendRenderPipeline;
import com.mojang.renderpearl.api.textures.AddressMode;
import com.mojang.renderpearl.api.textures.FilterMode;
import com.mojang.renderpearl.api.textures.GpuSampler;
import com.mojang.renderpearl.api.textures.GpuTexture;
import com.mojang.renderpearl.api.textures.GpuTextureView;
import com.mojang.renderpearl.backend.api.CommandEncoderBackend;
import com.mojang.renderpearl.backend.api.GpuDeviceBackend;
import dev.birb.wgpu.rust.WgpuNative;
import dev.birb.wm.WM;
import lombok.Getter;
import org.jetbrains.annotations.Nullable;
import org.jspecify.annotations.NonNull;

import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.ByteBuffer;
import java.util.List;
import java.util.OptionalDouble;
import java.util.OptionalLong;
import java.util.Set;
import java.util.function.BooleanSupplier;
import java.util.function.Supplier;

public class WgpuDevice implements GpuDeviceBackend {

    private static volatile WgpuDevice INSTANCE;

    private final MemorySegment wm;
    private MemorySegment scene = MemorySegment.NULL;
    private int lastViewDistance = -1;
    private WgpuCommandEncoder commandEncoder;

    public WgpuDevice(GpuDebugOptions debugOptions) {
        INSTANCE = this;
        this.wm = MemorySegment.ofAddress(WgpuNative.create_device());
        dev.birb.wgpu.helper.RegistryCapture.captureAll();
        byte[] states = dev.birb.wgpu.helper.RegistryCapture.payload()
                .getBytes(java.nio.charset.StandardCharsets.UTF_8);
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment segment = arena.allocate(states.length);
            MemorySegment.copy(states, 0, segment, ValueLayout.JAVA_BYTE, 0, states.length);
            WM.register_block_states(segment, states.length);
        }
        WM.bake_registry(this.wm);
    }

    public MemorySegment getWm() {
        return wm;
    }

    public static WgpuDevice getInstance() {
        return INSTANCE;
    }

    public MemorySegment getScene() {
        return scene;
    }

    public void updateScene(int chunkX, int chunkZ, int viewDistance) {
        if (this.scene == null || this.scene.address() == 0L) {
            return;
        }
        WM.set_scene_camera_pos(this.scene, chunkX, chunkZ);
        if (viewDistance != this.lastViewDistance) {
            WM.reload_scene_storage(this.scene, viewDistance);
            this.lastViewDistance = viewDistance;
        }
    }

    public void ensureScene(int width, int height) {
        if (this.scene == null || this.scene.address() == 0L) {
            this.scene = WM.create_scene(this.wm, width, height);
        }
    }

    @Override
    public @NonNull GpuSurfaceBackend createSurface(long windowHandle, @NonNull BooleanSupplier isIconified) {
        return new WgpuSurface(this, windowHandle, isIconified);
    }

    @Override
    public @NonNull CommandEncoderBackend createCommandEncoder() {
        if (this.commandEncoder == null) {
            this.commandEncoder = new WgpuCommandEncoder(this);
        }
        return this.commandEncoder;
    }

    public WgpuCommandEncoder getCommandEncoder() {
        return this.commandEncoder;
    }

    @Override
    public @NonNull GpuSampler createSampler(
            @NonNull AddressMode addressModeU,
            @NonNull AddressMode addressModeV,
            @NonNull FilterMode minFilter,
            @NonNull FilterMode magFilter,
            int maxAnisotropy,
            @NonNull OptionalDouble maxLod
    ) {
        return new WgpuSampler(this, addressModeU, addressModeV, minFilter, magFilter, maxAnisotropy, maxLod);
    }

    @Override
    public @NonNull GpuTexture createTexture(
            @Nullable String label,
            @GpuTexture.Usage int usage,
            @NonNull GpuFormat format,
            int width,
            int height,
            int depthOrLayers,
            int mipLevels
    ) {
        return new WgpuTexture(this, usage, label == null ? "<wm/unnamed mc texture>" : label, format, width, height, depthOrLayers, mipLevels);
    }

    public @NonNull GpuTexture createTexture(
            @Nullable Supplier<String> label,
            @GpuTexture.Usage int usage,
            @NonNull GpuFormat format,
            int width,
            int height,
            int depthOrLayers,
            int mipLevels
    ) {
        return this.createTexture(label == null ? null : label.get(), usage, format, width, height, depthOrLayers, mipLevels);
    }

    public @NonNull GpuTextureView createTextureView(@NonNull GpuTexture texture) {
        return new WgpuTextureView(this, (WgpuTexture) texture, 0, texture.getMipLevels());
    }

    @Override
    public @NonNull GpuTextureView createTextureView(@NonNull GpuTexture texture, int baseMipLevel, int mipLevels) {
        return new WgpuTextureView(this, (WgpuTexture) texture, baseMipLevel, mipLevels);
    }

    @Override
    public @NonNull GpuBuffer createBuffer(@Nullable Supplier<String> label, @GpuBuffer.Usage int usage, long size) {
        return new WgpuBuffer(this, label == null ? "<wm/unnamed mc buffer>" : label.get(), usage, size, false);
    }

    @Override
    public @NonNull GpuBuffer createBuffer(@Nullable Supplier<String> label, @GpuBuffer.Usage int usage, @NonNull ByteBuffer data) {
        return new WgpuBuffer(this, label == null ? "<wm/unnamed mc buffer>" : label.get(), usage, data);
    }

    @Override
    public @NonNull List<String> getLastDebugMessages() {
        return List.of();
    }

    @Override
    public boolean isDebuggingEnabled() {
        return false;
    }

    @Override
    public BackendRenderPipeline.Pending compilePipeline(BackendRenderPipeline.CreateInfo createInfo) {
        WgpuBackendRenderPipeline pipeline = new WgpuBackendRenderPipeline(this, createInfo);
        return pipeline::finishCompile;
    }

    @Override
    public void close() {
    }

    @Override
    public @NonNull GpuQueryPool createTimestampQueryPool(int size) {
        return new GpuQueryPool() {
            @Override
            public int size() {
                return size;
            }

            @Override
            public @NonNull OptionalLong getValue(int index) {
                return OptionalLong.empty();
            }

            @Override
            public OptionalLong @NonNull [] getValues(int index, int count) {
                return new OptionalLong[0];
            }

            @Override
            public void close() {
            }
        };
    }

    @Override
    public long getTimestampCalibrationOffset() {
        return 0;
    }

    @Override
    public @NonNull DeviceInfo getDeviceInfo() {
        int maxTextureSize = (int) WM.max_texture_size(this.wm);
        int minUniformAlignment = (int) WM.min_uniform_offset_alignment(this.wm);

        return new DeviceInfo(
                "wgpu-mc",
                "wgpu",
                "-",
                true,
                "wgpu",
                1.0f,
                new DeviceLimits(
                        1,
                        Math.max(1, minUniformAlignment),
                        maxTextureSize,
                        1L << 30,
                        1,
                        8,
                        65536
                ),
                new DeviceFeatures(
                        false, // wireframe fill mode
                        false, // shader draw parameters
                        false, // multi draw direct interleaved
                        false, // multi draw direct separate
                        true,  // multi draw indirect (implemented as a loop for now)
                        true,  // draw indirect
                        true,  // non-zero first instance
                        false  // persistent mapping
                ),
                Set.of(),
                new HintsAndWorkarounds(false, false, false, true),
                DeviceType.DISCRETE
        );
    }
}
