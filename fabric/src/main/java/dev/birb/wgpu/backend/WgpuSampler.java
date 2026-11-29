package dev.birb.wgpu.backend;

import com.mojang.renderpearl.api.textures.AddressMode;
import com.mojang.renderpearl.api.textures.FilterMode;
import com.mojang.renderpearl.api.textures.GpuSampler;
import dev.birb.wm.WM;
import lombok.Getter;
import org.jspecify.annotations.NonNull;

import java.lang.foreign.MemorySegment;
import java.util.OptionalDouble;
import java.util.concurrent.atomic.AtomicBoolean;

public class WgpuSampler implements GpuSampler {

    private final MemorySegment nativeSampler;
    private final AddressMode addressModeU;
    private final AddressMode addressModeV;
    private final FilterMode minFilter;
    private final FilterMode magFilter;
    private final int maxAnisotropy;
    private final OptionalDouble maxLod;
    private final AtomicBoolean closed = new AtomicBoolean();

    public WgpuSampler(
            WgpuDevice device,
            @NonNull AddressMode addressModeU,
            @NonNull AddressMode addressModeV,
            @NonNull FilterMode minFilter,
            @NonNull FilterMode magFilter,
            int maxAnisotropy,
            @NonNull OptionalDouble maxLod
    ) {
        this.addressModeU = addressModeU;
        this.addressModeV = addressModeV;
        this.minFilter = minFilter;
        this.magFilter = magFilter;
        this.maxAnisotropy = maxAnisotropy;
        this.maxLod = maxLod;

        this.nativeSampler = WM.create_sampler(
                device.getWm(),
                addressModeU.ordinal(),
                addressModeV.ordinal(),
                minFilter.ordinal(),
                magFilter.ordinal(),
                maxAnisotropy,
                maxLod.orElse(0.0)
        );
    }

    public MemorySegment getNativeSampler() {
        return nativeSampler;
    }

    @Override
    public AddressMode getAddressModeU() {
        return addressModeU;
    }

    @Override
    public AddressMode getAddressModeV() {
        return addressModeV;
    }

    @Override
    public FilterMode getMinFilter() {
        return minFilter;
    }

    @Override
    public FilterMode getMagFilter() {
        return magFilter;
    }

    @Override
    public int getMaxAnisotropy() {
        return maxAnisotropy;
    }

    @Override
    public OptionalDouble getMaxLod() {
        return maxLod;
    }

    @Override
    public boolean isClosed() {
        return closed.get();
    }

    @Override
    public void close() {
        if (!closed.compareAndExchange(false, true)) {
            WM.drop_sampler(nativeSampler);
        }
    }
}
