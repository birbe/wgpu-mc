package dev.birb.wgpu.mixin.world;

import dev.birb.wgpu.backend.WgpuDevice;
import dev.birb.wgpu.rust.WgpuNative;
import net.minecraft.client.renderer.chunk.RenderSectionRegion;
import net.minecraft.client.renderer.chunk.SectionCompiler;
import net.minecraft.core.BlockPos;
import net.minecraft.core.SectionPos;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.lighting.LayerLightEventListener;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.util.HashMap;
import java.util.Map;

@Mixin(SectionCompiler.class)
public class SectionCompilerMixin {

    @Inject(method = "compile", at = @At("HEAD"))
    private void wgpu$feedSection(
            SectionPos sectionPos,
            RenderSectionRegion region,
            com.mojang.blaze3d.vertex.VertexSorting sorting,
            net.minecraft.client.renderer.SectionBufferBuilderPack builders,
            CallbackInfoReturnable<SectionCompiler.Results> cir
    ) {
        WgpuDevice device = WgpuDevice.getInstance();
        if (device == null || device.getScene().address() == 0L) {
            return;
        }

        int[] palette = new int[4096];
        int[] indices = new int[4096];
        byte[] light = new byte[4096];
        Map<Integer, Integer> paletteMap = new HashMap<>();
        int paletteSize = 0;

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        LayerLightEventListener sky = region.getLightEngine().getLayerListener(LightLayer.SKY);
        LayerLightEventListener block = region.getLightEngine().getLayerListener(LightLayer.BLOCK);

        int minX = sectionPos.minBlockX();
        int minY = sectionPos.minBlockY();
        int minZ = sectionPos.minBlockZ();

        for (int y = 0; y < 16; y++) {
            for (int z = 0; z < 16; z++) {
                for (int x = 0; x < 16; x++) {
                    pos.set(minX + x, minY + y, minZ + z);
                    BlockState state = region.getBlockState(pos);
                    int globalId = Block.getId(state);
                    int index = (y << 8) | (z << 4) | x;

                    Integer local = paletteMap.get(globalId);
                    if (local == null) {
                        local = paletteSize;
                        palette[paletteSize++] = globalId;
                        paletteMap.put(globalId, local);
                    }
                    indices[index] = local;

                    int skyLevel = sky.getLightValue(pos);
                    int blockLevel = block.getLightValue(pos);
                    light[index] = (byte) ((skyLevel << 4) | blockLevel);
                }
            }
        }

        java.nio.ByteBuffer payload = java.nio.ByteBuffer.allocate(12 + paletteSize * 4 + 4096 * 4 + 4096)
                .order(java.nio.ByteOrder.LITTLE_ENDIAN);
        payload.putInt(paletteSize);
        payload.putInt(4096);
        payload.putInt(4096);
        for (int i = 0; i < paletteSize; i++) {
            payload.putInt(palette[i]);
        }
        for (int index : indices) {
            payload.putInt(index);
        }
        payload.put(light);

        WgpuNative.bakeSectionSimple(sectionPos.x(), sectionPos.y(), sectionPos.z(), payload.array());
    }
}
