package dev.birb.wgpu.mixin.world;

import dev.birb.wgpu.backend.WgpuDevice;
import dev.birb.wgpu.backend.WmNative;
import net.minecraft.client.Minecraft;
import net.minecraft.client.color.block.BlockColors;
import net.minecraft.client.color.block.BlockTintSource;
import net.minecraft.client.renderer.BiomeColors;
import net.minecraft.client.renderer.chunk.RenderSectionRegion;
import net.minecraft.client.renderer.chunk.SectionCompiler;
import net.minecraft.client.renderer.chunk.VisibilitySet;
import net.minecraft.core.BlockPos;
import net.minecraft.core.SectionPos;
import net.minecraft.world.level.LightLayer;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.lighting.LayerLightEventListener;
import net.minecraft.world.level.material.Fluid;
import net.minecraft.world.level.material.FluidState;
import net.minecraft.world.level.material.Fluids;
import net.minecraft.world.phys.Vec3;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.List;

/**
 * Feeds the engine mesher one section plus a one-block halo sampled from the
 * same {@link RenderSectionRegion} vanilla uses for culling/AO. The halo makes
 * cross-section face culling correct and lets border vertices average their
 * neighbours' light. Per-block tint colours (grass/foliage/water) are captured
 * from the real biome tint sources instead of a single global default.
 */
@Mixin(SectionCompiler.class)
public class SectionCompilerMixin {

    /** Bumped when the payload layout changes. */
    private static final int PAYLOAD_VERSION = 3;
    private static final int HALO = 18;
    private static final int HALO_CELLS = HALO * HALO * HALO;
    private static final int MAX_TINTS = 7;

    @Inject(
            method = "compile(Lnet/minecraft/core/SectionPos;Lnet/minecraft/client/renderer/chunk/RenderSectionRegion;Lcom/mojang/blaze3d/vertex/VertexSorting;Lnet/minecraft/client/renderer/SectionBufferBuilderPack;)Lnet/minecraft/client/renderer/chunk/SectionCompiler$Results;",
            at = @At("HEAD"),
            cancellable = true,
            require = 0
    )
    private void wgpu$feedSection4(
            SectionPos sectionPos,
            RenderSectionRegion region,
            com.mojang.blaze3d.vertex.VertexSorting sorting,
            net.minecraft.client.renderer.SectionBufferBuilderPack builders,
            CallbackInfoReturnable<SectionCompiler.Results> cir
    ) {
        SectionCompiler.Results result = wgpu$feed(sectionPos, region);
        if (result != null) {
            cir.setReturnValue(result);
            cir.cancel();
        }
    }

    // NeoForge calls the five-argument overload directly; the four-argument
    // method above only delegates to it. Inject into both so the feed runs on
    // Fabric and NeoForge without duplicating the payload code.
    @Inject(
            method = "compile(Lnet/minecraft/core/SectionPos;Lnet/minecraft/client/renderer/chunk/RenderSectionRegion;Lcom/mojang/blaze3d/vertex/VertexSorting;Lnet/minecraft/client/renderer/SectionBufferBuilderPack;Ljava/util/List;)Lnet/minecraft/client/renderer/chunk/SectionCompiler$Results;",
            at = @At("HEAD"),
            cancellable = true,
            require = 0
    )
    private void wgpu$feedSection5(
            SectionPos sectionPos,
            RenderSectionRegion region,
            com.mojang.blaze3d.vertex.VertexSorting sorting,
            net.minecraft.client.renderer.SectionBufferBuilderPack builders,
            List<?> additionalRenderers,
            CallbackInfoReturnable<SectionCompiler.Results> cir
    ) {
        SectionCompiler.Results result = wgpu$feed(sectionPos, region);
        if (result != null) {
            cir.setReturnValue(result);
            cir.cancel();
        }
    }

    private static SectionCompiler.Results wgpu$feed(
            SectionPos sectionPos,
            RenderSectionRegion region
    ) {
        WgpuDevice device = WgpuDevice.getInstance();
        if (device == null || device.getScene().address() == 0L) {
            return null;
        }

        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();
        LayerLightEventListener sky = region.getLightEngine().getLayerListener(LightLayer.SKY);
        LayerLightEventListener block = region.getLightEngine().getLayerListener(LightLayer.BLOCK);

        int minX = sectionPos.minBlockX();
        int minY = sectionPos.minBlockY();
        int minZ = sectionPos.minBlockZ();

        // Upper bound: header + halo cells (block, fluid, light, tint) + tint
        // count + every block/tint.
        int capacity = 16 + HALO_CELLS * 12 + 4 + 4096 * MAX_TINTS * 8;
        ByteBuffer payload = ByteBuffer.allocate(capacity).order(ByteOrder.LITTLE_ENDIAN);
        payload.putInt(0x4F4C4148); // "HALO"
        payload.putInt(PAYLOAD_VERSION);
        payload.putInt(HALO_CELLS);

        boolean empty = true;
        for (int y = -1; y <= 16; y++) {
            for (int z = -1; z <= 16; z++) {
                for (int x = -1; x <= 16; x++) {
                    pos.set(minX + x, minY + y, minZ + z);
                    BlockState state = region.getBlockState(pos);
                    int globalId = net.minecraft.world.level.block.Block.getId(state);
                    FluidState fluid = region.getFluidState(pos);
                    int fluidPacked = wgpu$fluidKind(fluid);
                    int fluidKind = fluidPacked & 0xF;
                    boolean inside = x >= 0 && x < 16 && y >= 0 && y < 16 && z >= 0 && z < 16;
                    int fluidTint = 0xFFFFFF;
                    if (fluidKind == 1 && inside) {
                        fluidTint = BiomeColors.getAverageWaterColor(region, pos) & 0xFFFFFF;
                    }
                    int flowAngle = 0xFF;
                    int fluidFlags = 0;
                    if (fluidKind != 0) {
                        Vec3 flow = fluid.getFlow(region, pos);
                        double dx = flow.x;
                        double dz = flow.z;
                        if (dx * dx + dz * dz > 1.0e-8) {
                            fluidFlags |= 1;
                            double angle = Math.atan2(dz, dx) / (Math.PI * 2.0) + 0.5;
                            flowAngle = (int) Math.round((angle - Math.floor(angle)) * 255.0) & 0xFF;
                        }
                        if (fluid.getAmount() >= 9) {
                            fluidFlags |= 2;
                        }
                    }
                    int skyLevel = sky.getLightValue(pos);
                    int blockLevel = block.getLightValue(pos);
                    payload.putInt(globalId);
                    payload.put((byte) fluidPacked);
                    payload.put((byte) ((skyLevel << 4) | blockLevel));
                    payload.put((byte) flowAngle);
                    payload.put((byte) fluidFlags);
                    payload.putInt(fluidTint);
                    if (inside && (!state.isAir() || fluidKind != 0)) {
                        empty = false;
                    }
                }
            }
        }

        // Sparse per-block tint table. The model's tintindex selects the same
        // index vanilla's block-colour lookup would use.
        int tintCountOffset = payload.position();
        payload.putInt(0);
        int tintCount = 0;
        if (!empty) {
            BlockColors blockColors = Minecraft.getInstance().getBlockColors();
            for (int y = 0; y < 16; y++) {
                for (int z = 0; z < 16; z++) {
                    for (int x = 0; x < 16; x++) {
                        pos.set(minX + x, minY + y, minZ + z);
                        BlockState state = region.getBlockState(pos);
                        List<BlockTintSource> sources = blockColors.getTintSources(state);
                        if (sources.isEmpty()) {
                            continue;
                        }
                        int local = (y << 8) | (z << 4) | x;
                        int count = Math.min(MAX_TINTS, sources.size());
                        for (int tint = 0; tint < count; tint++) {
                            int color = sources.get(tint).colorInWorld(state, region, pos) & 0xFFFFFF;
                            payload.putShort((short) local);
                            payload.put((byte) tint);
                            payload.put((byte) 0);
                            payload.putInt(color);
                            tintCount++;
                        }
                    }
                }
            }
        }
        int end = payload.position();
        payload.putInt(tintCountOffset, tintCount);

        byte[] bytes = new byte[end];
        payload.rewind();
        payload.get(bytes);
        dev.birb.wgpu.compat.DynamicBlockModels.capture(sectionPos, region);
        WmNative.bakeSectionSimple(
                sectionPos.x(),
                sectionPos.y(),
                sectionPos.z(),
                bytes
        );

        // The engine owns meshing. Return an empty vanilla result so Minecraft
        // does not build its CPU vertex buffers as well. Visibility is marked
        // all-visible so the occlusion graph does not cull neighbouring
        // sections that the engine still needs fed.
        SectionCompiler.Results results = new SectionCompiler.Results();
        results.visibilitySet = new VisibilitySet();
        results.visibilitySet.setAll(true);
        // Preserve block-entity rendering without building terrain meshes.
        for (int y = 0; y < 16; y++) {
            for (int z = 0; z < 16; z++) {
                for (int x = 0; x < 16; x++) {
                    pos.set(minX + x, minY + y, minZ + z);
                    net.minecraft.world.level.block.entity.BlockEntity blockEntity =
                            region.getBlockEntity(pos);
                    if (blockEntity != null) {
                        results.blockEntities.add(blockEntity);
                    }
                }
            }
        }
        return results;
    }

    /** Fluid kind in the low nibble and amount (0..9) in the high nibble. */
    private static int wgpu$fluidKind(FluidState fluid) {
        if (fluid.isEmpty()) {
            return 0;
        }
        Fluid type = fluid.getType();
        int kind;
        if (type == Fluids.WATER || type == Fluids.FLOWING_WATER) {
            kind = 1;
        } else if (type == Fluids.LAVA || type == Fluids.FLOWING_LAVA) {
            kind = 2;
        } else {
            return 0;
        }
        int amount = Math.min(15, fluid.getAmount());
        return kind | (amount << 4);
    }
}
