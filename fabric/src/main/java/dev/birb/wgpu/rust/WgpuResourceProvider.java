package dev.birb.wgpu.rust;

import net.minecraft.client.Minecraft;
import net.minecraft.resources.Identifier;
import net.minecraft.server.packs.resources.Resource;

import java.io.InputStream;
import java.util.Optional;

public final class WgpuResourceProvider {

    private WgpuResourceProvider() {
    }

    public static byte[] getResource(String path) {
        try {
            Identifier id = Identifier.parse(path);
            Optional<Resource> resource = Minecraft.getInstance().getResourceManager().getResource(id);
            if (resource.isEmpty()) {
                return null;
            }
            try (InputStream stream = resource.get().open()) {
                return stream.readAllBytes();
            }
        } catch (Exception e) {
            return null;
        }
    }
}
