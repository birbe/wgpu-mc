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
        Identifier id;
        try {
            id = Identifier.parse(path);
        } catch (Exception e) {
            return null;
        }

        // Normal path: the live resource manager, so resource packs can
        // override mod assets.
        try {
            Optional<Resource> resource = Minecraft.getInstance().getResourceManager().getResource(id);
            if (resource.isPresent()) {
                try (InputStream stream = resource.get().open()) {
                    return stream.readAllBytes();
                }
            }
        } catch (Exception ignored) {
        }

        // `create_device` runs before the first resource reload, when the
        // manager cannot see the mod pack yet. Fall back to the classpath
        // (dev resources or the installed mod jar) so the built-in shaders and
        // fluid models are available during that window.
        String classpath = "assets/" + id.getNamespace() + "/" + id.getPath();
        try (InputStream stream = WgpuResourceProvider.class
                .getClassLoader()
                .getResourceAsStream(classpath)) {
            return stream == null ? null : stream.readAllBytes();
        } catch (Exception e) {
            return null;
        }
    }
}
