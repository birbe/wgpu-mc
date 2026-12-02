package dev.birb.wgpu.rust;

import java.io.File;
import java.io.FileNotFoundException;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;

public class WgpuNative {

    public static ClassLoader getClassLoader() {
        return WgpuNative.class.getClassLoader();
    }

    public static void loadWm() {
        try {
            WgpuNative.load("wgpu_mc_jni", true);
            
        } catch (Exception e) {
            throw new IllegalStateException(e);
        }
    }

    /**
     * Loads a native library from the resources of this Jar
     *
     * @param name           Library to load
     * @param forceOverwrite Force overwrite the library file
     * @throws FileNotFoundException Library not found in resources
     * @throws IOException           Cannot move library out of Jar
     */
    public static void load(String name, boolean forceOverwrite) throws IOException {
        name = System.mapLibraryName(name);
        File libDir = new File("lib");
        if (!libDir.exists()) libDir.mkdirs();
        File object = new File("lib", name);
        if (forceOverwrite || !object.exists()) {
            InputStream is = WgpuNative.class.getClassLoader().getResourceAsStream("assets/wgpu_mc/natives/" + name);
            if (is == null) throw new FileNotFoundException("Could not find lib " + name + " in jar");

            Files.copy(is, object.toPath(), StandardCopyOption.REPLACE_EXISTING);
        }
        System.load(object.getAbsolutePath());
    }

    public static native long create_device();

    /** Re-bakes the block registry and reloads the engine shader graph. */
    public static native boolean reloadEngine();

    /** Whether a GUI screen is open (scopes native draw logging). */
    public static native void setInScreen(boolean inScreen);

    public static native void registerBlockStates(String payload);

    public static native void bakeSectionSimple(int x, int y, int z, byte[] payload);

    /** Dump the next presented frame to {@code path} as a PPM. */
    public static native void requestFrameDumpTo(String path);

    /** Log the installed section meshes and their world bounding boxes. */
    public static native void debugDumpScene(long scene);

    /** Start a Metal GPU trace on the next presented frame (WGPU_MC_CAPTURE). */
    public static native void requestGpuCapture();

    public static native void setMatrix(int id, float[] matrix);



}
