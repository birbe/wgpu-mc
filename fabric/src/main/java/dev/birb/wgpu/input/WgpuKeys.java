package dev.birb.wgpu.input;

/**
 * Legacy winit-key translation table. 26.3 uses SDL scancodes, so the old GLFW
 * translation is no longer meaningful. The engine terrain toggle uses a normal
 * Minecraft {@code KeyMapping} elsewhere.
 */
public class WgpuKeys {
    public static final int WGPU_LSHIFT = 118;
    public static final int WGPU_RSHIFT = 139;
    public static final int WGPU_LCONTROL = 117;
    public static final int WGPU_RCONTROL = 138;
    public static final int WGPU_F3 = 39;
    public static final int WGPU_F4 = 40;
    public static final int WGPU_F5 = 41;
    public static final int WGPU_F6 = 42;
    public static final int WGPU_BACKSPACE = 74;
    public static final int WGPU_TAB = 146;
    public static final int WGPU_ESCAPE = 36;
    public static final int WGPU_LEFT = 70;
    public static final int WGPU_UP = 71;
    public static final int WGPU_RIGHT = 72;
    public static final int WGPU_DOWN = 73;
    public static final int WGPU_HOME = 65;
    public static final int WGPU_DELETE = 66;
    public static final int WGPU_END = 67;
    public static final int WGPU_ENTER = 75;
    private static final int WGPU_SPACE = 76;

    public static int convertKeyCode(int code) {
        return code;
    }

    public static final int WGPU_SHIFT = 0b100;
    public static final int WGPU_CONTROL = 0b100 << 3;
    public static final int WGPU_ALT = 0b100 << 6;
    public static final int WGPU_LOGO = 0b100 << 9;

    public static int convertModifiers(int mods) {
        return mods;
    }
}
