package com.zatikhoji;

/**
 * Non-JavaFX entry point required when launching a non-modular JavaFX application
 * via {@code jpackage} or {@code java -cp}.
 */
public final class Launcher {

    private Launcher() {
    }

    public static void main(String[] args) {
        MainApp.main(args);
    }
}
