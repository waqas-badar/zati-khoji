package com.zatikhoji.util;

import java.awt.Desktop;
import java.io.IOException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Locale;
import java.util.Objects;

/**
 * OS-aware helper for opening local files and revealing them in the system file manager.
 */
public final class DesktopFileHelper {

    private DesktopFileHelper() {
    }

    public static void openFile(Path filePath) throws IOException {
        Objects.requireNonNull(filePath, "filePath must not be null");
        Path normalized = filePath.toAbsolutePath().normalize();
        if (!Files.exists(normalized)) {
            throw new IOException("File does not exist: " + normalized);
        }

        if (Desktop.isDesktopSupported()) {
            Desktop desktop = Desktop.getDesktop();
            if (desktop.isSupported(Desktop.Action.OPEN)) {
                desktop.open(normalized.toFile());
                return;
            }
        }

        String os = currentOs();
        if (os.contains("win")) {
            new ProcessBuilder("cmd", "/c", "start", "", normalized.toString()).start();
        } else if (os.contains("mac")) {
            new ProcessBuilder("open", normalized.toString()).start();
        } else {
            new ProcessBuilder("xdg-open", normalized.toString()).start();
        }
    }

    public static void revealInFolder(Path filePath) throws IOException {
        Objects.requireNonNull(filePath, "filePath must not be null");
        Path normalized = filePath.toAbsolutePath().normalize();
        Path parent = normalized.getParent();
        if (!Files.exists(normalized) && (parent == null || !Files.exists(parent))) {
            throw new IOException("Path does not exist: " + normalized);
        }

        String os = currentOs();
        if (os.contains("win")) {
            if (Files.exists(normalized)) {
                new ProcessBuilder("explorer.exe", "/select," + normalized).start();
            } else if (parent != null) {
                new ProcessBuilder("explorer.exe", parent.toString()).start();
            }
        } else if (os.contains("mac")) {
            if (Files.exists(normalized)) {
                new ProcessBuilder("open", "-R", normalized.toString()).start();
            } else if (parent != null) {
                new ProcessBuilder("open", parent.toString()).start();
            }
        } else {
            Path targetDir = parent != null ? parent : normalized;
            new ProcessBuilder("xdg-open", targetDir.toString()).start();
        }
    }

    public static void openUrl(String url) throws IOException {
        Objects.requireNonNull(url, "url must not be null");
        URI uri = URI.create(url.trim());
        if (Desktop.isDesktopSupported()) {
            Desktop desktop = Desktop.getDesktop();
            if (desktop.isSupported(Desktop.Action.BROWSE)) {
                desktop.browse(uri);
                return;
            }
        }

        String os = currentOs();
        if (os.contains("win")) {
            new ProcessBuilder("cmd", "/c", "start", "", uri.toString()).start();
        } else if (os.contains("mac")) {
            new ProcessBuilder("open", uri.toString()).start();
        } else {
            new ProcessBuilder("xdg-open", uri.toString()).start();
        }
    }

    private static String currentOs() {
        return System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
    }
}
