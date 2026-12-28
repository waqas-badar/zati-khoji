package com.zatikhoji.core.config;

import java.util.Locale;
import java.util.Objects;
import java.util.Set;
import java.util.stream.Collectors;

/**
 * Immutable configuration governing file discovery, filtering, and text chunking.
 */
public record IngestionConfig(
        Set<String> supportedExtensions,
        long maxFileSizeBytes,
        int chunkSize,
        int chunkOverlap,
        Set<String> excludedDirectoryNames
) {

    public static final long DEFAULT_MAX_FILE_SIZE_BYTES = 50L * 1024 * 1024; // 50 MB
    public static final long DEFAULT_MAX_MEDIA_FILE_SIZE_BYTES = 500L * 1024 * 1024; // 500 MB
    public static final int DEFAULT_CHUNK_SIZE = 1200;
    public static final int DEFAULT_CHUNK_OVERLAP = 180;

    private static final Set<String> MEDIA_EXTENSIONS = Set.of(
            ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac",
            ".mp4", ".mkv", ".mov", ".webm", ".avi"
    );

    public static final Set<String> DEFAULT_SUPPORTED_EXTENSIONS = Set.of(
            // Documents & e-books
            ".pdf", ".docx", ".doc", ".odt", ".rtf", ".pages", ".epub",
            // Presentations
            ".pptx", ".ppt", ".odp",
            // Web & plain text
            ".html", ".htm", ".xml", ".txt", ".md", ".log",
            // Emails
            ".eml", ".msg", ".mbox",
            // Images
            ".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".webp", ".bmp",
            // Audio
            ".wav", ".mp3", ".m4a", ".aac", ".ogg", ".flac",
            // Video
            ".mp4", ".mkv", ".mov", ".webm", ".avi"
    );

    public static final Set<String> DEFAULT_EXCLUDED_DIRECTORY_NAMES = Set.of(
            // OS & system noise (Windows, macOS, Linux)
            "Windows", "Program Files", "Program Files (x86)", "$Recycle.Bin",
            "System Volume Information", "AppData", "System", "Library", ".Trash",
            "proc", "sys", "dev", "tmp", "usr", "var",
            // Dev & build noise
            "node_modules", ".git", "target", "build", "dist", "vendor", "__pycache__", ".venv"
    );

    public IngestionConfig {
        Objects.requireNonNull(supportedExtensions, "supportedExtensions must not be null");
        Objects.requireNonNull(excludedDirectoryNames, "excludedDirectoryNames must not be null");

        if (maxFileSizeBytes <= 0) {
            throw new IllegalArgumentException("maxFileSizeBytes must be positive");
        }
        if (chunkSize <= 0) {
            throw new IllegalArgumentException("chunkSize must be positive");
        }
        if (chunkOverlap < 0 || chunkOverlap >= chunkSize) {
            throw new IllegalArgumentException("chunkOverlap must be >= 0 and < chunkSize");
        }

        supportedExtensions = supportedExtensions.stream()
                .filter(Objects::nonNull)
                .map(ext -> ext.trim().toLowerCase(Locale.ROOT))
                .filter(ext -> !ext.isEmpty())
                .map(ext -> ext.startsWith(".") ? ext : "." + ext)
                .collect(Collectors.toUnmodifiableSet());

        excludedDirectoryNames = excludedDirectoryNames.stream()
                .filter(Objects::nonNull)
                .map(dir -> dir.trim().toLowerCase(Locale.ROOT))
                .filter(dir -> !dir.isEmpty())
                .collect(Collectors.toUnmodifiableSet());
    }

    public static IngestionConfig defaults() {
        return new IngestionConfig(
                DEFAULT_SUPPORTED_EXTENSIONS,
                DEFAULT_MAX_FILE_SIZE_BYTES,
                DEFAULT_CHUNK_SIZE,
                DEFAULT_CHUNK_OVERLAP,
                DEFAULT_EXCLUDED_DIRECTORY_NAMES
        );
    }

    public boolean isExtensionSupported(String fileName) {
        if (fileName == null || fileName.isBlank()) {
            return false;
        }
        int lastDot = fileName.lastIndexOf('.');
        if (lastDot < 0 || lastDot == fileName.length() - 1) {
            return false;
        }
        String ext = fileName.substring(lastDot).toLowerCase(Locale.ROOT);
        return supportedExtensions.contains(ext);
    }

    /**
     * Returns the max allowed file size for {@code fileName}.
     * Audio and video files use a larger cap (500 MB when default 50 MB is active) since ffmpeg streams them.
     */
    public long maxFileSizeFor(String fileName) {
        if (fileName != null && maxFileSizeBytes == DEFAULT_MAX_FILE_SIZE_BYTES) {
            int lastDot = fileName.lastIndexOf('.');
            if (lastDot >= 0 && lastDot < fileName.length() - 1) {
                String ext = fileName.substring(lastDot).toLowerCase(Locale.ROOT);
                if (MEDIA_EXTENSIONS.contains(ext)) {
                    return DEFAULT_MAX_MEDIA_FILE_SIZE_BYTES;
                }
            }
        }
        return maxFileSizeBytes;
    }

    public boolean isDirectoryExcluded(String directoryName) {
        if (directoryName == null || directoryName.isBlank()) {
            return false;
        }
        return excludedDirectoryNames.contains(directoryName.toLowerCase(Locale.ROOT));
    }
}
