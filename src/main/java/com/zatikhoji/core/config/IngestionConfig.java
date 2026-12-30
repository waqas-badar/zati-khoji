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
        Set<String> excludedDirectoryNames,
        long maxImageSizeBytes,
        long maxWordSizeBytes,
        long maxPresentationSizeBytes
) {

    public static final long DEFAULT_MAX_FILE_SIZE_BYTES = 50L * 1024 * 1024; // 50 MB (images & custom baseline)
    public static final long DEFAULT_MAX_IMAGE_FILE_SIZE_BYTES = 50L * 1024 * 1024; // 50 MB
    public static final long DEFAULT_MAX_WORD_FILE_SIZE_BYTES = 100L * 1024 * 1024; // 100 MB (~2,000 pages)
    public static final long DEFAULT_MAX_PRESENTATION_FILE_SIZE_BYTES = 200L * 1024 * 1024; // 200 MB (~1,000 slides)
    public static final int DEFAULT_CHUNK_SIZE = 1200;
    public static final int DEFAULT_CHUNK_OVERLAP = 180;

    private static final Set<String> IMAGE_EXTENSIONS = Set.of(
            ".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".webp", ".bmp"
    );
    private static final Set<String> WORD_POI_EXTENSIONS = Set.of(
            ".docx", ".doc", ".msg"
    );
    private static final Set<String> PRESENTATION_POI_EXTENSIONS = Set.of(
            ".pptx", ".ppt"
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

        if (maxImageSizeBytes <= 0) {
            maxImageSizeBytes = DEFAULT_MAX_IMAGE_FILE_SIZE_BYTES;
        }
        if (maxWordSizeBytes <= 0) {
            maxWordSizeBytes = DEFAULT_MAX_WORD_FILE_SIZE_BYTES;
        }
        if (maxPresentationSizeBytes <= 0) {
            maxPresentationSizeBytes = DEFAULT_MAX_PRESENTATION_FILE_SIZE_BYTES;
        }
    }

    public IngestionConfig(
            Set<String> supportedExtensions,
            long maxFileSizeBytes,
            int chunkSize,
            int chunkOverlap,
            Set<String> excludedDirectoryNames
    ) {
        this(
                supportedExtensions,
                maxFileSizeBytes,
                chunkSize,
                chunkOverlap,
                excludedDirectoryNames,
                DEFAULT_MAX_IMAGE_FILE_SIZE_BYTES,
                DEFAULT_MAX_WORD_FILE_SIZE_BYTES,
                DEFAULT_MAX_PRESENTATION_FILE_SIZE_BYTES
        );
    }

    public static IngestionConfig defaults() {
        return withCategoryCaps(
                DEFAULT_MAX_IMAGE_FILE_SIZE_BYTES,
                DEFAULT_MAX_WORD_FILE_SIZE_BYTES,
                DEFAULT_MAX_PRESENTATION_FILE_SIZE_BYTES
        );
    }

    public static IngestionConfig withCategoryCaps(
            long maxImageSizeBytes,
            long maxWordSizeBytes,
            long maxPresentationSizeBytes
    ) {
        return new IngestionConfig(
                DEFAULT_SUPPORTED_EXTENSIONS,
                DEFAULT_MAX_FILE_SIZE_BYTES,
                DEFAULT_CHUNK_SIZE,
                DEFAULT_CHUNK_OVERLAP,
                DEFAULT_EXCLUDED_DIRECTORY_NAMES,
                maxImageSizeBytes,
                maxWordSizeBytes,
                maxPresentationSizeBytes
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
     * When using default caps:
     * <ul>
     *   <li>Images ({@code ImageIO} full bitmap decode): 50 MB</li>
     *   <li>Word / Outlook ({@code .docx}, {@code .doc}, {@code .msg} via POI): 100 MB</li>
     *   <li>Presentations ({@code .pptx}, {@code .ppt} via POI): 200 MB</li>
     *   <li>Streaming formats (PDF, text, web, e-books, {@code .eml}/{@code .mbox}, audio, video): uncapped</li>
     * </ul>
     */
    public long maxFileSizeFor(String fileName) {
        if (fileName != null && maxFileSizeBytes == DEFAULT_MAX_FILE_SIZE_BYTES) {
            int lastDot = fileName.lastIndexOf('.');
            if (lastDot >= 0 && lastDot < fileName.length() - 1) {
                String ext = fileName.substring(lastDot).toLowerCase(Locale.ROOT);
                if (IMAGE_EXTENSIONS.contains(ext)) {
                    return maxImageSizeBytes;
                }
                if (WORD_POI_EXTENSIONS.contains(ext)) {
                    return maxWordSizeBytes;
                }
                if (PRESENTATION_POI_EXTENSIONS.contains(ext)) {
                    return maxPresentationSizeBytes;
                }
                return Long.MAX_VALUE;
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
