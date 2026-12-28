package com.zatikhoji.core.config;

import com.zatikhoji.core.embedding.EmbeddingGemma2Service;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collection;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;
import java.util.Set;

/**
 * Persists Zati Khoji application state under {@code ~/.zati-khoji/},
 * including model-isolated Lucene index paths and user-selected watched roots.
 */
public class AppStateStore {

    public static final String DEFAULT_MODEL_ID = EmbeddingGemma2Service.MODEL_ID;
    private static final String INDEXES_DIR = "indexes";
    private static final String MODELS_DIR = "models";
    private static final String DEFAULT_MODEL_FOLDER = "embeddinggemma-2";
    private static final String WATCHED_ROOTS_FILE = "watched-roots.txt";

    private final Path baseDir;

    public AppStateStore() {
        this(Path.of(System.getProperty("user.home"), ".zati-khoji"));
    }

    public AppStateStore(Path baseDir) {
        this.baseDir = Objects.requireNonNull(baseDir, "baseDir must not be null")
                .toAbsolutePath()
                .normalize();
    }

    public Path getBaseDir() {
        return baseDir;
    }

    public Path getIndexDir() {
        return getIndexDir(DEFAULT_MODEL_ID);
    }

    public Path getIndexDir(String modelId) {
        if (modelId == null || modelId.isBlank()) {
            throw new IllegalArgumentException("modelId must not be null or blank");
        }
        return baseDir.resolve(INDEXES_DIR).resolve(modelId.trim());
    }

    public Path getModelsDir() {
        return baseDir.resolve(MODELS_DIR).resolve(DEFAULT_MODEL_FOLDER);
    }

    public Path getWatchedRootsFile() {
        return baseDir.resolve(WATCHED_ROOTS_FILE);
    }

    public synchronized List<Path> loadWatchedRoots() throws IOException {
        Path rootsFile = getWatchedRootsFile();
        if (!Files.exists(rootsFile)) {
            return List.of();
        }
        List<String> lines = Files.readAllLines(rootsFile, StandardCharsets.UTF_8);
        Set<Path> uniqueRoots = new LinkedHashSet<>();
        for (String line : lines) {
            if (line == null || line.isBlank()) {
                continue;
            }
            uniqueRoots.add(normalize(Path.of(line.trim())));
        }
        return List.copyOf(uniqueRoots);
    }

    public synchronized void saveWatchedRoots(Collection<Path> roots) throws IOException {
        Objects.requireNonNull(roots, "roots must not be null");
        Files.createDirectories(baseDir);

        Set<String> uniqueLines = new LinkedHashSet<>();
        for (Path root : roots) {
            if (root != null) {
                uniqueLines.add(normalize(root).toString());
            }
        }
        Files.write(getWatchedRootsFile(), uniqueLines, StandardCharsets.UTF_8);
    }

    public synchronized List<Path> addWatchedRoot(Path root) throws IOException {
        Objects.requireNonNull(root, "root must not be null");
        Set<Path> updated = new LinkedHashSet<>(loadWatchedRoots());
        updated.add(normalize(root));
        saveWatchedRoots(updated);
        return List.copyOf(updated);
    }

    public synchronized List<Path> removeWatchedRoot(Path root) throws IOException {
        Objects.requireNonNull(root, "root must not be null");
        Set<Path> updated = new LinkedHashSet<>(loadWatchedRoots());
        updated.remove(normalize(root));
        saveWatchedRoots(updated);
        return List.copyOf(updated);
    }

    private static Path normalize(Path path) {
        return path.toAbsolutePath().normalize();
    }
}
