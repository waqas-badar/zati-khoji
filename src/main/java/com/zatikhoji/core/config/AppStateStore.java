package com.zatikhoji.core.config;

import com.zatikhoji.core.embedding.EmbeddingGemma2Service;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collection;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Objects;
import java.util.Properties;
import java.util.Set;

/**
 * Persists Zati Khoji application state under {@code ~/.zati-khoji/},
 * including model-isolated Lucene index paths, user-selected watched roots,
 * and lightweight user preferences.
 */
public class AppStateStore {

    public static final String DEFAULT_MODEL_ID = EmbeddingGemma2Service.MODEL_ID;
    private static final String INDEXES_DIR = "indexes";
    private static final String MODELS_DIR = "models";
    private static final String DEFAULT_MODEL_FOLDER = "embeddinggemma-2";
    private static final String WATCHED_ROOTS_FILE = "watched-roots.txt";
    private static final String PREFERENCES_FILE = "preferences.properties";
    private static final String PREF_CHECK_UPDATES_ON_STARTUP = "updates.checkOnStartup";
    private static final String PREF_EXECUTION_MODE = "performance.executionMode";
    private static final String PREF_CPU_PROFILE = "performance.cpuProfile";
    private static final String PREF_RELEVANCE_STRICTNESS = "search.relevanceStrictness";
    private static final String PREF_MAX_SEARCH_RESULTS = "search.maxResults";
    private static final String PREF_MAX_IMAGE_MB = "limits.maxImageSizeMb";
    private static final String PREF_MAX_WORD_MB = "limits.maxWordSizeMb";
    private static final String PREF_MAX_PPT_MB = "limits.maxPresentationSizeMb";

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

    public Path getPreferencesFile() {
        return baseDir.resolve(PREFERENCES_FILE);
    }

    public synchronized boolean isCheckUpdatesOnStartup() {
        return loadSettings().checkUpdatesOnStartup();
    }

    public synchronized void setCheckUpdatesOnStartup(boolean enabled) throws IOException {
        UserSettings current = loadSettings();
        saveSettings(new UserSettings(
                current.executionMode(),
                current.cpuUsageProfile(),
                current.relevanceStrictness(),
                current.maxImageSizeMb(),
                current.maxWordSizeMb(),
                current.maxPresentationSizeMb(),
                enabled,
                current.maxSearchResults()
        ));
    }

    public synchronized UserSettings loadSettings() {
        Path prefsFile = getPreferencesFile();
        if (!Files.isRegularFile(prefsFile)) {
            return UserSettings.defaults();
        }
        Properties props = new Properties();
        try (InputStream in = Files.newInputStream(prefsFile)) {
            props.load(in);
            return new UserSettings(
                    parseEnum(UserSettings.ExecutionMode.class, props.getProperty(PREF_EXECUTION_MODE),
                            UserSettings.ExecutionMode.AUTO),
                    parseEnum(UserSettings.CpuUsageProfile.class, props.getProperty(PREF_CPU_PROFILE),
                            UserSettings.CpuUsageProfile.BALANCED),
                    parseEnum(UserSettings.RelevanceStrictness.class, props.getProperty(PREF_RELEVANCE_STRICTNESS),
                            UserSettings.RelevanceStrictness.BALANCED),
                    parseInt(props.getProperty(PREF_MAX_IMAGE_MB), UserSettings.DEFAULT_MAX_IMAGE_MB),
                    parseInt(props.getProperty(PREF_MAX_WORD_MB), UserSettings.DEFAULT_MAX_WORD_MB),
                    parseInt(props.getProperty(PREF_MAX_PPT_MB), UserSettings.DEFAULT_MAX_PRESENTATION_MB),
                    Boolean.parseBoolean(props.getProperty(PREF_CHECK_UPDATES_ON_STARTUP, "false")),
                    parseInt(props.getProperty(PREF_MAX_SEARCH_RESULTS), UserSettings.DEFAULT_MAX_SEARCH_RESULTS)
            );
        } catch (IOException e) {
            return UserSettings.defaults();
        }
    }

    public synchronized void saveSettings(UserSettings settings) throws IOException {
        Objects.requireNonNull(settings, "settings must not be null");
        Files.createDirectories(baseDir);
        Path prefsFile = getPreferencesFile();
        Properties props = new Properties();
        if (Files.isRegularFile(prefsFile)) {
            try (InputStream in = Files.newInputStream(prefsFile)) {
                props.load(in);
            } catch (IOException ignored) {
            }
        }
        props.setProperty(PREF_EXECUTION_MODE, settings.executionMode().name());
        props.setProperty(PREF_CPU_PROFILE, settings.cpuUsageProfile().name());
        props.setProperty(PREF_RELEVANCE_STRICTNESS, settings.relevanceStrictness().name());
        props.setProperty(PREF_MAX_IMAGE_MB, Integer.toString(settings.maxImageSizeMb()));
        props.setProperty(PREF_MAX_WORD_MB, Integer.toString(settings.maxWordSizeMb()));
        props.setProperty(PREF_MAX_PPT_MB, Integer.toString(settings.maxPresentationSizeMb()));
        props.setProperty(PREF_CHECK_UPDATES_ON_STARTUP, Boolean.toString(settings.checkUpdatesOnStartup()));
        props.setProperty(PREF_MAX_SEARCH_RESULTS, Integer.toString(settings.maxSearchResults()));
        try (OutputStream out = Files.newOutputStream(prefsFile)) {
            props.store(out, "Zati-Khoji User Preferences");
        }
    }

    private static <E extends Enum<E>> E parseEnum(Class<E> type, String value, E fallback) {
        if (value == null || value.isBlank()) {
            return fallback;
        }
        try {
            return Enum.valueOf(type, value.trim());
        } catch (IllegalArgumentException e) {
            return fallback;
        }
    }

    private static int parseInt(String value, int fallback) {
        if (value == null || value.isBlank()) {
            return fallback;
        }
        try {
            return Integer.parseInt(value.trim());
        } catch (NumberFormatException e) {
            return fallback;
        }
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
