package com.zatikhoji.core.config;

import java.util.Objects;

/**
 * User-configurable application settings persisted in {@code ~/.zati-khoji/preferences.properties}.
 */
public record UserSettings(
        ExecutionMode executionMode,
        CpuUsageProfile cpuUsageProfile,
        RelevanceStrictness relevanceStrictness,
        int maxImageSizeMb,
        int maxWordSizeMb,
        int maxPresentationSizeMb,
        boolean checkUpdatesOnStartup,
        int maxSearchResults
) {

    public enum ExecutionMode {
        AUTO("Auto (GPU / CoreML if available, fallback to CPU)"),
        CPU_ONLY("CPU Only (maximum compatibility)");

        private final String displayName;

        ExecutionMode(String displayName) {
            this.displayName = displayName;
        }

        public String displayName() {
            return displayName;
        }

        @Override
        public String toString() {
            return displayName;
        }
    }

    public enum CpuUsageProfile {
        LOW("Low (50% cores — quietest)", 0.50),
        BALANCED("Balanced (leaves 1–2 cores free)", 0.75),
        FAST("Fast (all CPU cores)", 1.00);

        private final String displayName;
        private final double coreRatio;

        CpuUsageProfile(String displayName, double coreRatio) {
            this.displayName = displayName;
            this.coreRatio = coreRatio;
        }

        public String displayName() {
            return displayName;
        }

        public int computeThreadCount(int availableCores) {
            int cores = Math.max(1, availableCores);
            return switch (this) {
                case LOW -> Math.max(1, cores / 2);
                case BALANCED -> Math.max(1, cores <= 4 ? cores - 1 : cores - 2);
                case FAST -> cores;
            };
        }

        @Override
        public String toString() {
            return displayName;
        }
    }

    public enum RelevanceStrictness {
        RELAXED("Relaxed (show more matches)", -0.04f, +0.05f),
        BALANCED("Balanced (recommended)", 0.0f, 0.0f),
        STRICT("Strict (highest precision)", +0.04f, -0.03f);

        private final String displayName;
        private final float minCosineOffset;
        private final float maxDropOffset;

        RelevanceStrictness(String displayName, float minCosineOffset, float maxDropOffset) {
            this.displayName = displayName;
            this.minCosineOffset = minCosineOffset;
            this.maxDropOffset = maxDropOffset;
        }

        public String displayName() {
            return displayName;
        }

        public float adjustMinCosine(float baseMinCosine) {
            return Math.max(0.05f, Math.min(0.95f, baseMinCosine + minCosineOffset));
        }

        public float adjustMaxDrop(float baseMaxDrop) {
            return Math.max(0.02f, Math.min(0.60f, baseMaxDrop + maxDropOffset));
        }

        @Override
        public String toString() {
            return displayName;
        }
    }

    public static final int DEFAULT_MAX_IMAGE_MB = 50;
    public static final int DEFAULT_MAX_WORD_MB = 100;
    public static final int DEFAULT_MAX_PRESENTATION_MB = 200;
    public static final int DEFAULT_MAX_SEARCH_RESULTS = 25;

    public UserSettings(
            ExecutionMode executionMode,
            CpuUsageProfile cpuUsageProfile,
            RelevanceStrictness relevanceStrictness,
            int maxImageSizeMb,
            int maxWordSizeMb,
            int maxPresentationSizeMb,
            boolean checkUpdatesOnStartup
    ) {
        this(executionMode, cpuUsageProfile, relevanceStrictness,
                maxImageSizeMb, maxWordSizeMb, maxPresentationSizeMb,
                checkUpdatesOnStartup, DEFAULT_MAX_SEARCH_RESULTS);
    }

    public UserSettings {
        executionMode = Objects.requireNonNullElse(executionMode, ExecutionMode.AUTO);
        cpuUsageProfile = Objects.requireNonNullElse(cpuUsageProfile, CpuUsageProfile.BALANCED);
        relevanceStrictness = Objects.requireNonNullElse(relevanceStrictness, RelevanceStrictness.BALANCED);
        maxImageSizeMb = clampMb(maxImageSizeMb, DEFAULT_MAX_IMAGE_MB);
        maxWordSizeMb = clampMb(maxWordSizeMb, DEFAULT_MAX_WORD_MB);
        maxPresentationSizeMb = clampMb(maxPresentationSizeMb, DEFAULT_MAX_PRESENTATION_MB);
        maxSearchResults = (maxSearchResults <= 0) ? DEFAULT_MAX_SEARCH_RESULTS : Math.max(10, Math.min(100, maxSearchResults));
    }

    public static UserSettings defaults() {
        return new UserSettings(
                ExecutionMode.AUTO,
                CpuUsageProfile.BALANCED,
                RelevanceStrictness.BALANCED,
                DEFAULT_MAX_IMAGE_MB,
                DEFAULT_MAX_WORD_MB,
                DEFAULT_MAX_PRESENTATION_MB,
                false,
                DEFAULT_MAX_SEARCH_RESULTS
        );
    }

    public IngestionConfig toIngestionConfig() {
        return IngestionConfig.withCategoryCaps(
                maxImageSizeMb * 1024L * 1024L,
                maxWordSizeMb * 1024L * 1024L,
                maxPresentationSizeMb * 1024L * 1024L
        );
    }

    private static int clampMb(int value, int fallback) {
        if (value <= 0) {
            return fallback;
        }
        return Math.min(2048, value);
    }
}
