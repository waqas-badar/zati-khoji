package com.zatikhoji.core.config;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class UserSettingsTest {

    @Test
    void persistsAndReloadsAllSettingsCleanly(@TempDir Path tempDir) throws Exception {
        AppStateStore store = new AppStateStore(tempDir);

        // Defaults when no preferences file exists yet
        UserSettings defaults = store.loadSettings();
        assertEquals(UserSettings.ExecutionMode.AUTO, defaults.executionMode());
        assertEquals(UserSettings.CpuUsageProfile.BALANCED, defaults.cpuUsageProfile());
        assertEquals(UserSettings.RelevanceStrictness.BALANCED, defaults.relevanceStrictness());
        assertEquals(50, defaults.maxImageSizeMb());
        assertEquals(100, defaults.maxWordSizeMb());
        assertEquals(200, defaults.maxPresentationSizeMb());
        assertFalse(defaults.checkUpdatesOnStartup());

        // Custom save & reload
        UserSettings custom = new UserSettings(
                UserSettings.ExecutionMode.CPU_ONLY,
                UserSettings.CpuUsageProfile.LOW,
                UserSettings.RelevanceStrictness.STRICT,
                80,
                150,
                300,
                true
        );
        store.saveSettings(custom);

        UserSettings reloaded = store.loadSettings();
        assertEquals(custom, reloaded);
        assertTrue(store.isCheckUpdatesOnStartup());

        IngestionConfig ingestionConfig = reloaded.toIngestionConfig();
        assertEquals(80L * 1024 * 1024, ingestionConfig.maxFileSizeFor("pic.jpg"));
        assertEquals(150L * 1024 * 1024, ingestionConfig.maxFileSizeFor("book.docx"));
        assertEquals(300L * 1024 * 1024, ingestionConfig.maxFileSizeFor("slides.pptx"));
        assertEquals(Long.MAX_VALUE, ingestionConfig.maxFileSizeFor("movie.mp4"));
    }

    @Test
    void computesCpuThreadsAndRelevanceOffsetsAccurately() {
        assertEquals(4, UserSettings.CpuUsageProfile.LOW.computeThreadCount(8));
        assertEquals(6, UserSettings.CpuUsageProfile.BALANCED.computeThreadCount(8));
        assertEquals(8, UserSettings.CpuUsageProfile.FAST.computeThreadCount(8));
        assertEquals(1, UserSettings.CpuUsageProfile.LOW.computeThreadCount(1));

        float baseMin = 0.66f;
        assertTrue(UserSettings.RelevanceStrictness.RELAXED.adjustMinCosine(baseMin) < baseMin);
        assertEquals(baseMin, UserSettings.RelevanceStrictness.BALANCED.adjustMinCosine(baseMin), 0.0001f);
        assertTrue(UserSettings.RelevanceStrictness.STRICT.adjustMinCosine(baseMin) > baseMin);
    }
}
