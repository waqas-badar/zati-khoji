package com.zatikhoji.core.setup;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class UpdateCheckServiceTest {

    @Test
    void comparesSemanticVersionsAccurately() {
        assertTrue(UpdateCheckService.compareVersions("0.1.1", "0.1.0") > 0);
        assertTrue(UpdateCheckService.compareVersions("v0.2.0", "0.1.9") > 0);
        assertTrue(UpdateCheckService.compareVersions("1.0.0", "v0.9.9") > 0);
        assertEquals(0, UpdateCheckService.compareVersions("v0.1.1", "0.1.1"));
        assertTrue(UpdateCheckService.compareVersions("0.1.0", "0.1.1") < 0);
    }

    @Test
    void detectsNewerGitHubReleaseFromJson() {
        String json = """
                {
                  "tag_name": "v0.2.0",
                  "name": "Zati-Khoji v0.2.0",
                  "html_url": "https://github.com/waqas-badar/zati-khoji/releases/tag/v0.2.0",
                  "body": "Added resumable downloads\\nImproved search speed"
                }
                """;

        UpdateCheckService.UpdateCheckResult result = UpdateCheckService.parseReleaseJson("0.1.1", json);
        assertEquals(UpdateCheckService.Status.UPDATE_AVAILABLE, result.status());
        assertEquals("0.2.0", result.latestVersion());
        assertEquals("https://github.com/waqas-badar/zati-khoji/releases/tag/v0.2.0", result.releaseUrl());
        assertTrue(result.releaseNotes().contains("Added resumable downloads"));
    }

    @Test
    void reportsUpToDateWhenVersionMatches() {
        String json = """
                {
                  "tag_name": "v0.1.1",
                  "name": "Zati-Khoji v0.1.1",
                  "html_url": "https://github.com/waqas-badar/zati-khoji/releases/tag/v0.1.1",
                  "body": "Bug fixes"
                }
                """;

        UpdateCheckService.UpdateCheckResult result = UpdateCheckService.parseReleaseJson("0.1.1", json);
        assertEquals(UpdateCheckService.Status.UP_TO_DATE, result.status());
    }
}
