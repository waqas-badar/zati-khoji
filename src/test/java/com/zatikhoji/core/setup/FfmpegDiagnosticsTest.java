package com.zatikhoji.core.setup;

import org.junit.jupiter.api.Test;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FfmpegDiagnosticsTest {

    @Test
    void reportsMissingForNonExistentExecutable() {
        FfmpegDiagnostics.CheckResult result = FfmpegDiagnostics.check("nonexistent-ffmpeg-binary-xyz");

        assertEquals(FfmpegDiagnostics.Status.MISSING, result.status());
        assertFalse(result.isCompatible());
        assertNotNull(result.message());
        assertTrue(result.message().contains("FFmpeg"));
    }

    @Test
    void manualInstallInstructionsAreNonBlank() {
        String instructions = FfmpegDiagnostics.manualInstallInstructions();
        assertNotNull(instructions);
        assertFalse(instructions.isBlank());
    }
}
