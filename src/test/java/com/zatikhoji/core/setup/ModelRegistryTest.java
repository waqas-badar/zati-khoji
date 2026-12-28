package com.zatikhoji.core.setup;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Properties;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ModelRegistryTest {

    @Test
    void detectsMissingAndIncompleteModelFiles(@TempDir Path tempDir) throws IOException {
        ModelRegistry.ValidationResult missing = ModelRegistry.validateLocalModels(tempDir.resolve("empty"));
        assertEquals(ModelRegistry.ValidationStatus.MISSING, missing.status());
        assertFalse(missing.textReady());

        // Tiny truncated model_q4.onnx without tokenizer or .onnx_data
        Path partialDir = Files.createDirectories(tempDir.resolve("partial"));
        Files.writeString(partialDir.resolve("model_q4.onnx"), "truncated");
        ModelRegistry.ValidationResult incomplete = ModelRegistry.validateLocalModels(partialDir);
        assertEquals(ModelRegistry.ValidationStatus.INCOMPLETE, incomplete.status());
        assertFalse(incomplete.textReady());
    }

    @Test
    void warnsWhenLocalModelHasUnverifiedOrMismatchedManifestVersion(@TempDir Path tempDir) throws IOException {
        Files.writeString(tempDir.resolve("model_q8.onnx"), "custom-model");
        Files.writeString(tempDir.resolve("tokenizer.json"), "{}");

        // No manifest + not Q4 -> UNVERIFIED_VERSION warning
        ModelRegistry.ValidationResult noManifest = ModelRegistry.validateLocalModels(tempDir);
        assertEquals(ModelRegistry.ValidationStatus.UNVERIFIED_VERSION, noManifest.status());
        assertTrue(noManifest.textReady());

        // Mismatched manifest version -> UNVERIFIED_VERSION warning
        Properties props = new Properties();
        props.setProperty("manifest.version", "old-incompatible-v0");
        try (OutputStream out = Files.newOutputStream(tempDir.resolve(ModelRegistry.MANIFEST_FILE_NAME))) {
            props.store(out, null);
        }
        ModelRegistry.ValidationResult mismatched = ModelRegistry.validateLocalModels(tempDir);
        assertEquals(ModelRegistry.ValidationStatus.UNVERIFIED_VERSION, mismatched.status());
        assertTrue(mismatched.message().contains("old-incompatible-v0"));
    }

    @Test
    void writesAndVerifiesExpectedManifest(@TempDir Path tempDir) throws IOException {
        Files.writeString(tempDir.resolve("model_q8.onnx"), "model");
        Files.writeString(tempDir.resolve("tokenizer.json"), "{}");
        ModelRegistry.writeManifest(tempDir);

        ModelRegistry.ValidationResult verified = ModelRegistry.validateLocalModels(tempDir);
        assertEquals(ModelRegistry.ValidationStatus.VERIFIED, verified.status());
        assertTrue(verified.textReady());
    }
}
