package com.zatikhoji.core.setup;

import com.zatikhoji.core.embedding.EmbeddingGemma2Service;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Properties;

/**
 * Version-pinned manifest and compatibility checker for EmbeddingGemma 2 ONNX files.
 */
public final class ModelRegistry {

    public static final String REPO_ID = "onnx-community/embeddinggemma-2-ONNX";
    public static final String EXPECTED_MANIFEST_VERSION = "embeddinggemma-2-q4-v1";
    public static final String MANIFEST_FILE_NAME = "model-manifest.properties";

    private static final String BASE_URL = "https://huggingface.co/" + REPO_ID + "/resolve/main/";

    public enum ModalityGroup {
        TEXT,
        VISION,
        AUDIO
    }

    public enum ValidationStatus {
        VERIFIED,
        UNVERIFIED_VERSION,
        INCOMPLETE,
        MISSING
    }

    public record ModelArtifact(
            String fileName,
            String url,
            long minExpectedBytes,
            ModalityGroup group
    ) {
    }

    public record ValidationResult(
            ValidationStatus status,
            boolean textReady,
            boolean visionReady,
            boolean audioReady,
            String message
    ) {
    }

    public static final List<ModelArtifact> TEXT_ARTIFACTS = List.of(
            new ModelArtifact("tokenizer.json", BASE_URL + "tokenizer.json", 15_000_000L, ModalityGroup.TEXT),
            new ModelArtifact("model_q4.onnx", BASE_URL + "onnx/model_q4.onnx", 100_000L, ModalityGroup.TEXT),
            new ModelArtifact("model_q4.onnx_data", BASE_URL + "onnx/model_q4.onnx_data", 100_000_000L, ModalityGroup.TEXT)
    );

    public static final List<ModelArtifact> VISION_ARTIFACTS = List.of(
            new ModelArtifact("vision_encoder_q4.onnx", BASE_URL + "onnx/vision_encoder_q4.onnx", 50_000L, ModalityGroup.VISION),
            new ModelArtifact("vision_encoder_q4.onnx_data", BASE_URL + "onnx/vision_encoder_q4.onnx_data", 50_000_000L, ModalityGroup.VISION)
    );

    public static final List<ModelArtifact> AUDIO_ARTIFACTS = List.of(
            new ModelArtifact("audio_encoder_q4.onnx", BASE_URL + "onnx/audio_encoder_q4.onnx", 50_000L, ModalityGroup.AUDIO),
            new ModelArtifact("audio_encoder_q4.onnx_data", BASE_URL + "onnx/audio_encoder_q4.onnx_data", 100_000_000L, ModalityGroup.AUDIO)
    );

    private ModelRegistry() {
    }

    public static ValidationResult validateLocalModels(Path modelDir) {
        if (modelDir == null || !Files.isDirectory(modelDir)) {
            return new ValidationResult(
                    ValidationStatus.MISSING,
                    false, false, false,
                    "EmbeddingGemma 2 models have not been downloaded yet."
            );
        }

        boolean q4TextComplete = areArtifactsComplete(modelDir, TEXT_ARTIFACTS);
        boolean fallbackTextPresent = EmbeddingGemma2Service.isModelAvailable(modelDir);
        boolean visionComplete = areArtifactsComplete(modelDir, VISION_ARTIFACTS);
        boolean audioComplete = areArtifactsComplete(modelDir, AUDIO_ARTIFACTS);

        if (!q4TextComplete && !fallbackTextPresent) {
            boolean anyPartial = hasAnyArtifactFile(modelDir, TEXT_ARTIFACTS);
            return new ValidationResult(
                    anyPartial ? ValidationStatus.INCOMPLETE : ValidationStatus.MISSING,
                    false, visionComplete, audioComplete,
                    anyPartial
                            ? "Warning: EmbeddingGemma 2 text model files appear incomplete or truncated. Please re-download."
                            : "EmbeddingGemma 2 models are missing. Click Download to install them."
            );
        }

        // Check manifest version if present
        Path manifestFile = modelDir.resolve(MANIFEST_FILE_NAME);
        if (Files.isRegularFile(manifestFile)) {
            try (InputStream in = Files.newInputStream(manifestFile)) {
                Properties props = new Properties();
                props.load(in);
                String version = props.getProperty("manifest.version", "");
                if (!EXPECTED_MANIFEST_VERSION.equals(version)) {
                    return new ValidationResult(
                            ValidationStatus.UNVERIFIED_VERSION,
                            true, visionComplete, audioComplete,
                            "Warning: Local model version '" + version + "' does not match expected '"
                                    + EXPECTED_MANIFEST_VERSION + "'. Compatibility is not guaranteed."
                    );
                }
            } catch (IOException e) {
                return new ValidationResult(
                        ValidationStatus.UNVERIFIED_VERSION,
                        true, visionComplete, audioComplete,
                        "Warning: Could not read model-manifest.properties; model version could not be verified."
                );
            }
        } else if (!q4TextComplete) {
            return new ValidationResult(
                    ValidationStatus.UNVERIFIED_VERSION,
                    true, visionComplete, audioComplete,
                    "Warning: Custom/unverified EmbeddingGemma 2 weights detected (not the pinned Q4 multimodal build). "
                            + "Text may work, but multimodal Vision/Audio compatibility is not guaranteed."
            );
        }

        return new ValidationResult(
                ValidationStatus.VERIFIED,
                true, visionComplete, audioComplete,
                "Compatible EmbeddingGemma 2 ONNX models verified."
        );
    }

    public static void writeManifest(Path modelDir) throws IOException {
        Files.createDirectories(modelDir);
        Properties props = new Properties();
        props.setProperty("manifest.version", EXPECTED_MANIFEST_VERSION);
        props.setProperty("model.repo", REPO_ID);
        props.setProperty("model.id", EmbeddingGemma2Service.MODEL_ID);
        try (OutputStream out = Files.newOutputStream(modelDir.resolve(MANIFEST_FILE_NAME))) {
            props.store(out, "Zati-Khoji EmbeddingGemma 2 Compatibility Manifest");
        }
    }

    public static boolean areArtifactsComplete(Path modelDir, List<ModelArtifact> artifacts) {
        for (ModelArtifact artifact : artifacts) {
            Path p = modelDir.resolve(artifact.fileName());
            if (!Files.isRegularFile(p)) {
                return false;
            }
            try {
                if (Files.size(p) < artifact.minExpectedBytes()) {
                    return false;
                }
            } catch (IOException e) {
                return false;
            }
        }
        return true;
    }

    private static boolean hasAnyArtifactFile(Path modelDir, List<ModelArtifact> artifacts) {
        for (ModelArtifact artifact : artifacts) {
            if (Files.exists(modelDir.resolve(artifact.fileName()))) {
                return true;
            }
        }
        return false;
    }
}
