package com.zatikhoji.core.embedding;

import com.zatikhoji.core.config.AppStateStore;
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class EmbeddingGemma2ServiceTest {

    @Test
    void formatsAsymmetricQueryAndDocumentPrompts() {
        assertEquals(
                "task: search result | query: How to scale notifications?",
                EmbeddingGemma2Service.formatQuery("  How to scale notifications?  ")
        );
        assertEquals(
                "title: System Design.pdf | text: Use message queues.",
                EmbeddingGemma2Service.formatDocument("System Design.pdf", "Use message queues.")
        );
        assertEquals(
                "title: none | text: Untitled note.",
                EmbeddingGemma2Service.formatDocument("  ", "Untitled note.")
        );
    }

    @Test
    void maskAwareMeanPoolingTruncatesToMatryoshkaDimsAndL2Normalizes() {
        float[][] tokenEmbeddings = new float[][]{
                {2.0f, 0.0f, 4.0f, 99.0f},
                {4.0f, 0.0f, 2.0f, 99.0f},
                {100.0f, 100.0f, 100.0f, 100.0f} // masked padding token (must be ignored)
        };
        long[] mask = new long[]{1L, 1L, 0L};

        float[] result = EmbeddingGemma2Service.poolTruncateAndNormalize(tokenEmbeddings, mask, 3);

        assertEquals(3, result.length);
        // Mean of [2,0,4] and [4,0,2] is [3,0,3]; L2 norm is sqrt(18)
        float expected = (float) (3.0 / Math.sqrt(18.0));
        assertEquals(expected, result[0], 1e-5f);
        assertEquals(0.0f, result[1], 1e-5f);
        assertEquals(expected, result[2], 1e-5f);

        double norm = Math.sqrt(result[0] * result[0] + result[1] * result[1] + result[2] * result[2]);
        assertEquals(1.0, norm, 1e-5);
    }

    @Test
    void resolvesCandidateModelFilesInModelDirectory(@TempDir Path tempDir) throws IOException {
        assertFalse(EmbeddingGemma2Service.isModelAvailable(tempDir));

        Files.writeString(tempDir.resolve("tokenizer.json"), "{}");
        assertFalse(EmbeddingGemma2Service.isModelAvailable(tempDir), "Model ONNX file is still missing");

        Path q4 = Files.writeString(tempDir.resolve("model_q4.onnx"), "dummy");
        assertTrue(EmbeddingGemma2Service.isModelAvailable(tempDir));
        assertEquals(q4, EmbeddingGemma2Service.resolveTextModelPath(tempDir).orElseThrow());

        assertFalse(EmbeddingGemma2Service.isVisionModelAvailable(tempDir));
        Path visionQ8 = Files.writeString(tempDir.resolve("vision_encoder_quantized.onnx"), "dummy");
        assertTrue(EmbeddingGemma2Service.isVisionModelAvailable(tempDir));
        assertEquals(visionQ8, EmbeddingGemma2Service.resolveVisionModelPath(tempDir).orElseThrow());

        assertFalse(EmbeddingGemma2Service.isAudioModelAvailable(tempDir));
        Path audioQ4 = Files.writeString(tempDir.resolve("audio_encoder_q4.onnx"), "dummy");
        assertTrue(EmbeddingGemma2Service.isAudioModelAvailable(tempDir));
        assertEquals(audioQ4, EmbeddingGemma2Service.resolveAudioModelPath(tempDir).orElseThrow());
    }

    @Test
    void embedsAudioAndVideoWhenMultimodalWeightsAreInstalled() {
        Path modelsDir = new AppStateStore().getModelsDir();
        Assumptions.assumeTrue(
                EmbeddingGemma2Service.isAudioModelAvailable(modelsDir)
                        && EmbeddingGemma2Service.isVisionModelAvailable(modelsDir),
                "Skipping live Audio/Video ONNX test because audio_encoder*.onnx or vision_encoder*.onnx is missing"
        );

        // 1-second 440Hz tone at 16 kHz
        float[] pcm = new float[16_000];
        for (int i = 0; i < pcm.length; i++) {
            pcm[i] = (float) (Math.sin(2.0 * Math.PI * 440.0 * i / 16_000.0) * 0.5);
        }

        BufferedImage frame1 = new BufferedImage(64, 64, BufferedImage.TYPE_INT_RGB);
        Graphics2D g1 = frame1.createGraphics();
        g1.setColor(Color.BLUE);
        g1.fillRect(0, 0, 64, 64);
        g1.dispose();

        BufferedImage frame2 = new BufferedImage(64, 64, BufferedImage.TYPE_INT_RGB);
        Graphics2D g2 = frame2.createGraphics();
        g2.setColor(Color.ORANGE);
        g2.fillRect(0, 0, 64, 64);
        g2.dispose();

        try (EmbeddingGemma2Service service = new EmbeddingGemma2Service(modelsDir)) {
            assertTrue(service.supportsAudio());
            float[] audioVec = service.embedAudio(pcm);
            assertEquals(512, audioVec.length);
            assertEquals(1.0, Math.sqrt(cosineSimilarity(audioVec, audioVec)), 1e-4);

            float[] videoVec = service.embedVideo(java.util.List.of(frame1, frame2));
            assertEquals(512, videoVec.length);
            assertEquals(1.0, Math.sqrt(cosineSimilarity(videoVec, videoVec)), 1e-4);
        }
    }

    @Test
    void embedsImageWhenVisionModelWeightsAreInstalled() {
        Path modelsDir = new AppStateStore().getModelsDir();
        Assumptions.assumeTrue(
                EmbeddingGemma2Service.isVisionModelAvailable(modelsDir),
                "Skipping live Vision ONNX test because vision_encoder*.onnx is not yet in " + modelsDir
        );

        BufferedImage img = new BufferedImage(64, 64, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setColor(Color.GREEN);
        g.fillRect(0, 0, 64, 64);
        g.dispose();

        try (EmbeddingGemma2Service service = new EmbeddingGemma2Service(modelsDir)) {
            assertTrue(service.supportsVision());
            float[] vec = service.embedImage(img);
            assertEquals(512, vec.length);
            double norm = 0.0;
            for (float v : vec) {
                norm += (double) v * v;
            }
            assertEquals(1.0, Math.sqrt(norm), 1e-4);
        }
    }

    @Test
    void embedsEnglishAndMultilingualTextWhenLocalModelWeightsAreInstalled() {
        Path modelsDir = new AppStateStore().getModelsDir();
        Assumptions.assumeTrue(
                EmbeddingGemma2Service.isModelAvailable(modelsDir),
                "Skipping live ONNX test because EmbeddingGemma 2 weights are not yet placed in " + modelsDir
        );

        try (EmbeddingGemma2Service service = new EmbeddingGemma2Service(modelsDir)) {
            float[] query = service.embedQuery("How can I scale a notification system?");
            float[] related = service.embedDocument("System Design.pdf",
                    "Use message queues, worker pools, and rate limiting to scale push notifications.");
            float[] unrelated = service.embedDocument("Recipes.txt",
                    "Boil salted water and cook pasta al dente with tomato basil sauce.");

            assertEquals(512, query.length);
            assertTrue(cosineSimilarity(query, related) > cosineSimilarity(query, unrelated),
                    "Related passage must score higher than unrelated passage");
        }
    }

    private static double cosineSimilarity(float[] a, float[] b) {
        double dot = 0.0;
        for (int i = 0; i < a.length; i++) {
            dot += (double) a[i] * b[i];
        }
        return dot;
    }
}
