package com.zatikhoji.core.embedding;

import java.util.Locale;

/**
 * Fast, deterministic 512-dim test {@link EmbeddingService} for offline unit tests
 * that do not require external ONNX model weight files.
 */
public final class TestEmbeddingService implements EmbeddingService {

    private static final int DIMENSIONS = 512;

    @Override
    public String modelId() {
        return "test-embedding-512d";
    }

    @Override
    public int dimensions() {
        return DIMENSIONS;
    }

    @Override
    public float[] embed(String text) {
        if (text == null || text.isBlank()) {
            throw new IllegalArgumentException("text must not be null or blank");
        }
        float[] vec = new float[DIMENSIONS];
        String[] tokens = text.toLowerCase(Locale.ROOT).split("[^\\p{L}\\p{N}]+");
        for (String token : tokens) {
            if (token.isEmpty()) {
                continue;
            }
            int idx = Math.floorMod(token.hashCode(), DIMENSIONS);
            vec[idx] += 1.0f;
            // Also hash 3-char trigrams for soft lexical similarity
            for (int i = 0; i <= token.length() - 3; i++) {
                int triIdx = Math.floorMod(token.substring(i, i + 3).hashCode(), DIMENSIONS);
                vec[triIdx] += 0.35f;
            }
        }
        return EmbeddingGemma2Service.l2Normalize(vec);
    }
}
