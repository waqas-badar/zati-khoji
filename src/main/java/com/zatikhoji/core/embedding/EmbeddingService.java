package com.zatikhoji.core.embedding;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.List;

/**
 * Abstraction for generating dense multimodal vector embeddings locally.
 * Supports asymmetric query/document text embedding, image embedding (vision),
 * and clean native resource lifecycle.
 */
public interface EmbeddingService extends AutoCloseable {

    /**
     * Stable identifier for the active embedding model and dimension profile
     * (used to isolate Lucene indexes by model).
     */
    String modelId();

    /**
     * Returns the fixed dimensionality of vectors produced by this service.
     */
    int dimensions();

    /**
     * Generates a vector embedding for generic text.
     */
    float[] embed(String text);

    /**
     * Generates a vector embedding formatted for a search query.
     */
    default float[] embedQuery(String query) {
        return embed(query);
    }

    /**
     * Generates a vector embedding formatted for an indexed document chunk with an optional title.
     */
    default float[] embedDocument(String title, String content) {
        return embed(content);
    }

    /**
     * Generates vector embeddings for a batch of text document chunks.
     * Implementations backed by ONNX Runtime can override this for higher CPU throughput.
     */
    default List<float[]> embedDocumentsBatch(List<String> titles, List<String> contents) {
        List<float[]> results = new java.util.ArrayList<>(contents.size());
        for (int i = 0; i < contents.size(); i++) {
            String title = (titles != null && i < titles.size()) ? titles.get(i) : null;
            results.add(embedDocument(title, contents.get(i)));
        }
        return results;
    }

    /**
     * Returns {@code true} if this service can natively embed images into the same vector space.
     */
    default boolean supportsVision() {
        return false;
    }

    /**
     * Generates a vector embedding for an in-memory image.
     */
    default float[] embedImage(BufferedImage image) {
        throw new UnsupportedOperationException("Vision embedding is not supported by " + modelId());
    }

    /**
     * Loads and generates a vector embedding for an image file on disk.
     */
    default float[] embedImage(Path imagePath) throws IOException {
        return embedImage(ImagePreprocessor.loadImage(imagePath));
    }

    /**
     * Returns {@code true} if this service can natively embed audio clips into the same vector space.
     */
    default boolean supportsAudio() {
        return false;
    }

    /**
     * Generates a vector embedding for 16 kHz mono PCM audio samples normalized to {@code [-1.0, 1.0]}.
     */
    default float[] embedAudio(float[] pcm16k) {
        throw new UnsupportedOperationException("Audio embedding is not supported by " + modelId());
    }

    /**
     * Generates a vector embedding for a sequence of sampled video keyframes.
     */
    default float[] embedVideo(List<BufferedImage> frames) {
        throw new UnsupportedOperationException("Video embedding is not supported by " + modelId());
    }

    /**
     * Minimum raw cosine similarity {@code [-1, 1]} required for a semantic match to be
     * considered relevant for this model (prevents low-relevance noise results).
     */
    default float minSemanticCosine() {
        return 0.15f;
    }

    /**
     * Maximum raw cosine drop below the top hit allowed in semantic search results.
     */
    default float maxSemanticCosineDrop() {
        return 0.40f;
    }

    /**
     * Human-readable name of the active ONNX execution provider (e.g. {@code "CPU"}, {@code "CoreML"}, {@code "DirectML"}).
     */
    default String activeExecutionProvider() {
        return "CPU";
    }

    @Override
    default void close() {
    }
}
