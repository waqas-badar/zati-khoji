package com.zatikhoji.core.ingestion;

import java.awt.image.BufferedImage;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

/**
 * An extracted chunk (text passage, image/scanned page, audio segment, or video clip)
 * ready for embedding and indexing.
 */
public record DocumentChunk(
        String chunkId,
        Path filePath,
        Path rootPath,
        String content,
        int chunkIndex,
        long fileSize,
        long lastModifiedMillis,
        String sha256Hash,
        String locationLabel,
        ChunkModality modality,
        BufferedImage imageContent,
        float[] audioPcm16k,
        List<BufferedImage> videoFrames,
        double progressHint
) {

    public DocumentChunk(
            String chunkId,
            Path filePath,
            Path rootPath,
            String content,
            int chunkIndex,
            long fileSize,
            long lastModifiedMillis,
            String sha256Hash,
            String locationLabel,
            ChunkModality modality,
            BufferedImage imageContent,
            float[] audioPcm16k,
            List<BufferedImage> videoFrames
    ) {
        this(chunkId, filePath, rootPath, content, chunkIndex, fileSize, lastModifiedMillis, sha256Hash,
                locationLabel, modality, imageContent, audioPcm16k, videoFrames, -1.0);
    }

    public DocumentChunk(
            String chunkId,
            Path filePath,
            Path rootPath,
            String content,
            int chunkIndex,
            long fileSize,
            long lastModifiedMillis,
            String sha256Hash
    ) {
        this(chunkId, filePath, rootPath, content, chunkIndex, fileSize, lastModifiedMillis, sha256Hash,
                null, ChunkModality.TEXT, null, null, null, -1.0);
    }

    public DocumentChunk(
            String chunkId,
            Path filePath,
            Path rootPath,
            String content,
            int chunkIndex,
            long fileSize,
            long lastModifiedMillis,
            String sha256Hash,
            String locationLabel
    ) {
        this(chunkId, filePath, rootPath, content, chunkIndex, fileSize, lastModifiedMillis, sha256Hash,
                locationLabel, ChunkModality.TEXT, null, null, null, -1.0);
    }

    public DocumentChunk(
            String chunkId,
            Path filePath,
            Path rootPath,
            String content,
            int chunkIndex,
            long fileSize,
            long lastModifiedMillis,
            String sha256Hash,
            String locationLabel,
            ChunkModality modality,
            BufferedImage imageContent
    ) {
        this(chunkId, filePath, rootPath, content, chunkIndex, fileSize, lastModifiedMillis, sha256Hash,
                locationLabel, modality, imageContent, null, null, -1.0);
    }

    public DocumentChunk {
        if (chunkId == null || chunkId.isBlank()) {
            throw new IllegalArgumentException("chunkId must not be null or blank");
        }
        Objects.requireNonNull(filePath, "filePath must not be null");
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        Objects.requireNonNull(content, "content must not be null");
        if (chunkIndex < 0) {
            throw new IllegalArgumentException("chunkIndex must be non-negative");
        }
        if (fileSize < 0) {
            throw new IllegalArgumentException("fileSize must be non-negative");
        }
        if (lastModifiedMillis < 0) {
            throw new IllegalArgumentException("lastModifiedMillis must be non-negative");
        }
        if (locationLabel != null && locationLabel.isBlank()) {
            locationLabel = null;
        }
        if (modality == null) {
            modality = ChunkModality.TEXT;
        }
        if (videoFrames != null) {
            videoFrames = List.copyOf(videoFrames);
        }
    }

    public DocumentChunk withProgressHint(double hint) {
        return new DocumentChunk(
                chunkId, filePath, rootPath, content, chunkIndex, fileSize, lastModifiedMillis,
                sha256Hash, locationLabel, modality, imageContent, audioPcm16k, videoFrames, hint
        );
    }
}
