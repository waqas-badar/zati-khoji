package com.zatikhoji.core.ingestion;

import java.nio.file.Path;
import java.util.Objects;

/**
 * Snapshot of a discovered or previously indexed file's metadata.
 * {@code sha256Hash} may be {@code null} prior to content hashing.
 */
public record FileMetadata(
        Path filePath,
        Path rootPath,
        long fileSize,
        long lastModifiedMillis,
        String sha256Hash
) {

    public FileMetadata {
        Objects.requireNonNull(filePath, "filePath must not be null");
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        if (fileSize < 0) {
            throw new IllegalArgumentException("fileSize must be non-negative");
        }
        if (lastModifiedMillis < 0) {
            throw new IllegalArgumentException("lastModifiedMillis must be non-negative");
        }
    }

    public FileMetadata withSha256Hash(String newSha256Hash) {
        return new FileMetadata(filePath, rootPath, fileSize, lastModifiedMillis, newSha256Hash);
    }
}
