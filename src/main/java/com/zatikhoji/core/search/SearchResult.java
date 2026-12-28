package com.zatikhoji.core.search;

import java.nio.file.Path;
import java.util.Objects;

/**
 * A ranked search hit returned from {@link LuceneIndexService}.
 * {@code locationLabel} holds an optional user-friendly location such as {@code "Page 12"}.
 */
public record SearchResult(
        String chunkId,
        Path filePath,
        Path rootPath,
        String snippet,
        int chunkIndex,
        float score,
        SearchMode mode,
        String locationLabel
) {

    public SearchResult(
            String chunkId,
            Path filePath,
            Path rootPath,
            String snippet,
            int chunkIndex,
            float score,
            SearchMode mode
    ) {
        this(chunkId, filePath, rootPath, snippet, chunkIndex, score, mode, null);
    }

    public SearchResult {
        if (chunkId == null || chunkId.isBlank()) {
            throw new IllegalArgumentException("chunkId must not be null or blank");
        }
        Objects.requireNonNull(filePath, "filePath must not be null");
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        Objects.requireNonNull(snippet, "snippet must not be null");
        Objects.requireNonNull(mode, "mode must not be null");
        if (chunkIndex < 0) {
            throw new IllegalArgumentException("chunkIndex must be non-negative");
        }
        if (locationLabel != null && locationLabel.isBlank()) {
            locationLabel = null;
        }
    }
}
