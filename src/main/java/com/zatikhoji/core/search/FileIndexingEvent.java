package com.zatikhoji.core.search;

import java.nio.file.Path;
import java.util.Objects;

/**
 * Per-file live status event emitted by {@link IndexingService} to drive the
 * directory-tree Indexing Activity monitor.
 */
public record FileIndexingEvent(
        Path rootPath,
        Path filePath,
        Status status,
        double progress,
        String detail
) {
    public enum Status {
        QUEUED,
        CHECKING,
        INDEXING,
        INDEXED,
        SKIPPED_UNCHANGED,
        SKIPPED_OVERSIZED,
        SKIPPED_EMPTY,
        FAILED
    }

    public FileIndexingEvent {
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        Objects.requireNonNull(filePath, "filePath must not be null");
        Objects.requireNonNull(status, "status must not be null");
        if (progress > 1.0) {
            progress = 1.0;
        }
    }
}
