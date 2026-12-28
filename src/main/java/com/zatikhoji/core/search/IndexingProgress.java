package com.zatikhoji.core.search;

import java.nio.file.Path;

/**
 * Progress snapshot emitted during an indexing run.
 */
public record IndexingProgress(
        int totalFiles,
        int filesScanned,
        int filesIndexed,
        int filesSkipped,
        Path currentFile
) {
    public double fractionComplete() {
        if (totalFiles <= 0) {
            return 1.0;
        }
        return Math.min(1.0, Math.max(0.0, (double) filesScanned / totalFiles));
    }
}
